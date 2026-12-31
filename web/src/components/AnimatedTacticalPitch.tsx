"use client";

import { useEffect, useMemo, useRef } from "react";
import {
  drawTacticalPitch,
  hitTestPitchStep,
  type PitchMode,
} from "@/lib/pitchRenderer";
import {
  buildReplayTimeline,
  evaluatePlaybackState,
  type EvaluatedPlaybackState,
  type ReplayTimeline,
} from "@/lib/replayTimeline";
import type { CuratedReplay, Replay360Data } from "@/lib/types";

export interface AnimatedTacticalPitchProps {
  replay: CuratedReplay;
  data360?: Replay360Data | null;
  mode: PitchMode;
  /** Controlled playback flag. */
  isPlaying: boolean;
  /** Playback speed multiplier (e.g. 0.5, 0.75, 1, 1.5, 2). */
  speed?: number;
  /** Whether playback loops automatically at the end. */
  loop?: boolean;
  /** Explicit step index when seeking / scrubbing / paused. */
  activeStepIndex: number;
  /** Monotonically increasing counter to force a seek to activeStepIndex (e.g. Restart or scrub). */
  seekNonce?: number;
  /** Overlay toggles */
  show360Players?: boolean;
  showCameraCone?: boolean;
  showAttention?: boolean;
  showMissing360Badge?: boolean;
  compact?: boolean;
  /** Optional pre-built timeline (to share exact timing with parent). */
  timeline?: ReplayTimeline;
  /** Called only when integer step index changes during playback. */
  onStepChange?: (stepIdx: number) => void;
  /** Called at 60 fps during animation (and on static redraws) for playhead sync. */
  onPlaybackFrame?: (state: EvaluatedPlaybackState) => void;
  /** Called when non-looping playback reaches the end of the sequence. */
  onPlaybackEnd?: () => void;
  /** Called when user clicks an event node directly on the pitch. */
  onSelectStep?: (stepIdx: number) => void;
  ariaLabel: string;
}

export function AnimatedTacticalPitch({
  replay,
  data360,
  mode,
  isPlaying,
  speed = 1,
  loop = false,
  activeStepIndex,
  seekNonce = 0,
  show360Players = true,
  showCameraCone = true,
  showAttention = false,
  showMissing360Badge = true,
  compact = false,
  timeline: externalTimeline,
  onStepChange,
  onPlaybackFrame,
  onPlaybackEnd,
  onSelectStep,
  ariaLabel,
}: AnimatedTacticalPitchProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const timeline = useMemo(
    () => externalTimeline ?? buildReplayTimeline(replay),
    [externalTimeline, replay],
  );

  // Mutable animation engine state kept in refs to avoid React re-renders at 60 fps
  const timeSecRef = useRef<number>(0);
  const lastReportedStepRef = useRef<number>(activeStepIndex);
  const isVisibleRef = useRef<boolean>(true);
  const sizeRef = useRef<{ width: number; height: number }>({
    width: mode === "half" ? 680 : 760,
    height: mode === "half" ? 340 : 480,
  });

  // Latest props in refs so the rAF loop never goes stale
  const propsRef = useRef({
    replay,
    data360,
    mode,
    isPlaying,
    speed,
    loop,
    show360Players,
    showCameraCone,
    showAttention,
    showMissing360Badge,
    compact,
    timeline,
    onStepChange,
    onPlaybackFrame,
    onPlaybackEnd,
  });
  propsRef.current = {
    replay,
    data360,
    mode,
    isPlaying,
    speed,
    loop,
    show360Players,
    showCameraCone,
    showAttention,
    showMissing360Badge,
    compact,
    timeline,
    onStepChange,
    onPlaybackFrame,
    onPlaybackEnd,
  };

  const renderAtTime = (t: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const p = propsRef.current;
    const { width, height } = sizeRef.current;
    const dpr = typeof window !== "undefined" ? Math.min(3, Math.max(1, window.devicePixelRatio || 1)) : 1;
    const targetW = Math.round(width * dpr);
    const targetH = Math.round(height * dpr);

    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const evaluated = evaluatePlaybackState(p.timeline, t);
    drawTacticalPitch(ctx, width, height, p.replay, p.timeline, evaluated, p.data360, {
      mode: p.mode,
      show360Players: p.show360Players,
      showCameraCone: p.showCameraCone,
      showAttention: p.showAttention,
      showMissing360Badge: p.showMissing360Badge,
      compact: p.compact,
    });

    p.onPlaybackFrame?.(evaluated);
    if (evaluated.stepIdx !== lastReportedStepRef.current) {
      lastReportedStepRef.current = evaluated.stepIdx;
      p.onStepChange?.(evaluated.stepIdx);
    }
  };

  // Sync timeline clock when switching replay or explicitly seeking/scrubbing
  useEffect(() => {
    const clampedIdx = Math.min(
      Math.max(0, activeStepIndex),
      Math.max(0, timeline.stepStartTimes.length - 1),
    );
    const targetTime = timeline.stepStartTimes[clampedIdx] ?? 0;
    timeSecRef.current = targetTime;
    lastReportedStepRef.current = clampedIdx;
    renderAtTime(targetTime);
    // Intentionally triggered on replay identity, timeline change, or explicit seekNonce / paused step change
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [replay, timeline, seekNonce]);

  // Also sync when paused and activeStepIndex changes directly (e.g. clicking chart dot / Prev / Next)
  useEffect(() => {
    if (isPlaying) return;
    const clampedIdx = Math.min(
      Math.max(0, activeStepIndex),
      Math.max(0, timeline.stepStartTimes.length - 1),
    );
    const targetTime = timeline.stepStartTimes[clampedIdx] ?? 0;
    timeSecRef.current = targetTime;
    lastReportedStepRef.current = clampedIdx;
    renderAtTime(targetTime);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeStepIndex, isPlaying]);

  // Re-render immediately whenever visual options or 360 bank finish loading
  useEffect(() => {
    renderAtTime(timeSecRef.current);
  }, [data360, show360Players, showCameraCone, showAttention, showMissing360Badge, mode, compact]);

  // Responsive retina sizing via ResizeObserver
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const aspectRatio = mode === "half" ? 680 / 340 : 760 / 480;
    const updateSize = (w: number) => {
      if (w <= 0) return;
      const clampedW = Math.round(w);
      const computedH = Math.max(200, Math.round(clampedW / aspectRatio));
      sizeRef.current = { width: clampedW, height: computedH };
      if (canvasRef.current) {
        canvasRef.current.style.width = `${clampedW}px`;
        canvasRef.current.style.height = `${computedH}px`;
      }
      renderAtTime(timeSecRef.current);
    };

    updateSize(container.clientWidth);

    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver((entries) => {
        for (const entry of entries) {
          updateSize(entry.contentRect.width);
        }
      });
      ro.observe(container);
      return () => ro.disconnect();
    }
    return undefined;
  }, [mode]);

  // Pause background canvas rAF when off-screen via contentvisibilityautostatechange (with IntersectionObserver fallback)
  useEffect(() => {
    const container = containerRef.current;
    if (!container || typeof window === "undefined") return;

    const supportsContentVisibility =
      typeof document !== "undefined" && "contentVisibility" in document.documentElement.style;

    const onVisibilityEvent = (evt: Event) => {
      const skipped = Boolean((evt as Event & { skipped?: boolean }).skipped);
      isVisibleRef.current = !skipped;
    };

    if (supportsContentVisibility) {
      container.addEventListener("contentvisibilityautostatechange", onVisibilityEvent);
      return () => {
        container.removeEventListener("contentvisibilityautostatechange", onVisibilityEvent);
      };
    }

    if (typeof IntersectionObserver !== "undefined") {
      const io = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            isVisibleRef.current = entry.isIntersecting;
          }
        },
        { rootMargin: "160px" },
      );
      io.observe(container);
      return () => io.disconnect();
    }

    return undefined;
  }, []);

  // 60 fps requestAnimationFrame playback loop
  useEffect(() => {
    if (!isPlaying) return;
    let rafId = 0;
    let lastTs: number | null = null;

    // If starting playback while already sitting at the end of a non-looped clip, restart from 0
    if (
      propsRef.current.timeline.totalDurationSec > 0 &&
      timeSecRef.current >= propsRef.current.timeline.totalDurationSec - 0.02
    ) {
      timeSecRef.current = 0;
      lastReportedStepRef.current = -1;
    }

    const tick = (nowMs: number) => {
      const p = propsRef.current;
      if (!isVisibleRef.current) {
        lastTs = nowMs;
        rafId = window.requestAnimationFrame(tick);
        return;
      }

      if (lastTs === null) {
        lastTs = nowMs;
      }
      // Cap frame dt to 100ms so switching tabs never causes huge jumps
      const dtSec = Math.min(0.1, Math.max(0, (nowMs - lastTs) / 1000));
      lastTs = nowMs;

      const total = p.timeline.totalDurationSec;
      if (total <= 0) {
        renderAtTime(0);
        return;
      }

      let nextTime = timeSecRef.current + dtSec * p.speed;
      if (nextTime >= total) {
        if (p.loop) {
          nextTime = nextTime % total;
        } else {
          timeSecRef.current = total;
          renderAtTime(total);
          p.onPlaybackEnd?.();
          return;
        }
      }

      timeSecRef.current = nextTime;
      renderAtTime(nextTime);
      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [isPlaying, timeline]);

  function handleCanvasClick(evt: React.MouseEvent<HTMLCanvasElement>) {
    if (!onSelectStep || !canvasRef.current) return;
    const rect = canvasRef.current.getBoundingClientRect();
    const clickX = evt.clientX - rect.left;
    const clickY = evt.clientY - rect.top;
    const hitIdx = hitTestPitchStep(
      clickX,
      clickY,
      sizeRef.current.width,
      sizeRef.current.height,
      mode,
      replay.events,
      compact,
    );
    if (hitIdx !== null) {
      onSelectStep(hitIdx);
    }
  }

  const fallbackHeight = mode === "half" ? "340px" : "460px";

  return (
    <div
      ref={containerRef}
      className="w-full"
      style={{
        contentVisibility: "auto",
        containIntrinsicSize: `auto none auto ${fallbackHeight}`,
      }}
    >
      <canvas
        ref={canvasRef}
        role="img"
        aria-label={ariaLabel}
        onClick={handleCanvasClick}
        className={`w-full block select-none ${onSelectStep ? "cursor-pointer" : ""}`}
      >
        {ariaLabel}
      </canvas>
    </div>
  );
}
