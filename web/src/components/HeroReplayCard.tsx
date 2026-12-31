"use client";

import Link from "next/link";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnimatedTacticalPitch } from "@/components/AnimatedTacticalPitch";
import { formatFixed, formatSigned } from "@/lib/format";
import {
  buildReplayTimeline,
  countReplay360Frames,
  dangerProbabilityCss,
  type EvaluatedPlaybackState,
} from "@/lib/replayTimeline";
import type { CuratedReplay, Replay360Data } from "@/lib/types";

interface HeroReplayCardProps {
  replay: CuratedReplay;
  data360: Replay360Data;
  lag0ToLag1Ratio: number;
  totalReplayCount: number;
}

export function HeroReplayCard({
  replay,
  data360,
  lag0ToLag1Ratio,
  totalReplayCount,
}: HeroReplayCardProps) {
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [activeStepIdx, setActiveStepIdx] = useState<number>(0);

  const playheadLineRef = useRef<SVGLineElement | null>(null);
  const playheadDotRef = useRef<SVGCircleElement | null>(null);
  const liveProbSpanRef = useRef<HTMLSpanElement | null>(null);

  const timeline = useMemo(() => buildReplayTimeline(replay), [replay]);
  const coverage360 = useMemo(() => countReplay360Frames(replay, data360), [replay, data360]);
  const has360 = coverage360.matched > 0;

  // Respect prefers-reduced-motion: auto-play calm 0.75x loop only when motion is not reduced
  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      setIsPlaying(true);
      return;
    }
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setIsPlaying(!mq.matches);
    const onChange = (evt: MediaQueryListEvent) => {
      if (evt.matches) {
        setIsPlaying(false);
      }
    };
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  const eligible = useMemo(
    () =>
      replay.events
        .map((ev, stepIdx) => ({ ev, stepIdx, stepNum: stepIdx + 1 }))
        .filter(({ ev }) => ev.is_eligible_danger_event && ev.calibrated_danger_prob !== null),
    [replay.events],
  );

  const firstProb = eligible[0]?.ev.calibrated_danger_prob ?? 0;
  const peakProb = replay.peak_danger_prob;
  const shotStep = replay.events.findIndex((e) => e.event_type === "Shot") + 1;

  // Compute polyline coordinates for Danger-10s probability strip (mapped across full step axis so playhead tracks 1:1)
  const curveLeft = 18;
  const curveRight = 262;
  const curveTop = 16;
  const curveBottom = 58;
  const maxP = Math.max(0.5, ...eligible.map((x) => x.ev.calibrated_danger_prob ?? 0));
  const totalSteps = Math.max(1, replay.events.length);

  const xForStep = useCallback(
    (stepFloat: number) =>
      totalSteps > 1
        ? curveLeft + (stepFloat / (totalSteps - 1)) * (curveRight - curveLeft)
        : (curveLeft + curveRight) / 2,
    [totalSteps],
  );
  const yForProb = useCallback(
    (p: number) => curveBottom - (Math.min(maxP, Math.max(0, p)) / maxP) * (curveBottom - curveTop),
    [maxP],
  );

  const curvePoints = useMemo(
    () =>
      eligible.map((item) => {
        const p = item.ev.calibrated_danger_prob ?? 0;
        return {
          x: xForStep(item.stepIdx),
          y: yForProb(p),
          p,
          stepNum: item.stepNum,
          isPeak: p >= peakProb - 1e-6,
        };
      }),
    [eligible, peakProb, xForStep, yForProb],
  );

  const handlePlaybackFrame = useCallback(
    (state: EvaluatedPlaybackState) => {
      const px = xForStep(state.fractionalStep);
      const py = yForProb(state.dangerProb);
      if (playheadLineRef.current) {
        playheadLineRef.current.setAttribute("x1", px.toFixed(2));
        playheadLineRef.current.setAttribute("x2", px.toFixed(2));
      }
      if (playheadDotRef.current) {
        playheadDotRef.current.setAttribute("cx", px.toFixed(2));
        playheadDotRef.current.setAttribute("cy", py.toFixed(2));
        playheadDotRef.current.setAttribute("fill", dangerProbabilityCss(state.dangerProb));
      }
      if (liveProbSpanRef.current) {
        liveProbSpanRef.current.textContent = state.dangerProb.toFixed(2);
      }
    },
    [xForStep, yForProb],
  );

  // Extract faithful Transformer event occlusion attributions from the final eligible event
  const lastEligible = eligible[eligible.length - 1];
  const eventIndexToStep = useMemo(
    () => new Map(replay.events.map((e, i) => [e.event_index, i + 1])),
    [replay.events],
  );
  const occlusions = useMemo(
    () =>
      [...(lastEligible?.ev.occlusion_attributions ?? [])]
        .sort((a, b) => Math.abs(b.delta_p) - Math.abs(a.delta_p))
        .slice(0, 4),
    [lastEligible],
  );
  const maxAbsOcc = Math.max(0.01, ...occlusions.map((o) => Math.abs(o.delta_p)));

  return (
    <div className="w-full bg-surface-plot border border-rule-structural flex flex-col">
      {/* Diagram Header Bar */}
      <div className="px-4 py-2.5 border-b border-rule-hairline flex flex-wrap items-center justify-between gap-2 bg-surface">
        <div className="flex flex-wrap items-center gap-2.5">
          {has360 && (
            <span className="inline-flex items-center gap-1.5 px-1.5 py-0.5 border border-pitch-emerald bg-surface-plot mono-xs text-pitch-emerald uppercase">
              <span
                className="w-1.5 h-1.5 bg-pitch-emerald inline-block"
                aria-hidden="true"
              />
              360° LIVE REPLAY
            </span>
          )}
          <span className="mono-xs uppercase text-on-surface tabular-nums">
            QATAR 2022 · {replay.match.home_team.toUpperCase()} VS{" "}
            {replay.match.away_team.toUpperCase()} · POSS #{replay.possession}
          </span>
        </div>

        <div className="flex items-center gap-2.5">
          <span className="mono-xs text-muted-ink tabular-nums">
            P̂{" "}
            <span ref={liveProbSpanRef} className="text-on-surface font-semibold">
              {formatFixed(firstProb, 2)}
            </span>{" "}
            / <strong className="text-danger-red">{formatFixed(peakProb, 2)}</strong>
          </span>
          <button
            type="button"
            onClick={() => setIsPlaying((p) => !p)}
            className="px-2.5 py-1 border border-primary bg-surface-plot hover:bg-surface mono-xs text-on-surface transition-colors duration-100"
          >
            {isPlaying ? "Pause" : "Play"}
          </button>
          <Link
            href="/replays/"
            className="mono-xs text-sequence-cobalt hover:underline whitespace-nowrap"
          >
            Inspect {totalReplayCount} replays →
          </Link>
        </div>
      </div>

      {/* Animated 60 fps 2D Half-Pitch Canvas (100% real StatsBomb + 360 coordinates) */}
      <div className="p-3 bg-surface-plot">
        <AnimatedTacticalPitch
          replay={replay}
          data360={data360}
          timeline={timeline}
          mode="half"
          isPlaying={isPlaying}
          speed={0.75}
          loop={true}
          activeStepIndex={activeStepIdx}
          show360Players={has360}
          showCameraCone={has360}
          showAttention={false}
          showMissing360Badge={true}
          compact={true}
          onStepChange={setActiveStepIdx}
          onPlaybackFrame={handlePlaybackFrame}
          ariaLabel={`Animated 2D half-pitch tactical replay showing Qatar 2022 ${replay.match.home_team} vs ${replay.match.away_team} possession ${replay.possession} (${replay.total_events} events, ${coverage360.matched} real StatsBomb 360 freeze-frames)`}
        />
        <div className="mt-2 pt-2 border-t border-rule-hairline flex flex-wrap items-center justify-between gap-2 mono-xs text-muted-ink">
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-pitch-emerald">Solid: Pass</span>
            <span className="text-sequence-cobalt">Dashed: Carry</span>
            {shotStep > 0 && <span className="text-danger-red">Shot (#{shotStep})</span>}
            {has360 && (
              <span className="text-on-surface">
                360: {coverage360.matched}/{coverage360.total} frames
              </span>
            )}
          </div>
          <span className="tabular-nums">
            Step {activeStepIdx + 1}/{replay.events.length} ·{" "}
            {replay.events[activeStepIdx]?.event_type ?? "—"}
          </span>
        </div>
      </div>

      {/* Twin-Strip Tufte Readout Directly Integrated Below Pitch */}
      <div className="grid grid-cols-12 border-t border-rule-hairline bg-surface-plot">
        {/* (A) Step-by-step Danger-10s probability curve with live moving playhead */}
        <div className="col-span-12 sm:col-span-6 min-w-0 p-4 border-b sm:border-b-0 sm:border-r border-rule-hairline flex flex-col gap-2">
          <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-1">
            <span className="mono-xs uppercase text-muted-ink">(A) DANGER-10S P̂</span>
            <span className="mono-xs text-on-surface tabular-nums">
              {formatFixed(firstProb, 2)} → {formatFixed(peakProb, 2)}
            </span>
          </div>
          <svg
            viewBox="0 0 280 78"
            className="w-full h-auto block"
            role="img"
            aria-label={`Danger-10s calibrated probability across ${eligible.length} eligible steps from ${formatFixed(firstProb, 2)} to peak ${formatFixed(peakProb, 2)}`}
          >
            <line x1="16" y1={curveBottom} x2="264" y2={curveBottom} stroke="#E2E8F0" strokeWidth="1" />
            <line
              x1="16"
              y1={curveTop}
              x2="264"
              y2={curveTop}
              stroke="#E2E8F0"
              strokeWidth="1"
              strokeDasharray="2 2"
            />
            <line
              ref={playheadLineRef}
              x1={xForStep(0)}
              y1={curveTop - 4}
              x2={xForStep(0)}
              y2={curveBottom + 2}
              stroke="#0F172A"
              strokeWidth="1.2"
              strokeDasharray="2 2"
            />
            <polyline
              fill="none"
              stroke="#047857"
              strokeWidth="1.75"
              points={curvePoints.map((pt) => `${pt.x},${pt.y}`).join(" ")}
            />
            {curvePoints.map((pt) => (
              <g key={`curve-${pt.stepNum}`}>
                <circle
                  cx={pt.x}
                  cy={pt.y}
                  r={pt.isPeak ? 3.5 : 2.3}
                  fill={pt.isPeak ? "#DC2626" : "#047857"}
                />
                <text
                  x={pt.x}
                  y={72}
                  fill={pt.isPeak ? "#DC2626" : "#475569"}
                  fontFamily="var(--font-jetbrains-mono), monospace"
                  fontSize="8"
                  fontWeight={pt.isPeak ? "600" : "400"}
                  textAnchor="middle"
                >
                  #{pt.stepNum}
                </text>
              </g>
            ))}
            <circle
              ref={playheadDotRef}
              cx={xForStep(0)}
              cy={yForProb(firstProb)}
              r={4}
              fill="#047857"
              stroke="#FFFFFF"
              strokeWidth="1.25"
            />
          </svg>
        </div>

        {/* (B) Transformer Event Occlusion attribution bars */}
        <div className="col-span-12 sm:col-span-6 min-w-0 p-4 flex flex-col gap-2">
          <div className="flex flex-wrap items-baseline justify-between gap-x-2 gap-y-1">
            <span className="mono-xs uppercase text-muted-ink">
              (B) OCCLUSION ΔP (#{lastEligible?.stepNum ?? 0})
            </span>
            <Link
              href="/replays/"
              className="mono-xs text-sequence-cobalt hover:underline tabular-nums max-w-full"
            >
              LAG 0 = {formatFixed(lag0ToLag1Ratio, 1)}× LAG 1
            </Link>
          </div>
          <svg
            viewBox="0 0 280 78"
            className="w-full h-auto block"
            role="img"
            aria-label="Horizontal event occlusion attribution bars for the final eligible event in the sequence"
          >
            <g fontFamily="var(--font-jetbrains-mono), monospace" fontSize="8" fill="#475569">
              {occlusions.map((item, rowIdx) => {
                const stepNumber = eventIndexToStep.get(item.event_index) ?? item.slot + 1;
                const y = 5 + rowIdx * 14;
                const barW = Math.max(4, (Math.abs(item.delta_p) / maxAbsOcc) * 140);
                const isTop = rowIdx === 0;
                const barColor = isTop
                  ? "#DC2626"
                  : item.event_type === "Carry"
                    ? "#2563EB"
                    : item.delta_p >= 0
                      ? "#047857"
                      : "#64748B";
                return (
                  <g key={`occ-${item.event_index}-${item.slot}`}>
                    <text x={2} y={y + 6.5}>
                      #{stepNumber}
                    </text>
                    <rect x={22} y={y} width={barW} height={7} fill={barColor} />
                    <text
                      x={22 + barW + 6}
                      y={y + 6.5}
                      fill={isTop ? "#DC2626" : "#0F172A"}
                      fontWeight={isTop ? "600" : "400"}
                    >
                      {formatSigned(item.delta_p, 3)} ({item.event_type})
                    </text>
                  </g>
                );
              })}
              <text x={2} y={72} fill="#475569">
                Faithful event occlusion (non-attention)
              </text>
            </g>
          </svg>
        </div>
      </div>
    </div>
  );
}
