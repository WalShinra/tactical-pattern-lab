import { drawTacticalPitch, PALETTE } from "./pitchRenderer";
import {
  buildReplayTimeline,
  dangerProbabilityCss,
  evaluatePlaybackState,
  lookupEventPlayer,
  type EvaluatedPlaybackState,
  type ReplayTimeline,
} from "./replayTimeline";
import type { CuratedReplay, Replay360Data } from "./types";

export const EXPORT_WIDTH = 1280;
export const EXPORT_HEIGHT = 720;
export const EXPORT_FPS = 30;
export const EXPORT_END_HOLD_SEC = 1.2;

const PREFERRED_MIME_TYPES = [
  "video/webm;codecs=vp9",
  "video/webm;codecs=vp8",
  "video/webm",
] as const;

export function selectSupportedWebmMimeType(): string | null {
  if (typeof window === "undefined" || typeof MediaRecorder === "undefined") {
    return null;
  }
  if (typeof HTMLCanvasElement === "undefined" || !("captureStream" in HTMLCanvasElement.prototype)) {
    return null;
  }
  if (typeof MediaRecorder.isTypeSupported !== "function") {
    return "video/webm";
  }
  for (const mime of PREFERRED_MIME_TYPES) {
    if (MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return null;
}

export function isWebmExportSupported(): boolean {
  return selectSupportedWebmMimeType() !== null;
}

function slugifyToken(raw: string): string {
  return raw
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

export function buildWebmFilename(replay: CuratedReplay): string {
  const comp =
    replay.evaluation_regime === "external_transfer_euro2024" ? "euro24" : "wc22";
  const stage = slugifyToken(replay.match.stage_name || "match") || "match";
  return `tactical-replay-${comp}-${stage}-poss${replay.possession}.webm`;
}

export interface WebmExportOptions {
  replay: CuratedReplay;
  data360?: Replay360Data | null;
  show360Players: boolean;
  showCameraCone: boolean;
  showAttention: boolean;
  onProgress?: (percent: number) => void;
  signal?: AbortSignal;
}

function drawExportFrame1280x720(
  ctx: CanvasRenderingContext2D,
  replay: CuratedReplay,
  timeline: ReplayTimeline,
  state: EvaluatedPlaybackState,
  data360: Replay360Data | null | undefined,
  options: { show360Players: boolean; showCameraCone: boolean; showAttention: boolean },
) {
  const W = EXPORT_WIDTH;
  const H = EXPORT_HEIGHT;
  const topH = 78;
  const bottomH = 114;
  const pitchAreaH = H - topH - bottomH;

  // Enforce zero drop shadows globally
  ctx.shadowBlur = 0;
  ctx.shadowColor = "transparent";
  ctx.shadowOffsetX = 0;
  ctx.shadowOffsetY = 0;

  // 1. Top Telemetry Bar (#F8F9FA)
  ctx.fillStyle = PALETTE.surface;
  ctx.fillRect(0, 0, W, topH);

  const activeEv = replay.events[state.stepIdx];
  const playerName = activeEv
    ? lookupEventPlayer(data360, replay.match.match_id, activeEv.event_index)
    : null;
  const compLabel =
    replay.evaluation_regime === "external_transfer_euro2024"
      ? "UEFA EURO 2024"
      : "FIFA WORLD CUP 2022";
  const clockStr = activeEv
    ? `${activeEv.minute}:${String(activeEv.second).padStart(2, "0")}`
    : "--:--";

  // Top-left match title & metadata
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillStyle = PALETTE.mutedInk;
  ctx.font = '600 12px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(
    `${compLabel} · ${(replay.match.stage_name || "MATCH").toUpperCase()} · POSS #${replay.possession} (${replay.possession_team_name.toUpperCase()}) · ${clockStr}`,
    28,
    14,
  );

  ctx.fillStyle = PALETTE.ink;
  ctx.font = '600 22px "Space Grotesk", Inter, ui-sans-serif, system-ui, sans-serif';
  ctx.fillText(
    `${replay.match.home_team} ${replay.match.home_score}–${replay.match.away_score} ${replay.match.away_team}`,
    28,
    34,
  );

  // Center-right: current action & player
  const actionSummary = activeEv
    ? `${activeEv.event_type}${playerName ? ` · ${playerName}` : ` · ${activeEv.team_name}`}`
    : "—";
  ctx.textAlign = "right";
  ctx.fillStyle = PALETTE.mutedInk;
  ctx.font = '500 11px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(
    `STEP ${state.stepIdx + 1}/${replay.events.length} · ${replay.play_pattern.toUpperCase()}`,
    W - 220,
    15,
  );
  ctx.fillStyle = PALETTE.ink;
  ctx.font = '600 15px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(actionSummary.slice(0, 44), W - 220, 38);

  // Far right: live Danger-10s P̂ readout box
  const boxX = W - 196;
  const boxY = 12;
  const boxW = 168;
  const boxH = 54;
  ctx.fillStyle = PALETTE.pitch;
  ctx.fillRect(boxX, boxY, boxW, boxH);
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1.25;
  ctx.strokeRect(boxX, boxY, boxW, boxH);

  ctx.textAlign = "left";
  ctx.fillStyle = PALETTE.mutedInk;
  ctx.font = '600 10px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText("DANGER-10S P̂", boxX + 12, boxY + 9);

  ctx.fillStyle = dangerProbabilityCss(state.dangerProb);
  ctx.font = '700 24px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(state.dangerProb.toFixed(3), boxX + 12, boxY + 24);

  // Top bar bottom structural rule
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.moveTo(0, topH - 0.5);
  ctx.lineTo(W, topH - 0.5);
  ctx.stroke();

  // 2. Center Animated 2D Pitch (#FFFFFF)
  ctx.save();
  ctx.translate(0, topH);
  drawTacticalPitch(ctx, W, pitchAreaH, replay, timeline, state, data360, {
    mode: "full",
    show360Players: options.show360Players,
    showCameraCone: options.showCameraCone,
    showAttention: options.showAttention,
    showMissing360Badge: true,
    compact: false,
  });
  ctx.restore();

  // 3. Bottom Bar (#F8F9FA) with synchronized Danger-10s sparkline + attribution
  const botY = H - bottomH;
  ctx.fillStyle = PALETTE.surface;
  ctx.fillRect(0, botY, W, bottomH);

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  ctx.moveTo(0, botY + 0.5);
  ctx.lineTo(W, botY + 0.5);
  ctx.stroke();

  // Sparkline container (left 820px)
  const spX = 32;
  const spY = botY + 26;
  const spW = 790;
  const spH = 66;
  const nEvents = replay.events.length;
  const maxP = Math.max(
    0.45,
    ...replay.events.map((e) => e.calibrated_danger_prob ?? 0),
  );

  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillStyle = PALETTE.mutedInk;
  ctx.font = '600 10.5px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(
    `LIVE DANGER-10S PROBABILITY TRAJECTORY (PEAK P̂ ${replay.peak_danger_prob.toFixed(3)})`,
    spX,
    botY + 9,
  );

  // Sparkline baseline and top dashed ceiling
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.moveTo(spX, spY + spH);
  ctx.lineTo(spX + spW, spY + spH);
  ctx.stroke();

  ctx.strokeStyle = PALETTE.hairline;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.moveTo(spX, spY);
  ctx.lineTo(spX + spW, spY);
  ctx.stroke();
  ctx.setLineDash([]);

  const xForStep = (step: number) =>
    nEvents > 1 ? spX + (step / (nEvents - 1)) * spW : spX + spW / 2;
  const yForProb = (p: number) => spY + spH - (Math.min(maxP, Math.max(0, p)) / maxP) * spH;

  // Polyline across all eligible events
  ctx.strokeStyle = PALETTE.emerald;
  ctx.lineWidth = 2;
  ctx.beginPath();
  let started = false;
  replay.events.forEach((ev, idx) => {
    if (ev.calibrated_danger_prob === null) return;
    const x = xForStep(idx);
    const y = yForProb(ev.calibrated_danger_prob);
    if (!started) {
      ctx.moveTo(x, y);
      started = true;
    } else {
      ctx.lineTo(x, y);
    }
  });
  ctx.stroke();

  // Eligible step dots
  replay.events.forEach((ev, idx) => {
    if (ev.calibrated_danger_prob === null) return;
    ctx.beginPath();
    ctx.arc(xForStep(idx), yForProb(ev.calibrated_danger_prob), 2.5, 0, Math.PI * 2);
    ctx.fillStyle = idx <= state.stepIdx ? PALETTE.emerald : PALETTE.line;
    ctx.fill();
  });

  // Live moving vertical playhead & interpolated point
  const playheadX = xForStep(state.fractionalStep);
  const playheadY = yForProb(state.dangerProb);
  ctx.strokeStyle = PALETTE.ink;
  ctx.lineWidth = 1.4;
  ctx.setLineDash([3, 2]);
  ctx.beginPath();
  ctx.moveTo(playheadX, spY - 4);
  ctx.lineTo(playheadX, spY + spH + 4);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.beginPath();
  ctx.arc(playheadX, playheadY, 4.5, 0, Math.PI * 2);
  ctx.fillStyle = dangerProbabilityCss(state.dangerProb);
  ctx.fill();
  ctx.strokeStyle = PALETTE.pitch;
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Right side of bottom bar: crisp legend & attribution
  const rightX = W - 32;
  ctx.textAlign = "right";
  ctx.textBaseline = "top";
  ctx.fillStyle = PALETTE.ink;
  ctx.font = '600 12px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText("TacticalPatternLab · StatsBomb Open Data & 360", rightX, botY + 34);

  ctx.fillStyle = PALETTE.mutedInk;
  ctx.font = '500 10.5px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.fillText(
    "Filled Cobalt/Emerald: Possession Team · Outlined Slate/Red: Defenders · Diamond: GK",
    rightX,
    botY + 56,
  );
  ctx.fillText(
    "Platt-calibrated Causal Transformer (k=8) · 120×80 Canonical Pitch",
    rightX,
    botY + 74,
  );
}

/**
 * Records a 1280x720 HD WebM clip at 1x speed (from step 1 to end + 1.2s end hold)
 * using native Canvas.captureStream(30) + MediaRecorder, and triggers automatic download.
 */
export async function exportReplayToWebm(opts: WebmExportOptions): Promise<string> {
  const mimeType = selectSupportedWebmMimeType();
  if (!mimeType) {
    throw new Error("WebM recording via MediaRecorder is not supported in this browser.");
  }

  const canvas = document.createElement("canvas");
  canvas.width = EXPORT_WIDTH;
  canvas.height = EXPORT_HEIGHT;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Could not initialize 2D canvas context for WebM export.");
  }

  const timeline = buildReplayTimeline(opts.replay);
  const totalPlaySec = Math.max(0.5, timeline.totalDurationSec);
  const totalRecordSec = totalPlaySec + EXPORT_END_HOLD_SEC;

  const stream = canvas.captureStream(EXPORT_FPS);
  const chunks: BlobPart[] = [];
  const recorder = new MediaRecorder(stream, {
    mimeType,
    videoBitsPerSecond: 4_500_000,
  });

  recorder.ondataavailable = (evt) => {
    if (evt.data && evt.data.size > 0) {
      chunks.push(evt.data);
    }
  };

  const stoppedPromise = new Promise<Blob>((resolve, reject) => {
    recorder.onstop = () => {
      resolve(new Blob(chunks, { type: mimeType }));
    };
    recorder.onerror = () => {
      reject(new Error("MediaRecorder encountered an error during WebM capture."));
    };
  });

  const renderOpts = {
    show360Players: opts.show360Players,
    showCameraCone: opts.showCameraCone,
    showAttention: opts.showAttention,
  };

  // Render initial frame before starting recorder so frame 0 is guaranteed clean
  const initialState = evaluatePlaybackState(timeline, 0);
  drawExportFrame1280x720(ctx, opts.replay, timeline, initialState, opts.data360, renderOpts);

  recorder.start(100);
  opts.onProgress?.(0);

  const startPerf = performance.now();
  await new Promise<void>((resolve, reject) => {
    let rafId = 0;

    const cleanupTracks = () => {
      stream.getTracks().forEach((t) => t.stop());
    };

    const tick = () => {
      if (opts.signal?.aborted) {
        window.cancelAnimationFrame(rafId);
        if (recorder.state !== "inactive") recorder.stop();
        cleanupTracks();
        reject(new Error("Export cancelled."));
        return;
      }

      const elapsedSec = (performance.now() - startPerf) / 1000;
      const clampedPlayTime = Math.min(totalPlaySec, elapsedSec);
      const state = evaluatePlaybackState(timeline, clampedPlayTime);
      drawExportFrame1280x720(ctx, opts.replay, timeline, state, opts.data360, renderOpts);

      const pct = Math.min(99, Math.round((elapsedSec / totalRecordSec) * 100));
      opts.onProgress?.(pct);

      if (elapsedSec >= totalRecordSec) {
        opts.onProgress?.(100);
        if (recorder.state !== "inactive") {
          recorder.stop();
        }
        cleanupTracks();
        resolve();
        return;
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
  });

  const blob = await stoppedPromise;
  const filename = buildWebmFilename(opts.replay);
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);

  return filename;
}
