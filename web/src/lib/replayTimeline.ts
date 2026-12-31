import type {
  CuratedReplay,
  Replay360Data,
  ReplayEvent,
  StatsBomb360Frame,
} from "./types";

export const MIN_TRANSITION_SEC = 0.4;
export const MAX_TRANSITION_SEC = 1.6;
export const FINAL_ACTION_DURATION_SEC = 0.85;
export const FINAL_HOLD_DURATION_SEC = 0.6;
export const FRAME_CROSSFADE_SEC = 0.22;

export type TransitionMotionKind = "pass" | "shot" | "carry" | "contact" | "stationary";

export interface PeakOcclusionInfo {
  stepIdx: number;
  eventIndex: number;
  eventType: string;
  deltaP: number;
  x: number;
  y: number;
}

export interface TimelineSegment {
  stepIdx: number;
  nextStepIdx: number;
  startSec: number;
  endSec: number;
  durationSec: number;
  startX: number;
  startY: number;
  endX: number;
  endY: number;
  controlX: number;
  controlY: number;
  motionKind: TransitionMotionKind;
  startProb: number;
  endProb: number;
  isShotFlight: boolean;
}

export interface ReplayTimeline {
  segments: TimelineSegment[];
  totalDurationSec: number;
  stepStartTimes: number[];
  probAnchors: number[];
  peakOcclusion: PeakOcclusionInfo | null;
}

export interface BallTrailPoint {
  x: number;
  y: number;
  alpha: number;
}

export interface EvaluatedPlaybackState {
  timeSec: number;
  stepIdx: number;
  prevStepIdx: number | null;
  segmentIdx: number;
  segmentProgress: number;
  fractionalStep: number;
  ballX: number;
  ballY: number;
  ballTrail: BallTrailPoint[];
  dangerProb: number;
  motionKind: TransitionMotionKind;
  isShotFlight: boolean;
  contactRingProgress: number | null;
  contactX: number;
  contactY: number;
  crossfadeAlpha: number;
  peakOcclusionElapsedSec: number | null;
}

const CONTACT_EVENT_TYPES = new Set([
  "Ball Recovery",
  "Duel",
  "Interception",
  "Tackle",
  "Block",
  "Clearance",
  "Pressure",
  "Dispossessed",
  "Dribbled Past",
  "50/50",
  "Foul Committed",
  "Foul Won",
  "Shield",
  "Miscontrol",
]);

export function make360EventKey(matchId: number, eventIndex: number): string {
  return `${matchId}:${eventIndex}`;
}

/**
 * Strictly look up a real StatsBomb 360 freeze-frame by (matchId, eventIndex).
 * Never synthesizes, fabricates, or interpolates missing frames.
 */
export function lookup360Frame(
  data: Replay360Data | null | undefined,
  matchId: number,
  eventIndex: number,
): StatsBomb360Frame | null {
  if (!data?.frames) return null;
  const frame = data.frames[make360EventKey(matchId, eventIndex)];
  if (!frame || !Array.isArray(frame.ff)) return null;
  return frame;
}

export function lookupEventPlayer(
  data: Replay360Data | null | undefined,
  matchId: number,
  eventIndex: number,
): string | null {
  if (!data?.players) return null;
  const name = data.players[make360EventKey(matchId, eventIndex)];
  return typeof name === "string" && name.trim().length > 0 ? name : null;
}

export function countReplay360Frames(
  replay: CuratedReplay,
  data: Replay360Data | null | undefined,
): { matched: number; total: number } {
  const total = replay.events.length;
  if (!data?.frames) return { matched: 0, total };
  let matched = 0;
  for (const ev of replay.events) {
    if (lookup360Frame(data, replay.match.match_id, ev.event_index) !== null) {
      matched += 1;
    }
  }
  return { matched, total };
}

export function classifyEventMotion(ev: ReplayEvent): TransitionMotionKind {
  if (ev.event_type === "Shot") return "shot";
  if (ev.event_type === "Pass") return "pass";
  if (ev.event_type === "Carry" || ev.event_type === "Dribble") return "carry";
  if (CONTACT_EVENT_TYPES.has(ev.event_type)) return "contact";
  return "stationary";
}

export function clampTransitionDuration(deltaSeconds: number): number {
  if (!Number.isFinite(deltaSeconds) || deltaSeconds <= 0) {
    return MIN_TRANSITION_SEC;
  }
  return Math.min(MAX_TRANSITION_SEC, Math.max(MIN_TRANSITION_SEC, deltaSeconds));
}

export function findPeakOcclusionEvent(replay: CuratedReplay): PeakOcclusionInfo | null {
  const eventIdxToStep = new Map<number, number>();
  replay.events.forEach((ev, idx) => {
    eventIdxToStep.set(ev.event_index, idx);
  });

  let best: PeakOcclusionInfo | null = null;
  for (const ev of replay.events) {
    if (!ev.occlusion_attributions || ev.occlusion_attributions.length === 0) continue;
    for (const item of ev.occlusion_attributions) {
      if (!Number.isFinite(item.delta_p)) continue;
      const stepIdx = eventIdxToStep.get(item.event_index);
      if (stepIdx === undefined) continue;
      const targetEv = replay.events[stepIdx];
      if (targetEv.x === null || targetEv.y === null) continue;
      if (best === null || Math.abs(item.delta_p) > Math.abs(best.deltaP)) {
        best = {
          stepIdx,
          eventIndex: item.event_index,
          eventType: item.event_type,
          deltaP: item.delta_p,
          x: targetEv.x,
          y: targetEv.y,
        };
      }
    }
  }
  return best;
}

function resolveAnchorCoords(events: ReplayEvent[], idx: number): [number, number] {
  const ev = events[idx];
  if (ev && ev.x !== null && ev.y !== null) {
    return [ev.x, ev.y];
  }
  for (let i = idx - 1; i >= 0; i -= 1) {
    if (events[i].x !== null && events[i].y !== null) {
      return [events[i].x as number, events[i].y as number];
    }
  }
  for (let i = idx + 1; i < events.length; i += 1) {
    if (events[i].x !== null && events[i].y !== null) {
      return [events[i].x as number, events[i].y as number];
    }
  }
  return [60, 40];
}

function computeProbAnchors(events: ReplayEvent[]): number[] {
  const firstValid =
    events.find((e) => e.calibrated_danger_prob !== null)?.calibrated_danger_prob ?? 0;
  let lastValid = firstValid;
  return events.map((ev) => {
    if (ev.calibrated_danger_prob !== null && Number.isFinite(ev.calibrated_danger_prob)) {
      lastValid = ev.calibrated_danger_prob;
    }
    return lastValid;
  });
}

function computeCarryControlPoint(
  x0: number,
  y0: number,
  x1: number,
  y1: number,
  eventIndex: number,
): [number, number] {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const dist = Math.hypot(dx, dy);
  if (dist < 1.2) {
    return [(x0 + x1) / 2, (y0 + y1) / 2];
  }
  const mx = (x0 + x1) / 2;
  const my = (y0 + y1) / 2;
  const nx = -dy / dist;
  const ny = dx / dist;
  const sign = eventIndex % 2 === 0 ? 1 : -1;
  const offset = Math.min(2.4, dist * 0.14) * sign;
  return [mx + nx * offset, my + ny * offset];
}

export function buildReplayTimeline(replay: CuratedReplay): ReplayTimeline {
  const events = replay.events;
  const n = events.length;
  const probAnchors = computeProbAnchors(events);
  const peakOcclusion = findPeakOcclusionEvent(replay);

  if (n === 0) {
    return {
      segments: [],
      totalDurationSec: 0,
      stepStartTimes: [],
      probAnchors: [],
      peakOcclusion: null,
    };
  }

  const segments: TimelineSegment[] = [];
  const stepStartTimes: number[] = [];
  let cursor = 0;

  for (let i = 0; i < n; i += 1) {
    stepStartTimes.push(cursor);
    const ev = events[i];
    const [sx, sy] = resolveAnchorCoords(events, i);
    const motionKind = classifyEventMotion(ev);
    const isLast = i === n - 1;

    if (!isLast) {
      const nextEv = events[i + 1];
      const deltaTs = nextEv.timestamp_seconds - ev.timestamp_seconds;
      const durationSec = clampTransitionDuration(deltaTs);
      const isShot = ev.event_type === "Shot" && ev.end_x !== null && ev.end_y !== null;
      const [ex, ey] = isShot
        ? [ev.end_x as number, ev.end_y as number]
        : nextEv.x !== null && nextEv.y !== null
          ? [nextEv.x, nextEv.y]
          : ev.end_x !== null && ev.end_y !== null
            ? [ev.end_x, ev.end_y]
            : [sx, sy];

      const [cx, cy] =
        motionKind === "carry"
          ? computeCarryControlPoint(sx, sy, ex, ey, ev.event_index)
          : [(sx + ex) / 2, (sy + ey) / 2];

      segments.push({
        stepIdx: i,
        nextStepIdx: i + 1,
        startSec: cursor,
        endSec: cursor + durationSec,
        durationSec,
        startX: sx,
        startY: sy,
        endX: ex,
        endY: ey,
        controlX: cx,
        controlY: cy,
        motionKind,
        startProb: probAnchors[i],
        endProb: probAnchors[i + 1],
        isShotFlight: isShot,
      });
      cursor += durationSec;
    } else {
      const hasEndTarget =
        ev.end_x !== null &&
        ev.end_y !== null &&
        Math.hypot((ev.end_x as number) - sx, (ev.end_y as number) - sy) >= 0.8;
      const ex = hasEndTarget ? (ev.end_x as number) : sx;
      const ey = hasEndTarget ? (ev.end_y as number) : sy;
      const isShot = ev.event_type === "Shot" && hasEndTarget;
      const durationSec = hasEndTarget ? FINAL_ACTION_DURATION_SEC : FINAL_HOLD_DURATION_SEC;
      const [cx, cy] =
        motionKind === "carry" && hasEndTarget
          ? computeCarryControlPoint(sx, sy, ex, ey, ev.event_index)
          : [(sx + ex) / 2, (sy + ey) / 2];

      segments.push({
        stepIdx: i,
        nextStepIdx: i,
        startSec: cursor,
        endSec: cursor + durationSec,
        durationSec,
        startX: sx,
        startY: sy,
        endX: ex,
        endY: ey,
        controlX: cx,
        controlY: cy,
        motionKind: hasEndTarget ? motionKind : "stationary",
        startProb: probAnchors[i],
        endProb: probAnchors[i],
        isShotFlight: isShot,
      });
      cursor += durationSec;
    }
  }

  return {
    segments,
    totalDurationSec: cursor,
    stepStartTimes,
    probAnchors,
    peakOcclusion,
  };
}

function easeSegmentProgress(kind: TransitionMotionKind, u: number): number {
  const clamped = Math.min(1, Math.max(0, u));
  if (kind === "shot") {
    return 1 - Math.pow(1 - clamped, 1.55);
  }
  if (kind === "pass") {
    return 1 - Math.pow(1 - clamped, 2.0);
  }
  if (kind === "carry") {
    // Smooth S-curve for dribble/carry motion
    return clamped < 0.5
      ? 2 * clamped * clamped
      : 1 - Math.pow(-2 * clamped + 2, 2) / 2;
  }
  if (kind === "contact") {
    // Hold briefly at contact impact point, then glide cleanly to next event
    if (clamped < 0.35) return 0;
    const t = (clamped - 0.35) / 0.65;
    return 1 - Math.pow(1 - t, 2);
  }
  return clamped;
}

function sampleSegmentPoint(seg: TimelineSegment, rawU: number): [number, number] {
  const t = easeSegmentProgress(seg.motionKind, rawU);
  if (seg.motionKind === "carry") {
    const inv = 1 - t;
    const x = inv * inv * seg.startX + 2 * inv * t * seg.controlX + t * t * seg.endX;
    const y = inv * inv * seg.startY + 2 * inv * t * seg.controlY + t * t * seg.endY;
    return [x, y];
  }
  return [
    seg.startX + (seg.endX - seg.startX) * t,
    seg.startY + (seg.endY - seg.startY) * t,
  ];
}

export function evaluatePlaybackState(
  timeline: ReplayTimeline,
  rawTimeSec: number,
): EvaluatedPlaybackState {
  if (timeline.segments.length === 0) {
    return {
      timeSec: 0,
      stepIdx: 0,
      prevStepIdx: null,
      segmentIdx: 0,
      segmentProgress: 0,
      fractionalStep: 0,
      ballX: 60,
      ballY: 40,
      ballTrail: [],
      dangerProb: 0,
      motionKind: "stationary",
      isShotFlight: false,
      contactRingProgress: null,
      contactX: 60,
      contactY: 40,
      crossfadeAlpha: 1,
      peakOcclusionElapsedSec: null,
    };
  }

  const timeSec = Math.min(timeline.totalDurationSec, Math.max(0, rawTimeSec));

  // Locate active segment
  let segIdx = timeline.segments.length - 1;
  for (let i = 0; i < timeline.segments.length; i += 1) {
    if (timeSec < timeline.segments[i].endSec) {
      segIdx = i;
      break;
    }
  }
  const seg = timeline.segments[segIdx];
  const elapsedInSeg = Math.max(0, timeSec - seg.startSec);
  const u = seg.durationSec > 0 ? Math.min(1, elapsedInSeg / seg.durationSec) : 1;

  const [ballX, ballY] = sampleSegmentPoint(seg, u);

  // Build fading ball trail samples behind current position
  const ballTrail: BallTrailPoint[] = [];
  if (
    (seg.motionKind === "pass" || seg.motionKind === "shot" || seg.motionKind === "carry") &&
    Math.hypot(seg.endX - seg.startX, seg.endY - seg.startY) >= 0.8
  ) {
    const sampleCount = seg.motionKind === "carry" ? 10 : 14;
    const span = seg.motionKind === "shot" ? 0.55 : 0.42;
    for (let k = sampleCount; k >= 1; k -= 1) {
      const trailU = Math.max(0, u - (k / sampleCount) * span);
      if (trailU >= u - 1e-4) continue;
      const [tx, ty] = sampleSegmentPoint(seg, trailU);
      const fade = 1 - k / (sampleCount + 1);
      ballTrail.push({ x: tx, y: ty, alpha: fade * fade });
    }
  }

  const dangerProb = seg.startProb + (seg.endProb - seg.startProb) * u;
  const fractionalStep =
    seg.nextStepIdx > seg.stepIdx ? seg.stepIdx + u : seg.stepIdx;

  const prevStepIdx = seg.stepIdx > 0 ? seg.stepIdx - 1 : null;
  const crossfadeAlpha =
    prevStepIdx === null ? 1 : Math.min(1, elapsedInSeg / FRAME_CROSSFADE_SEC);

  const contactRingProgress = seg.motionKind === "contact" ? u : null;

  let peakOcclusionElapsedSec: number | null = null;
  if (timeline.peakOcclusion !== null) {
    const peakStart = timeline.stepStartTimes[timeline.peakOcclusion.stepIdx];
    if (peakStart !== undefined && timeSec >= peakStart) {
      peakOcclusionElapsedSec = timeSec - peakStart;
    }
  }

  return {
    timeSec,
    stepIdx: seg.stepIdx,
    prevStepIdx,
    segmentIdx: segIdx,
    segmentProgress: u,
    fractionalStep,
    ballX,
    ballY,
    ballTrail,
    dangerProb,
    motionKind: seg.motionKind,
    isShotFlight: seg.isShotFlight,
    contactRingProgress,
    contactX: seg.startX,
    contactY: seg.startY,
    crossfadeAlpha,
    peakOcclusionElapsedSec,
  };
}

export interface RgbColor {
  r: number;
  g: number;
  b: number;
}

const EMERALD_RGB: RgbColor = { r: 4, g: 120, b: 87 }; // #047857
const AMBER_RGB: RgbColor = { r: 217, g: 119, b: 6 }; // #D97706
const SIGNAL_RED_RGB: RgbColor = { r: 220, g: 38, b: 38 }; // #DC2626

function lerpRgb(a: RgbColor, b: RgbColor, t: number): RgbColor {
  const c = Math.min(1, Math.max(0, t));
  return {
    r: Math.round(a.r + (b.r - a.r) * c),
    g: Math.round(a.g + (b.g - a.g) * c),
    b: Math.round(a.b + (b.b - a.b) * c),
  };
}

/**
 * Smoothly shifts Emerald (#047857) -> Tabular Amber (#D97706) -> Signal Red (#DC2626)
 * as calibrated Danger-10s probability rises.
 */
export function dangerProbabilityRgb(prob: number): RgbColor {
  const p = Number.isFinite(prob) ? Math.min(1, Math.max(0, prob)) : 0;
  if (p <= 0.12) return EMERALD_RGB;
  if (p <= 0.36) {
    return lerpRgb(EMERALD_RGB, AMBER_RGB, (p - 0.12) / (0.36 - 0.12));
  }
  if (p <= 0.62) {
    return lerpRgb(AMBER_RGB, SIGNAL_RED_RGB, (p - 0.36) / (0.62 - 0.36));
  }
  return SIGNAL_RED_RGB;
}

export function dangerProbabilityCss(prob: number, alpha = 1): string {
  const { r, g, b } = dangerProbabilityRgb(prob);
  if (alpha >= 1) return `rgb(${r}, ${g}, ${b})`;
  return `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`;
}
