import {
  dangerProbabilityCss,
  lookup360Frame,
  type EvaluatedPlaybackState,
  type ReplayTimeline,
} from "./replayTimeline";
import type {
  CuratedReplay,
  Replay360Data,
  ReplayEvent,
  StatsBomb360Frame,
} from "./types";

// Swiss Technical Monograph Palette (zero drop shadows)
export const PALETTE = {
  surface: "#F8F9FA",
  pitch: "#FFFFFF",
  ink: "#0F172A",
  mutedInk: "#475569",
  line: "#CBD5E1",
  hairline: "#E2E8F0",
  emerald: "#047857",
  cobalt: "#2563EB",
  amber: "#D97706",
  red: "#DC2626",
} as const;

export type PitchMode = "full" | "half";

export interface PitchGeometry {
  width: number;
  height: number;
  padLeft: number;
  padRight: number;
  padTop: number;
  padBottom: number;
  pitchX: number;
  pitchY: number;
  pitchW: number;
  pitchH: number;
  minX: number;
  maxX: number;
  minY: number;
  maxY: number;
  scaleX: number;
  scaleY: number;
  sx: (x: number) => number;
  sy: (y: number) => number;
}

export interface PitchRenderOptions {
  mode: PitchMode;
  show360Players: boolean;
  showCameraCone: boolean;
  showAttention: boolean;
  showMissing360Badge?: boolean;
  compact?: boolean;
}

export function computePitchGeometry(
  width: number,
  height: number,
  mode: PitchMode,
  compact = false,
): PitchGeometry {
  const isHalf = mode === "half";
  const padLeft = compact ? 16 : 22;
  const padRight = compact ? 22 : 28;
  const padTop = compact ? 14 : 18;
  const padBottom = compact ? 16 : 20;

  const availW = Math.max(80, width - padLeft - padRight);
  const availH = Math.max(60, height - padTop - padBottom);

  const minX = isHalf ? 60 : 0;
  const maxX = 120;
  const minY = 0;
  const maxY = 80;
  const domainW = maxX - minX;
  const domainH = maxY - minY;
  const targetAspect = domainW / domainH; // 1.5 for full, 0.75 for half — keep readable proportion

  let pitchW = availW;
  let pitchH = availH;
  if (!isHalf) {
    if (availW / availH > targetAspect) {
      pitchH = availH;
      pitchW = pitchH * targetAspect;
    } else {
      pitchW = availW;
      pitchH = pitchW / targetAspect;
    }
  }

  const pitchX = padLeft + (availW - pitchW) / 2;
  const pitchY = padTop + (availH - pitchH) / 2;
  const scaleX = pitchW / domainW;
  const scaleY = pitchH / domainH;

  return {
    width,
    height,
    padLeft,
    padRight,
    padTop,
    padBottom,
    pitchX,
    pitchY,
    pitchW,
    pitchH,
    minX,
    maxX,
    minY,
    maxY,
    scaleX,
    scaleY,
    sx: (x: number) => pitchX + (x - minX) * scaleX,
    sy: (y: number) => pitchY + (y - minY) * scaleY,
  };
}

function getEventColor(ev: ReplayEvent): string {
  if (ev.event_type === "Shot") return PALETTE.red;
  if (!ev.is_possession_team) return PALETTE.amber;
  if (ev.event_type === "Carry" || ev.event_type === "Dribble") return PALETTE.cobalt;
  return PALETTE.emerald;
}

function drawPitchMarkings(ctx: CanvasRenderingContext2D, g: PitchGeometry, mode: PitchMode) {
  const isHalf = mode === "half";
  const { sx, sy, pitchX, pitchY, pitchW, pitchH } = g;

  // Pitch background (#FFFFFF) & outer boundary (#CBD5E1)
  ctx.fillStyle = PALETTE.pitch;
  ctx.fillRect(pitchX, pitchY, pitchW, pitchH);

  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1.25;
  ctx.setLineDash([]);
  ctx.strokeRect(pitchX, pitchY, pitchW, pitchH);

  const centerY = sy(40);
  const centerCircleRx = 10 * g.scaleX;
  const centerCircleRy = 10 * g.scaleY;

  if (!isHalf) {
    // Halfway line
    const halfX = sx(60);
    ctx.beginPath();
    ctx.moveTo(halfX, pitchY);
    ctx.lineTo(halfX, pitchY + pitchH);
    ctx.stroke();

    // Center circle & spot
    ctx.beginPath();
    ctx.ellipse(halfX, centerY, centerCircleRx, centerCircleRy, 0, 0, Math.PI * 2);
    ctx.stroke();

    ctx.fillStyle = PALETTE.line;
    ctx.beginPath();
    ctx.arc(halfX, centerY, 2.5, 0, Math.PI * 2);
    ctx.fill();

    // Left (defending) penalty box & 6-yard box
    ctx.strokeRect(sx(0), sy(18), sx(18) - sx(0), sy(62) - sy(18));
    ctx.strokeRect(sx(0), sy(30), sx(6) - sx(0), sy(50) - sy(30));

    // Left penalty spot
    ctx.beginPath();
    ctx.arc(sx(12), centerY, 2.3, 0, Math.PI * 2);
    ctx.fill();

    // Left penalty arc (10 yards from (12,40), clipped to x >= 18)
    const arcHalfAngle = Math.acos(6 / 10);
    ctx.beginPath();
    ctx.ellipse(sx(12), centerY, centerCircleRx, centerCircleRy, 0, -arcHalfAngle, arcHalfAngle);
    ctx.stroke();

    // Left goal mouth
    ctx.strokeStyle = "#94A3B8";
    ctx.strokeRect(sx(0) - 7, sy(36), 7, sy(44) - sy(36));
    ctx.strokeStyle = PALETTE.line;
  } else {
    // Half-pitch halfway arc on left edge
    ctx.beginPath();
    ctx.ellipse(pitchX, centerY, centerCircleRx, centerCircleRy, 0, -Math.PI / 2, Math.PI / 2);
    ctx.stroke();

    ctx.fillStyle = PALETTE.line;
    ctx.beginPath();
    ctx.arc(pitchX, centerY, 2.3, 0, Math.PI * 2);
    ctx.fill();
  }

  // Right (attacking) penalty box & 6-yard box
  ctx.strokeStyle = PALETTE.line;
  ctx.strokeRect(sx(102), sy(18), sx(120) - sx(102), sy(62) - sy(18));
  ctx.strokeRect(sx(114), sy(30), sx(120) - sx(114), sy(50) - sy(30));

  // Right penalty spot
  ctx.fillStyle = PALETTE.line;
  ctx.beginPath();
  ctx.arc(sx(108), centerY, 2.3, 0, Math.PI * 2);
  ctx.fill();

  // Right penalty arc (10 yards from (108,40), clipped to x <= 102)
  const arcHalfAngle = Math.acos(6 / 10);
  ctx.beginPath();
  ctx.ellipse(
    sx(108),
    centerY,
    centerCircleRx,
    centerCircleRy,
    0,
    Math.PI - arcHalfAngle,
    Math.PI + arcHalfAngle,
  );
  ctx.stroke();

  // Attacking goal mouth (high contrast #0F172A)
  ctx.strokeStyle = PALETTE.ink;
  ctx.lineWidth = 1.6;
  ctx.strokeRect(sx(120), sy(36), 9, sy(44) - sy(36));

  // Crisp mono coordinate ticks along bottom edge
  ctx.fillStyle = PALETTE.mutedInk;
  ctx.font = '500 9.5px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
  ctx.textBaseline = "bottom";
  ctx.textAlign = "left";
  ctx.fillText(isHalf ? "x=60.0" : "x=0.0", pitchX + 5, pitchY + pitchH - 4);
  if (!isHalf) {
    ctx.textAlign = "center";
    ctx.fillText("60.0", sx(60), pitchY + pitchH - 4);
  }
  ctx.textAlign = "right";
  ctx.fillText("120.0", sx(120) - 5, pitchY + pitchH - 4);
}

function drawVisibleAreaPolygon(
  ctx: CanvasRenderingContext2D,
  g: PitchGeometry,
  frame: StatsBomb360Frame,
  opacity: number,
) {
  if (opacity <= 0.01 || !frame.va || frame.va.length < 3) return;

  ctx.save();
  // Clip camera cone cleanly to pitch interior
  ctx.beginPath();
  ctx.rect(g.pitchX, g.pitchY, g.pitchW, g.pitchH);
  ctx.clip();

  ctx.beginPath();
  frame.va.forEach(([vx, vy], idx) => {
    const px = g.sx(vx);
    const py = g.sy(vy);
    if (idx === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.closePath();

  ctx.fillStyle = `rgba(15, 23, 42, ${(0.045 * opacity).toFixed(4)})`;
  ctx.fill();

  ctx.strokeStyle = `rgba(100, 116, 139, ${(0.38 * opacity).toFixed(4)})`;
  ctx.lineWidth = 1;
  ctx.setLineDash([4, 3]);
  ctx.stroke();
  ctx.restore();
}

function draw360PlayersLayer(
  ctx: CanvasRenderingContext2D,
  g: PitchGeometry,
  frame: StatsBomb360Frame,
  opacity: number,
  compact: boolean,
) {
  if (opacity <= 0.01 || !frame.ff || frame.ff.length === 0) return;

  const baseR = compact ? 4.4 : 5.2;

  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.setLineDash([]);

  for (const player of frame.ff) {
    const [pxCoord, pyCoord, teammate, actor, keeper] = player;
    if (pxCoord < g.minX - 4 || pxCoord > g.maxX + 6) continue;
    const x = g.sx(pxCoord);
    const y = g.sy(pyCoord);

    if (keeper === 1) {
      // Distinct diamond marker for goalkeepers
      const d = baseR + 1.4;
      ctx.beginPath();
      ctx.moveTo(x, y - d);
      ctx.lineTo(x + d, y);
      ctx.lineTo(x, y + d);
      ctx.lineTo(x - d, y);
      ctx.closePath();
      ctx.fillStyle = teammate === 1 ? PALETTE.emerald : PALETTE.surface;
      ctx.fill();
      ctx.strokeStyle = teammate === 1 ? PALETTE.pitch : PALETTE.ink;
      ctx.lineWidth = 1.75;
      ctx.stroke();
    } else if (teammate === 1) {
      // Attacking / possession team: filled Cobalt (or Emerald for actor)
      if (actor === 1) {
        ctx.beginPath();
        ctx.arc(x, y, baseR + 3.4, 0, Math.PI * 2);
        ctx.strokeStyle = PALETTE.ink;
        ctx.lineWidth = 1.35;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(x, y, baseR, 0, Math.PI * 2);
      ctx.fillStyle = actor === 1 ? PALETTE.emerald : PALETTE.cobalt;
      ctx.fill();
      ctx.strokeStyle = PALETTE.pitch;
      ctx.lineWidth = 1.4;
      ctx.stroke();
    } else {
      // Defending team: outlined Slate/Red circles
      if (actor === 1) {
        ctx.beginPath();
        ctx.arc(x, y, baseR + 3.4, 0, Math.PI * 2);
        ctx.strokeStyle = PALETTE.red;
        ctx.lineWidth = 1.35;
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.arc(x, y, baseR, 0, Math.PI * 2);
      ctx.fillStyle = PALETTE.pitch;
      ctx.fill();
      ctx.strokeStyle = actor === 1 ? PALETTE.red : PALETTE.mutedInk;
      ctx.lineWidth = 1.8;
      ctx.stroke();
    }
  }

  ctx.restore();
}

function drawArrowHead(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  color: string,
  size = 6.5,
) {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  ctx.save();
  ctx.translate(x2, y2);
  ctx.rotate(angle);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(-size, -size * 0.45);
  ctx.lineTo(-size, size * 0.45);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
}

function getNodeOffsets(events: ReplayEvent[]): Array<{ dx: number; dy: number }> {
  const offsets: Array<{ dx: number; dy: number }> = [];
  for (let i = 0; i < events.length; i += 1) {
    const ev = events[i];
    let dx = 0;
    let dy = 0;
    if (ev.x !== null && ev.y !== null) {
      for (let j = 0; j < i; j += 1) {
        const prev = events[j];
        if (
          prev.x !== null &&
          prev.y !== null &&
          Math.abs(prev.x - ev.x) < 0.4 &&
          Math.abs(prev.y - ev.y) < 0.4
        ) {
          dx += 10;
          dy -= 10;
        }
      }
    }
    offsets.push({ dx, dy });
  }
  return offsets;
}

function drawActionVectorsAndNodes(
  ctx: CanvasRenderingContext2D,
  g: PitchGeometry,
  replay: CuratedReplay,
  state: EvaluatedPlaybackState,
  showAttention: boolean,
  compact: boolean,
) {
  const events = replay.events;
  const activeIdx = state.stepIdx;

  // Resolve descriptive attention weights from active (or nearest preceding) eligible event
  const attnMap = new Map<number, number>();
  if (showAttention) {
    let sourceEv: ReplayEvent | null = null;
    for (let i = activeIdx; i >= 0; i -= 1) {
      const candidate = events[i];
      if (candidate.descriptive_attention_weights?.values?.length) {
        sourceEv = candidate;
        break;
      }
    }
    if (sourceEv?.descriptive_attention_weights?.values) {
      for (const item of sourceEv.descriptive_attention_weights.values) {
        attnMap.set(item.event_index, item.weight);
      }
    }
  }

  // 1. Historical & future event vectors
  for (let idx = 0; idx < events.length; idx += 1) {
    const ev = events[idx];
    if (ev.x === null || ev.y === null || ev.end_x === null || ev.end_y === null) continue;
    if (Math.hypot(ev.end_x - ev.x, ev.end_y - ev.y) < 0.8) continue;

    const isFuture = idx > activeIdx;
    const isActive = idx === activeIdx;
    const color = getEventColor(ev);
    const x1 = g.sx(ev.x);
    const y1 = g.sy(ev.y);
    const x2 = g.sx(ev.end_x);
    const y2 = g.sy(ev.end_y);

    // If active step, draw partial vector up to ball progress; if past, draw full; if future, ghosted
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    const trim = ev.event_type === "Shot" ? 2 : 9;
    const endX = len > trim + 4 ? x2 - (dx / len) * trim : x2;
    const endY = len > trim + 4 ? y2 - (dy / len) * trim : y2;

    ctx.save();
    ctx.globalAlpha = isFuture ? 0.14 : isActive ? 0.92 : 0.62;
    ctx.strokeStyle = color;
    ctx.lineWidth = ev.event_type === "Shot" ? 2.1 : isActive ? 1.85 : 1.45;
    if (ev.event_type === "Carry" || ev.event_type === "Dribble") {
      ctx.setLineDash([5, 3]);
    } else if (!ev.is_possession_team) {
      ctx.setLineDash([2, 2]);
    } else {
      ctx.setLineDash([]);
    }

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(endX, endY);
    ctx.stroke();

    if (ev.is_possession_team) {
      ctx.setLineDash([]);
      drawArrowHead(ctx, x1, y1, endX, endY, color, isActive ? 6.5 : 5.5);
    }
    ctx.restore();
  }

  // 2. Numbered Event Nodes (plus optional descriptive attention rings)
  const offsets = getNodeOffsets(events);
  const nodeR = compact ? 7.2 : 8.2;

  ctx.save();
  ctx.font = `600 ${compact ? 8 : 8.5}px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.setLineDash([]);

  for (let idx = 0; idx < events.length; idx += 1) {
    const ev = events[idx];
    if (ev.x === null || ev.y === null) continue;
    const cx = g.sx(ev.x) + offsets[idx].dx;
    const cy = g.sy(ev.y) + offsets[idx].dy;
    const isFuture = idx > activeIdx;
    const isActive = idx === activeIdx;
    const isShot = ev.event_type === "Shot";
    const color = getEventColor(ev);
    const r = isShot || isActive ? nodeR + 1.2 : nodeR;

    // Optional descriptive attention ring
    if (showAttention) {
      const weight = attnMap.get(ev.event_index);
      if (weight !== undefined && weight > 0.01) {
        ctx.save();
        ctx.beginPath();
        ctx.arc(cx, cy, r + 4 + weight * 14, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(37, 99, 235, ${(0.08 + weight * 0.2).toFixed(3)})`;
        ctx.fill();
        ctx.strokeStyle = PALETTE.cobalt;
        ctx.lineWidth = 1.25;
        ctx.stroke();
        ctx.restore();
      }
    }

    ctx.globalAlpha = isFuture ? 0.2 : isActive ? 1 : 0.78;

    if (isActive) {
      ctx.beginPath();
      ctx.arc(cx, cy, r + 3.5, 0, Math.PI * 2);
      ctx.strokeStyle = PALETTE.ink;
      ctx.lineWidth = 1.3;
      ctx.setLineDash([2.5, 2]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = isShot ? PALETTE.red : isActive ? PALETTE.ink : PALETTE.pitch;
    ctx.fill();
    ctx.strokeStyle = color;
    ctx.lineWidth = isActive ? 1.8 : 1.35;
    ctx.stroke();

    ctx.fillStyle = isShot || isActive ? PALETTE.pitch : PALETTE.ink;
    ctx.fillText(String(idx + 1), cx, cy + 0.4);
  }

  ctx.restore();
}

function drawContactRing(
  ctx: CanvasRenderingContext2D,
  g: PitchGeometry,
  state: EvaluatedPlaybackState,
) {
  if (state.contactRingProgress === null) return;
  const u = state.contactRingProgress;
  if (u <= 0.01 || u >= 0.99) return;

  const cx = g.sx(state.contactX);
  const cy = g.sy(state.contactY);
  const radius = 8 + u * 24;
  const alpha = Math.max(0, 1 - u);

  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, Math.PI * 2);
  ctx.strokeStyle = `rgba(217, 119, 6, ${(0.85 * alpha).toFixed(3)})`;
  ctx.lineWidth = 1.8;
  ctx.setLineDash([]);
  ctx.stroke();

  if (u < 0.75) {
    const innerR = 5 + (u / 0.75) * 14;
    ctx.beginPath();
    ctx.arc(cx, cy, innerR, 0, Math.PI * 2);
    ctx.strokeStyle = `rgba(15, 23, 42, ${(0.45 * (1 - u / 0.75)).toFixed(3)})`;
    ctx.lineWidth = 1;
    ctx.stroke();
  }
  ctx.restore();
}

function drawPeakOcclusionHighlight(
  ctx: CanvasRenderingContext2D,
  g: PitchGeometry,
  timeline: ReplayTimeline,
  state: EvaluatedPlaybackState,
  compact: boolean,
) {
  const peak = timeline.peakOcclusion;
  const elapsed = state.peakOcclusionElapsedSec;
  if (!peak || elapsed === null) return;

  const cx = g.sx(peak.x);
  const cy = g.sy(peak.y);

  ctx.save();
  // Crisp expanding pulse ring during the first 1.1s after playback crosses peak occlusion
  if (elapsed < 1.1) {
    const t = elapsed / 1.1;
    const pulseR = 11 + t * 24;
    ctx.beginPath();
    ctx.arc(cx, cy, pulseR, 0, Math.PI * 2);
    ctx.strokeStyle = `rgba(220, 38, 38, ${(0.9 * (1 - t)).toFixed(3)})`;
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // Persistent crisp tactical anchor ring
  ctx.beginPath();
  ctx.arc(cx, cy, compact ? 12 : 13.5, 0, Math.PI * 2);
  ctx.strokeStyle = PALETTE.red;
  ctx.lineWidth = 1.6;
  ctx.stroke();

  // Crisp Swiss callout pill ("Peak Δp")
  const sign = peak.deltaP >= 0 ? "+" : "";
  const label = compact
    ? `Peak Δp ${sign}${peak.deltaP.toFixed(2)}`
    : `Peak Δp ${sign}${peak.deltaP.toFixed(3)}`;
  ctx.font = '600 9px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
  const textW = ctx.measureText(label).width;
  const pillW = textW + 10;
  const pillH = 16;

  // Place cleanly above node, flipping below if near top touchline and clamping horizontally
  let px = cx - pillW / 2;
  px = Math.max(g.pitchX + 4, Math.min(g.pitchX + g.pitchW - pillW - 4, px));
  let py = cy - 29;
  if (py < g.pitchY + 4) {
    py = cy + 16;
  }

  ctx.fillStyle = PALETTE.pitch;
  ctx.fillRect(px, py, pillW, pillH);
  ctx.strokeStyle = PALETTE.red;
  ctx.lineWidth = 1.25;
  ctx.strokeRect(px, py, pillW, pillH);

  ctx.fillStyle = PALETTE.red;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(label, px + pillW / 2, py + pillH / 2 + 0.4);
  ctx.restore();
}

function drawDangerHaloAndBall(
  ctx: CanvasRenderingContext2D,
  g: PitchGeometry,
  state: EvaluatedPlaybackState,
  compact: boolean,
) {
  const bx = g.sx(state.ballX);
  const by = g.sy(state.ballY);
  const prob = Math.min(1, Math.max(0, state.dangerProb));

  ctx.save();
  // 1. Live Danger-10s radial halo around moving ball (scales & color-shifts smoothly)
  const haloR = (compact ? 14 : 18) + prob * (compact ? 24 : 32);
  const grad = ctx.createRadialGradient(bx, by, 2, bx, by, haloR);
  grad.addColorStop(0, dangerProbabilityCss(prob, 0.36 + prob * 0.18));
  grad.addColorStop(0.55, dangerProbabilityCss(prob, 0.14 + prob * 0.1));
  grad.addColorStop(1, dangerProbabilityCss(prob, 0));

  ctx.fillStyle = grad;
  ctx.beginPath();
  ctx.arc(bx, by, haloR, 0, Math.PI * 2);
  ctx.fill();

  // Crisp outer perimeter hairline scaled with Danger-10s probability
  ctx.beginPath();
  ctx.arc(bx, by, haloR * 0.62, 0, Math.PI * 2);
  ctx.strokeStyle = dangerProbabilityCss(prob, 0.45 + prob * 0.3);
  ctx.lineWidth = 1.1;
  ctx.stroke();

  // 2. Motion trail (fading straight line for Pass/Shot, curved touch dots for Carry/Dribble)
  if (state.ballTrail.length > 0) {
    const trailColor =
      state.motionKind === "shot"
        ? PALETTE.red
        : state.motionKind === "carry"
          ? PALETTE.cobalt
          : PALETTE.emerald;

    if (state.motionKind === "carry") {
      for (const pt of state.ballTrail) {
        ctx.beginPath();
        ctx.arc(g.sx(pt.x), g.sy(pt.y), 2.1, 0, Math.PI * 2);
        ctx.fillStyle = trailColor;
        ctx.globalAlpha = pt.alpha * 0.72;
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    } else {
      for (let i = 0; i < state.ballTrail.length; i += 1) {
        const pt = state.ballTrail[i];
        const nextPt =
          i + 1 < state.ballTrail.length
            ? state.ballTrail[i + 1]
            : { x: state.ballX, y: state.ballY, alpha: 1 };
        ctx.beginPath();
        ctx.moveTo(g.sx(pt.x), g.sy(pt.y));
        ctx.lineTo(g.sx(nextPt.x), g.sy(nextPt.y));
        ctx.strokeStyle = trailColor;
        ctx.globalAlpha = pt.alpha * 0.85;
        ctx.lineWidth = state.motionKind === "shot" ? 3.2 * pt.alpha + 1 : 2.4 * pt.alpha + 0.8;
        ctx.lineCap = "round";
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }
  }

  // 3. Crisp tactical ball marker (zero drop shadow)
  const ballR = compact ? 4.8 : 5.4;
  ctx.beginPath();
  ctx.arc(bx, by, ballR, 0, Math.PI * 2);
  ctx.fillStyle = PALETTE.pitch;
  ctx.fill();
  ctx.strokeStyle = PALETTE.ink;
  ctx.lineWidth = 2;
  ctx.stroke();

  // Geometric center pip
  ctx.beginPath();
  ctx.arc(bx, by, 1.7, 0, Math.PI * 2);
  ctx.fillStyle = state.isShotFlight ? PALETTE.red : PALETTE.ink;
  ctx.fill();

  ctx.restore();
}

function drawMissing360Badge(ctx: CanvasRenderingContext2D, g: PitchGeometry) {
  const text = "No 360 frame for this event";
  ctx.save();
  ctx.font = '500 9.5px "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, monospace';
  const tw = ctx.measureText(text).width;
  const w = tw + 14;
  const h = 20;
  const x = g.pitchX + g.pitchW - w - 8;
  const y = g.pitchY + 8;

  ctx.fillStyle = PALETTE.surface;
  ctx.fillRect(x, y, w, h);
  ctx.strokeStyle = PALETTE.line;
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y, w, h);

  ctx.fillStyle = PALETTE.mutedInk;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, x + w / 2, y + h / 2 + 0.4);
  ctx.restore();
}

/**
 * Renders one complete frame of the tactical 2D pitch onto a Canvas 2D context.
 * Pure, deterministic, zero drop shadows, Swiss Technical Monograph styling.
 */
export function drawTacticalPitch(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  replay: CuratedReplay,
  timeline: ReplayTimeline,
  state: EvaluatedPlaybackState,
  data360: Replay360Data | null | undefined,
  options: PitchRenderOptions,
): PitchGeometry {
  const compact = Boolean(options.compact);
  const g = computePitchGeometry(width, height, options.mode, compact);

  // Ensure zero drop shadow state
  ctx.shadowBlur = 0;
  ctx.shadowColor = "transparent";
  ctx.shadowOffsetX = 0;
  ctx.shadowOffsetY = 0;

  // Outer canvas background (#FFFFFF pitch surface card)
  ctx.fillStyle = PALETTE.pitch;
  ctx.fillRect(0, 0, width, height);

  // 1. Pitch lines
  drawPitchMarkings(ctx, g, options.mode);

  // 2. StatsBomb 360 lookup (strictly real discrete frames — no fabricated paths)
  const activeEv = replay.events[state.stepIdx];
  const currFrame = activeEv
    ? lookup360Frame(data360, replay.match.match_id, activeEv.event_index)
    : null;
  const prevEv = state.prevStepIdx !== null ? replay.events[state.prevStepIdx] : null;
  const prevFrame = prevEv
    ? lookup360Frame(data360, replay.match.match_id, prevEv.event_index)
    : null;

  const alphaIn = state.crossfadeAlpha;
  const alphaOut = 1 - alphaIn;

  // 3. Camera cone (visible_area polygon)
  if (options.show360Players && options.showCameraCone) {
    if (prevFrame && currFrame && alphaOut > 0.02) {
      drawVisibleAreaPolygon(ctx, g, prevFrame, alphaOut);
      drawVisibleAreaPolygon(ctx, g, currFrame, alphaIn);
    } else if (currFrame) {
      drawVisibleAreaPolygon(ctx, g, currFrame, 1);
    }
  }

  // 4. Historical/upcoming vectors & numbered event nodes
  drawActionVectorsAndNodes(ctx, g, replay, state, options.showAttention, compact);

  // 5. StatsBomb 360 players (cross-fade discretely only when both frames exist)
  if (options.show360Players) {
    if (prevFrame && currFrame && alphaOut > 0.02) {
      draw360PlayersLayer(ctx, g, prevFrame, alphaOut, compact);
      draw360PlayersLayer(ctx, g, currFrame, alphaIn, compact);
    } else if (currFrame) {
      draw360PlayersLayer(ctx, g, currFrame, 1, compact);
    }
  }

  // 6. Contact tactical ring (Recovery / Duel / Interception / Tackle / Pressure)
  drawContactRing(ctx, g, state);

  // 7. Peak Occlusion highlight ("Peak Δp")
  drawPeakOcclusionHighlight(ctx, g, timeline, state, compact);

  // 8. Live Danger-10s halo + animated ball trail + ball marker
  drawDangerHaloAndBall(ctx, g, state, compact);

  // 9. Honest muted badge when 360 is enabled but current event lacks a 360 frame
  if (
    options.show360Players &&
    (options.showMissing360Badge ?? true) &&
    currFrame === null
  ) {
    drawMissing360Badge(ctx, g);
  }

  return g;
}

/**
 * Hit-tests a CSS pixel click (x, y) against numbered event nodes on the pitch.
 * Returns the closest step index within hitRadiusPx, or null.
 */
export function hitTestPitchStep(
  clickX: number,
  clickY: number,
  width: number,
  height: number,
  mode: PitchMode,
  events: ReplayEvent[],
  compact = false,
  hitRadiusPx = 15,
): number | null {
  const g = computePitchGeometry(width, height, mode, compact);
  const offsets = getNodeOffsets(events);

  let bestIdx: number | null = null;
  let bestDist = hitRadiusPx;
  for (let i = 0; i < events.length; i += 1) {
    const ev = events[i];
    if (ev.x === null || ev.y === null) continue;
    const cx = g.sx(ev.x) + offsets[i].dx;
    const cy = g.sy(ev.y) + offsets[i].dy;
    const d = Math.hypot(clickX - cx, clickY - cy);
    if (d <= bestDist) {
      bestDist = d;
      bestIdx = i;
    }
  }
  return bestIdx;
}
