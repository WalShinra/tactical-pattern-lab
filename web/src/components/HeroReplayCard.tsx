import Link from "next/link";
import { PitchDiagram } from "@/components/PitchDiagram";
import { formatFixed, formatSigned } from "@/lib/format";
import type { CuratedReplay } from "@/lib/types";

interface HeroReplayCardProps {
  replay: CuratedReplay;
  lag0ToLag1Ratio: number;
}

export function HeroReplayCard({ replay, lag0ToLag1Ratio }: HeroReplayCardProps) {
  const eligible = replay.events
    .map((ev, stepIdx) => ({ ev, stepNum: stepIdx + 1 }))
    .filter(({ ev }) => ev.is_eligible_danger_event && ev.calibrated_danger_prob !== null);

  const firstProb = eligible[0]?.ev.calibrated_danger_prob ?? 0;
  const peakProb = replay.peak_danger_prob;
  const shotStep = replay.events.findIndex((e) => e.event_type === "Shot") + 1;

  // Compute polyline coordinates for Danger-10s probability strip
  const curveLeft = 22;
  const curveRight = 258;
  const curveTop = 16;
  const curveBottom = 58;
  const maxP = Math.max(0.5, ...eligible.map((x) => x.ev.calibrated_danger_prob ?? 0));
  const curvePoints = eligible.map((item, idx) => {
    const t = eligible.length > 1 ? idx / (eligible.length - 1) : 0.5;
    const x = curveLeft + t * (curveRight - curveLeft);
    const p = item.ev.calibrated_danger_prob ?? 0;
    const y = curveBottom - (p / maxP) * (curveBottom - curveTop);
    return { x, y, p, stepNum: item.stepNum, isPeak: p >= peakProb - 1e-6 };
  });

  // Extract faithful Transformer event occlusion attributions from the final eligible event
  const lastEligible = eligible[eligible.length - 1];
  const eventIndexToStep = new Map(replay.events.map((e, i) => [e.event_index, i + 1]));
  const occlusions = [...(lastEligible?.ev.occlusion_attributions ?? [])]
    .sort((a, b) => Math.abs(b.delta_p) - Math.abs(a.delta_p))
    .slice(0, 4);
  const maxAbsOcc = Math.max(0.01, ...occlusions.map((o) => Math.abs(o.delta_p)));

  return (
    <div className="w-full bg-surface-plot border border-rule-structural flex flex-col">
      {/* Diagram Header Bar */}
      <div className="px-4 py-2.5 border-b border-rule-hairline flex flex-wrap items-center justify-between gap-3 bg-surface">
        <div className="flex flex-wrap items-center gap-3">
          <span className="mono-xs uppercase text-on-surface tabular-nums">
            QATAR 2022 · {replay.match.home_team.toUpperCase()} VS{" "}
            {replay.match.away_team.toUpperCase()} · POSS #{replay.possession} (
            {replay.possession_team_name.toUpperCase()})
          </span>
          <span className="mono-xs text-muted-ink tabular-nums">
            PEAK P̂: <strong className="text-danger-red">{formatFixed(peakProb, 2)}</strong>
          </span>
        </div>
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1 mono-xs text-pitch-emerald">
            <svg className="w-4 h-2" viewBox="0 0 16 8" aria-hidden="true">
              <line x1="0" y1="4" x2="12" y2="4" stroke="#047857" strokeWidth="1.5" />
              <polygon points="12,1.5 16,4 12,6.5" fill="#047857" />
            </svg>
            Pass
          </span>
          <span className="inline-flex items-center gap-1 mono-xs text-sequence-cobalt">
            <svg className="w-4 h-2" viewBox="0 0 16 8" aria-hidden="true">
              <line
                x1="0"
                y1="4"
                x2="12"
                y2="4"
                stroke="#2563EB"
                strokeWidth="1.5"
                strokeDasharray="2.5 2"
              />
              <polygon points="12,1.5 16,4 12,6.5" fill="#2563EB" />
            </svg>
            Carry
          </span>
          {shotStep > 0 && (
            <span className="inline-flex items-center gap-1 mono-xs text-danger-red">
              <svg className="w-2.5 h-2.5" viewBox="0 0 10 10" aria-hidden="true">
                <circle cx="5" cy="5" r="3.5" fill="#DC2626" />
              </svg>
              Shot (#{shotStep})
            </span>
          )}
        </div>
      </div>

      {/* 2D Half-Pitch SVG Diagram (100% real StatsBomb coordinates) */}
      <div className="p-4 bg-surface-plot">
        <PitchDiagram
          events={replay.events}
          mode="half"
          ariaLabel={`2D half-pitch diagram showing Qatar 2022 ${replay.match.home_team} vs ${replay.match.away_team} possession ${replay.possession} (${replay.total_events} events)`}
        />
      </div>

      {/* Twin-Strip Tufte Readout Directly Integrated Below Pitch */}
      <div className="grid grid-cols-12 border-t border-rule-hairline bg-surface-plot">
        {/* (A) Step-by-step Danger-10s probability curve */}
        <div className="col-span-12 sm:col-span-6 p-4 border-b sm:border-b-0 sm:border-r border-rule-hairline flex flex-col gap-2">
          <div className="flex items-center justify-between gap-2">
            <span className="mono-xs uppercase text-muted-ink whitespace-nowrap">
              (A) DANGER-10S P̂
            </span>
            <span className="mono-xs text-on-surface tabular-nums whitespace-nowrap">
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
                  r={pt.isPeak ? 3.5 : 2.5}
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
            {curvePoints.length > 0 && (
              <>
                <text
                  x={curvePoints[0].x}
                  y={curvePoints[0].y - 6}
                  fill="#475569"
                  fontFamily="var(--font-jetbrains-mono), monospace"
                  fontSize="8"
                  textAnchor="start"
                >
                  {formatFixed(firstProb, 2)}
                </text>
                {(() => {
                  const peakPt = curvePoints.find((pt) => pt.isPeak) ?? curvePoints[curvePoints.length - 1];
                  return (
                    <text
                      x={Math.min(264, peakPt.x + 6)}
                      y={Math.max(10, peakPt.y - 5)}
                      fill="#DC2626"
                      fontFamily="var(--font-jetbrains-mono), monospace"
                      fontSize="8"
                      fontWeight="600"
                      textAnchor="middle"
                    >
                      {formatFixed(peakPt.p, 2)}
                    </text>
                  );
                })()}
              </>
            )}
          </svg>
        </div>

        {/* (B) Transformer Event Occlusion attribution bars */}
        <div className="col-span-12 sm:col-span-6 p-4 flex flex-col gap-2">
          <div className="flex items-center justify-between gap-2">
            <span className="mono-xs uppercase text-muted-ink whitespace-nowrap">
              (B) OCCLUSION ΔP (#{lastEligible?.stepNum ?? 0})
            </span>
            <Link
              href="/replays/"
              className="mono-xs text-sequence-cobalt hover:underline tabular-nums whitespace-nowrap"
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
                const barColor =
                  isTop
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
