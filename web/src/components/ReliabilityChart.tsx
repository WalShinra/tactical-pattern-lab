import { formatFixed } from "@/lib/format";
import type { ReliabilityBin } from "@/lib/types";

export interface ReliabilitySeries {
  id: string;
  label: string;
  color: string;
  dashed?: boolean;
  bins: ReliabilityBin[];
}

interface ReliabilityChartProps {
  series: ReliabilitySeries[];
  ariaLabel: string;
  maxAxis?: number;
}

export function ReliabilityChart({
  series,
  ariaLabel,
  maxAxis = 0.85,
}: ReliabilityChartProps) {
  const width = 520;
  const height = 270;
  const padL = 48;
  const padR = 20;
  const padT = 18;
  const padB = 40;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxObserved = Math.max(
    maxAxis,
    ...series.flatMap((s) =>
      s.bins
        .filter((b) => b.count > 0)
        .flatMap((b) => [b.mean_predicted_prob, b.empirical_positive_rate]),
    ),
  );
  const axisCap = Math.min(1, Math.ceil(maxObserved * 10) / 10);

  const sx = (v: number) => padL + (v / axisCap) * plotW;
  const sy = (v: number) => padT + plotH - (v / axisCap) * plotH;

  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0].filter((t) => t <= axisCap + 0.001);

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-auto block" role="img" aria-label={ariaLabel}>
      {/* Gridlines */}
      {ticks.map((t) => (
        <g key={`tick-${t}`}>
          <line
            x1={padL}
            y1={sy(t)}
            x2={padL + plotW}
            y2={sy(t)}
            stroke={t === 0 ? "#CBD5E1" : "#E2E8F0"}
            strokeWidth={1}
            strokeDasharray={t === 0 ? undefined : "2 2"}
          />
          <line
            x1={sx(t)}
            y1={padT}
            x2={sx(t)}
            y2={padT + plotH}
            stroke={t === 0 ? "#CBD5E1" : "#E2E8F0"}
            strokeWidth={1}
            strokeDasharray={t === 0 ? undefined : "2 2"}
          />
          <text
            x={padL - 8}
            y={sy(t) + 3}
            textAnchor="end"
            fontFamily="var(--font-jetbrains-mono), monospace"
            fontSize="9.5"
            fill="#475569"
          >
            {formatFixed(t, 1)}
          </text>
          <text
            x={sx(t)}
            y={padT + plotH + 15}
            textAnchor="middle"
            fontFamily="var(--font-jetbrains-mono), monospace"
            fontSize="9.5"
            fill="#475569"
          >
            {formatFixed(t, 1)}
          </text>
        </g>
      ))}

      {/* Perfect calibration reference diagonal */}
      <line
        x1={sx(0)}
        y1={sy(0)}
        x2={sx(axisCap)}
        y2={sy(axisCap)}
        stroke="#94A3B8"
        strokeWidth="1.25"
        strokeDasharray="4 3"
      />
      <text
        x={sx(axisCap * 0.42)}
        y={sy(axisCap * 0.56)}
        textAnchor="end"
        fontFamily="var(--font-jetbrains-mono), monospace"
        fontSize="9"
        fill="#64748B"
      >
        y = x (ideal)
      </text>

      {/* Series polylines and points */}
      {series.map((s) => {
        const validBins = s.bins.filter((b) => b.count >= 5);
        const pts = validBins
          .map((b) => `${sx(b.mean_predicted_prob)},${sy(b.empirical_positive_rate)}`)
          .join(" ");
        return (
          <g key={s.id}>
            <polyline
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              strokeDasharray={s.dashed ? "5 3" : undefined}
              points={pts}
            />
            {validBins.map((b) => (
              <circle
                key={`${s.id}-${b.bin_index}`}
                cx={sx(b.mean_predicted_prob)}
                cy={sy(b.empirical_positive_rate)}
                r={3.25}
                fill={s.color}
              >
                <title>{`${s.label} bin [${formatFixed(b.bin_lower, 1)}, ${formatFixed(b.bin_upper, 1)}]: pred=${formatFixed(b.mean_predicted_prob, 4)}, obs=${formatFixed(b.empirical_positive_rate, 4)}, n=${b.count}`}</title>
              </circle>
            ))}
          </g>
        );
      })}

      {/* Axis labels */}
      <text
        x={padL + plotW / 2}
        y={height - 6}
        textAnchor="middle"
        fontFamily="var(--font-jetbrains-mono), monospace"
        fontSize="10"
        fill="#475569"
      >
        Mean Predicted Danger-10s Probability
      </text>
      <text
        x={14}
        y={padT + plotH / 2}
        textAnchor="middle"
        fontFamily="var(--font-jetbrains-mono), monospace"
        fontSize="10"
        fill="#475569"
        transform={`rotate(-90 14 ${padT + plotH / 2})`}
      >
        Empirical Positive Rate
      </text>
    </svg>
  );
}
