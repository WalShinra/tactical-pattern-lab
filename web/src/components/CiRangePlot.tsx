import { clamp, formatFixed } from "@/lib/format";

interface CiRangePlotProps {
  point: number;
  low: number;
  high: number;
  domainMin: number;
  domainMax: number;
  color: string;
  highlighted?: boolean;
  label: string;
}

export function CiRangePlot({
  point,
  low,
  high,
  domainMin,
  domainMax,
  color,
  highlighted = false,
  label,
}: CiRangePlotProps) {
  const padLeft = 10;
  const padRight = 170;
  const span = domainMax - domainMin || 1;
  const toX = (val: number) =>
    padLeft + clamp((val - domainMin) / span, 0, 1) * (padRight - padLeft);

  const xLow = toX(low);
  const xHigh = toX(high);
  const xPoint = toX(point);

  return (
    <svg
      viewBox="0 0 180 20"
      className="w-44 h-5 block"
      role="img"
      aria-label={`${label}: ${formatFixed(point, 4)} range ${formatFixed(low, 3)} to ${formatFixed(high, 3)}`}
    >
      <line
        x1={padLeft}
        y1={10}
        x2={padRight}
        y2={10}
        stroke={highlighted ? "#CBD5E1" : "#E2E8F0"}
        strokeWidth={1}
      />
      <line
        x1={xLow}
        y1={10}
        x2={xHigh}
        y2={10}
        stroke={color}
        strokeWidth={highlighted ? 2 : 1.5}
      />
      <line
        x1={xLow}
        y1={highlighted ? 5 : 6}
        x2={xLow}
        y2={highlighted ? 15 : 14}
        stroke={color}
        strokeWidth={highlighted ? 1.5 : 1.25}
      />
      <line
        x1={xHigh}
        y1={highlighted ? 5 : 6}
        x2={xHigh}
        y2={highlighted ? 15 : 14}
        stroke={color}
        strokeWidth={highlighted ? 1.5 : 1.25}
      />
      <circle cx={xPoint} cy={10} r={highlighted ? 4 : 3.5} fill={color} />
    </svg>
  );
}
