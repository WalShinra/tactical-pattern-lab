import type { ReplayEvent } from "@/lib/types";

interface PitchDiagramProps {
  events: ReplayEvent[];
  mode: "half" | "full";
  activeStepIndex?: number;
  onSelectStep?: (stepIndex: number) => void;
  ariaLabel: string;
}

function getActionStyle(ev: ReplayEvent) {
  if (ev.event_type === "Shot") {
    return {
      stroke: "#DC2626",
      fill: "#DC2626",
      textFill: "#FFFFFF",
      dash: undefined,
      marker: "url(#pitch-arrow-shot)",
      width: 2.25,
    };
  }
  if (!ev.is_possession_team) {
    return {
      stroke: "#D97706",
      fill: "#FFFFFF",
      textFill: "#0F172A",
      dash: "2 2",
      marker: undefined,
      width: 1.4,
    };
  }
  if (ev.event_type === "Carry" || ev.event_type === "Dribble") {
    return {
      stroke: "#2563EB",
      fill: "#FFFFFF",
      textFill: "#0F172A",
      dash: "5 3",
      marker: "url(#pitch-arrow-carry)",
      width: 1.75,
    };
  }
  return {
    stroke: "#047857",
    fill: "#FFFFFF",
    textFill: "#0F172A",
    dash: undefined,
    marker: "url(#pitch-arrow-pass)",
    width: 1.75,
  };
}

export function PitchDiagram({
  events,
  mode,
  activeStepIndex,
  onSelectStep,
  ariaLabel,
}: PitchDiagramProps) {
  const isHalf = mode === "half";
  const viewW = isHalf ? 680 : 760;
  const viewH = isHalf ? 340 : 480;
  const padX = 24;
  const padY = 18;
  const pitchW = viewW - padX * 2 - 12;
  const pitchH = viewH - padY * 2;

  const minX = isHalf ? 60 : 0;
  const maxX = 120;
  const minY = 0;
  const maxY = 80;

  const sx = (x: number) => padX + ((x - minX) / (maxX - minX)) * pitchW;
  const sy = (y: number) => padY + ((y - minY) / (maxY - minY)) * pitchH;

  // Compute StatsBomb pitch geometry in SVG coordinates
  const penBoxLeft = sx(102);
  const penBoxTop = sy(18);
  const penBoxBottom = sy(62);
  const sixBoxLeft = sx(114);
  const sixBoxTop = sy(30);
  const sixBoxBottom = sy(50);
  const goalTop = sy(36);
  const goalBottom = sy(44);
  const penSpotX = sx(108);
  const centerY = sy(40);
  const halfX = sx(60);
  const centerRadiusY = (10 / 80) * pitchH;

  // Left-side boxes for full pitch
  const ownPenBoxRight = sx(18);
  const ownSixBoxRight = sx(6);
  const ownPenSpotX = sx(12);

  // Build vectors for events with coordinates
  const indexedEvents = events
    .map((ev, idx) => ({ ev, idx }))
    .filter(({ ev }) => ev.x !== null && ev.y !== null);

  return (
    <svg
      viewBox={`0 0 ${viewW} ${viewH}`}
      className="w-full h-auto block select-none"
      role="img"
      aria-label={ariaLabel}
    >
      <defs>
        <marker
          id="pitch-arrow-pass"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#047857" />
        </marker>
        <marker
          id="pitch-arrow-carry"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#2563EB" />
        </marker>
        <marker
          id="pitch-arrow-shot"
          viewBox="0 0 10 10"
          refX="8"
          refY="5"
          markerWidth="6"
          markerHeight="6"
          orient="auto-start-reverse"
        >
          <path d="M 0 1.5 L 8 5 L 0 8.5 z" fill="#DC2626" />
        </marker>
      </defs>

      {/* Outer pitch surface */}
      <rect
        x={padX}
        y={padY}
        width={pitchW}
        height={pitchH}
        fill="#FFFFFF"
        stroke="#CBD5E1"
        strokeWidth="1.25"
      />

      {/* Full pitch left-half markings */}
      {!isHalf && (
        <>
          <line
            x1={halfX}
            y1={padY}
            x2={halfX}
            y2={padY + pitchH}
            stroke="#CBD5E1"
            strokeWidth="1.25"
          />
          <circle
            cx={halfX}
            cy={centerY}
            r={centerRadiusY}
            fill="none"
            stroke="#CBD5E1"
            strokeWidth="1.25"
          />
          <circle cx={halfX} cy={centerY} r="2.5" fill="#CBD5E1" />
          <rect
            x={padX}
            y={penBoxTop}
            width={ownPenBoxRight - padX}
            height={penBoxBottom - penBoxTop}
            fill="none"
            stroke="#CBD5E1"
            strokeWidth="1.25"
          />
          <rect
            x={padX}
            y={sixBoxTop}
            width={ownSixBoxRight - padX}
            height={sixBoxBottom - sixBoxTop}
            fill="none"
            stroke="#CBD5E1"
            strokeWidth="1.25"
          />
          <circle cx={ownPenSpotX} cy={centerY} r="2.5" fill="#CBD5E1" />
          <rect
            x={padX - 8}
            y={goalTop}
            width={8}
            height={goalBottom - goalTop}
            fill="none"
            stroke="#94A3B8"
            strokeWidth="1.25"
          />
        </>
      )}

      {/* Half-pitch halfway arc */}
      {isHalf && (
        <>
          <path
            d={`M ${padX} ${centerY - centerRadiusY} A ${centerRadiusY} ${centerRadiusY} 0 0 1 ${padX} ${centerY + centerRadiusY}`}
            fill="none"
            stroke="#CBD5E1"
            strokeWidth="1.25"
          />
          <circle cx={padX} cy={centerY} r="2.5" fill="#CBD5E1" />
        </>
      )}

      {/* Attacking Penalty Box (x >= 102, 18 <= y <= 62) */}
      <rect
        x={penBoxLeft}
        y={penBoxTop}
        width={sx(120) - penBoxLeft}
        height={penBoxBottom - penBoxTop}
        fill="none"
        stroke="#CBD5E1"
        strokeWidth="1.25"
      />
      {/* 6-yard Box */}
      <rect
        x={sixBoxLeft}
        y={sixBoxTop}
        width={sx(120) - sixBoxLeft}
        height={sixBoxBottom - sixBoxTop}
        fill="none"
        stroke="#CBD5E1"
        strokeWidth="1.25"
      />
      {/* Penalty Spot */}
      <circle cx={penSpotX} cy={centerY} r="2.5" fill="#CBD5E1" />
      {/* Attacking Goal Mouth */}
      <rect
        x={sx(120)}
        y={goalTop}
        width={10}
        height={goalBottom - goalTop}
        fill="none"
        stroke="#0F172A"
        strokeWidth="1.5"
      />

      {/* Coordinate Axis Ticks */}
      <g fontFamily="var(--font-jetbrains-mono), monospace" fontSize="9" fill="#475569">
        <text x={padX + 4} y={padY + pitchH - 5}>
          {isHalf ? "x=60.0m" : "x=0.0m"}
        </text>
        {!isHalf && (
          <text x={halfX} y={padY + pitchH - 5} textAnchor="middle">
            60.0m
          </text>
        )}
        <text x={sx(120) - 4} y={padY + pitchH - 5} textAnchor="end">
          120.0m
        </text>
      </g>

      {/* Action Vectors */}
      {indexedEvents.map(({ ev, idx }) => {
        const isFuture = activeStepIndex !== undefined && idx > activeStepIndex;
        const style = getActionStyle(ev);
        if (ev.x === null || ev.y === null) return null;

        const targetX = ev.end_x;
        const targetY = ev.end_y;
        // If no explicit end coordinate and this is a possession event, do not fabricate a vector
        // except when end_x and end_y are genuinely present in StatsBomb event JSON.
        if (targetX === null || targetY === null) return null;
        if (Math.hypot(targetX - ev.x, targetY - ev.y) < 0.8) return null;

        const x1 = sx(ev.x);
        const y1 = sy(ev.y);
        const x2 = sx(targetX);
        const y2 = sy(targetY);

        // Shorten vector endpoint slightly so arrowhead sits cleanly outside destination circle
        const dx = x2 - x1;
        const dy = y2 - y1;
        const len = Math.hypot(dx, dy);
        const trim = ev.event_type === "Shot" ? 2 : 11;
        const ex = len > trim + 4 ? x2 - (dx / len) * trim : x2;
        const ey = len > trim + 4 ? y2 - (dy / len) * trim : y2;

        return (
          <line
            key={`vec-${ev.event_index}-${idx}`}
            x1={x1}
            y1={y1}
            x2={ex}
            y2={ey}
            stroke={style.stroke}
            strokeWidth={style.width}
            strokeDasharray={style.dash}
            markerEnd={style.marker}
            opacity={isFuture ? 0.16 : activeStepIndex === idx ? 1 : 0.88}
          />
        );
      })}

      {/* Numbered Event Nodes */}
      <g
        fontFamily="var(--font-jetbrains-mono), monospace"
        fontSize="9.5"
        fontWeight="600"
        textAnchor="middle"
        dominantBaseline="central"
      >
        {indexedEvents.map(({ ev, idx }) => {
          if (ev.x === null || ev.y === null) return null;
          const cx = sx(ev.x);
          const cy = sy(ev.y);
          const style = getActionStyle(ev);
          const isFuture = activeStepIndex !== undefined && idx > activeStepIndex;
          const isActive = activeStepIndex === idx;
          const isShot = ev.event_type === "Shot";
          const radius = isShot ? 11 : isActive ? 11 : 9.5;

          // Offset overlapping nodes slightly for readability only when multiple events share exact (x,y)
          let offsetX = 0;
          let offsetY = 0;
          for (let j = 0; j < idx; j += 1) {
            const prev = events[j];
            if (
              prev.x !== null &&
              prev.y !== null &&
              Math.abs(prev.x - ev.x) < 0.4 &&
              Math.abs(prev.y - ev.y) < 0.4
            ) {
              offsetX += 11;
              offsetY -= 11;
            }
          }

          return (
            <g
              key={`node-${ev.event_index}-${idx}`}
              transform={`translate(${cx + offsetX}, ${cy + offsetY})`}
              opacity={isFuture ? 0.22 : 1}
              className={onSelectStep ? "cursor-pointer" : undefined}
              onClick={onSelectStep ? () => onSelectStep(idx) : undefined}
            >
              {isActive && (
                <circle
                  cx={0}
                  cy={0}
                  r={radius + 4}
                  fill="none"
                  stroke="#0F172A"
                  strokeWidth="1.5"
                  strokeDasharray="2.5 2"
                />
              )}
              <circle
                cx={0}
                cy={0}
                r={radius}
                fill={isActive && !isShot ? "#0F172A" : style.fill}
                stroke={style.stroke}
                strokeWidth={isActive ? 2 : 1.5}
              />
              <text x={0} y={0} fill={isActive ? "#FFFFFF" : style.textFill}>
                {idx + 1}
              </text>
            </g>
          );
        })}
      </g>
    </svg>
  );
}
