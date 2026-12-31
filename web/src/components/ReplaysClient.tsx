"use client";

import { useEffect, useMemo, useState } from "react";
import { PitchDiagram } from "@/components/PitchDiagram";
import { formatFixed, formatInt, formatPercent, formatSigned } from "@/lib/format";
import type {
  CuratedReplay,
  ReplayIndexItem,
  StpTeamProfilesFile,
} from "@/lib/types";

interface ReplaysClientProps {
  initialReplay: CuratedReplay;
  replayIndex: ReplayIndexItem[];
  wc22Stp: StpTeamProfilesFile;
  euro24Stp: StpTeamProfilesFile;
}

type CompetitionFilter = "all" | "wc2022" | "euro2024";
type TeamSortKey = "mean_stp" | "sum_positive_stp" | "positive_stp_rate" | "mean_danger_prob";

export function ReplaysClient({
  initialReplay,
  replayIndex,
  wc22Stp,
  euro24Stp,
}: ReplaysClientProps) {
  const [compFilter, setCompFilter] = useState<CompetitionFilter>("all");
  const [selectedKey, setSelectedKey] = useState<string>(`wc2022:${initialReplay.replay_id}`);
  const [activeStepIdx, setActiveStepIdx] = useState<number>(() => {
    const lastEligible = initialReplay.events
      .map((e, i) => ({ e, i }))
      .filter(({ e }) => e.is_eligible_danger_event)
      .pop();
    return lastEligible ? lastEligible.i : initialReplay.events.length - 1;
  });
  const [showAttention, setShowAttention] = useState<boolean>(false);

  // Lazy-loaded full replay banks from static /data/ JSON files
  const [wc22Bank, setWc22Bank] = useState<CuratedReplay[]>([initialReplay]);
  const [euro24Bank, setEuro24Bank] = useState<CuratedReplay[]>([]);
  const [loadingBank, setLoadingBank] = useState<boolean>(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  // STP Team profiles controls
  const [stpComp, setStpComp] = useState<"wc2022" | "euro2024">("wc2022");
  const [teamSort, setTeamSort] = useState<TeamSortKey>("mean_stp");

  useEffect(() => {
    let cancelled = false;
    async function hydrateBanks() {
      setLoadingBank(true);
      try {
        const [wcRes, euroRes] = await Promise.all([
          fetch("/data/phase2/curated_replays.json"),
          fetch("/data/phase3/euro2024_curated_replays.json"),
        ]);
        if (!wcRes.ok || !euroRes.ok) {
          throw new Error("Could not load static replay JSON datasets.");
        }
        const [wcData, euroData] = (await Promise.all([wcRes.json(), euroRes.json()])) as [
          CuratedReplay[],
          CuratedReplay[],
        ];
        if (!cancelled) {
          setWc22Bank(wcData);
          setEuro24Bank(euroData);
          setLoadError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : "Failed to load replay JSON.");
        }
      } finally {
        if (!cancelled) setLoadingBank(false);
      }
    }
    hydrateBanks();
    return () => {
      cancelled = true;
    };
  }, []);

  const filteredIndex = useMemo(() => {
    if (compFilter === "all") return replayIndex;
    return replayIndex.filter((r) => r.competition === compFilter);
  }, [compFilter, replayIndex]);

  const currentReplay = useMemo(() => {
    const [comp, idStr] = selectedKey.split(":");
    const id = Number(idStr);
    const source = comp === "euro2024" ? euro24Bank : wc22Bank;
    return source.find((r) => r.replay_id === id) ?? initialReplay;
  }, [selectedKey, wc22Bank, euro24Bank, initialReplay]);

  const clampedStepIdx = Math.min(activeStepIdx, Math.max(0, currentReplay.events.length - 1));
  const activeEvent = currentReplay.events[clampedStepIdx];

  function selectReplay(item: ReplayIndexItem) {
    const key = `${item.competition}:${item.replay_id}`;
    setSelectedKey(key);
    const source = item.competition === "euro2024" ? euro24Bank : wc22Bank;
    const found = source.find((r) => r.replay_id === item.replay_id);
    if (found) {
      const lastElig = found.events
        .map((e, i) => ({ e, i }))
        .filter(({ e }) => e.is_eligible_danger_event)
        .pop();
      setActiveStepIdx(lastElig ? lastElig.i : found.events.length - 1);
    } else {
      setActiveStepIdx(0);
    }
  }

  // Timeline series across the active replay
  const timelineEvents = useMemo(
    () =>
      currentReplay.events.map((ev, idx) => ({
        idx,
        stepNum: idx + 1,
        prob: ev.calibrated_danger_prob,
        stp: ev.stp_delta,
        type: ev.event_type,
        eligible: ev.is_eligible_danger_event,
      })),
    [currentReplay],
  );

  // Active event occlusion & descriptive attention
  const eventIndexToStep = useMemo(
    () => new Map(currentReplay.events.map((e, i) => [e.event_index, i + 1])),
    [currentReplay],
  );

  // If active event is ineligible (e.g. Shot or opponent Pressure), find the most recent eligible event for attribution display
  const attributionSourceEvent = useMemo(() => {
    if (activeEvent?.occlusion_attributions && activeEvent.occlusion_attributions.length > 0) {
      return { event: activeEvent, stepNum: clampedStepIdx + 1, inherited: false };
    }
    for (let i = clampedStepIdx - 1; i >= 0; i -= 1) {
      const candidate = currentReplay.events[i];
      if (candidate.occlusion_attributions && candidate.occlusion_attributions.length > 0) {
        return { event: candidate, stepNum: i + 1, inherited: true };
      }
    }
    return null;
  }, [activeEvent, clampedStepIdx, currentReplay.events]);

  const occlusionItems = attributionSourceEvent?.event.occlusion_attributions ?? [];
  const attentionItems = attributionSourceEvent?.event.descriptive_attention_weights?.values ?? [];
  const attentionByEventIdx = new Map(attentionItems.map((a) => [a.event_index, a.weight]));
  const maxAbsDeltaP = Math.max(0.01, ...occlusionItems.map((o) => Math.abs(o.delta_p)));
  const maxAttnWeight = Math.max(0.05, ...attentionItems.map((a) => a.weight));

  // STP Team profiles sorting
  const activeStpData = stpComp === "wc2022" ? wc22Stp : euro24Stp;
  const sortedTeams = useMemo(() => {
    return [...activeStpData.team_profiles].sort((a, b) => b[teamSort] - a[teamSort]);
  }, [activeStpData, teamSort]);
  const maxTeamMetric = Math.max(0.0001, ...sortedTeams.map((t) => Math.abs(t[teamSort])));

  return (
    <div className="flex flex-col">
      {/* Page Header */}
      <section className="p-6 lg:p-10 xl:p-12 border-b border-rule-structural bg-surface flex flex-col gap-3">
        <span className="mono-xs uppercase tracking-widest text-pitch-emerald">
          03 · PITCH REPLAY 2D · CURATED REAL POSSESSION SEQUENCES
        </span>
        <h1 className="display-xl text-on-surface">
          Interactive 2D Tactical Pitch &amp; Attribution Explorer
        </h1>
        <p className="text-base leading-6 text-muted-ink max-w-3xl">
          Inspect all <span className="mono-md text-on-surface tabular-nums">{replayIndex.length}</span>{" "}
          pre-computed curated possessions (20 out-of-fold FIFA World Cup 2022 sequences and 10
          zero-tuning UEFA Euro 2024 sequences). Scrub step by step across canonical StatsBomb 120×80
          coordinates with Platt-calibrated Danger-10s probabilities, same-possession STP deltas,
          and faithful Transformer event occlusion.
        </p>
      </section>

      {/* Main Split Explorer: Left selector (4 cols) + Right pitch & telemetry (8 cols) */}
      <section className="grid grid-cols-12 border-b border-rule-structural bg-surface">
        {/* Left Sequence Selector Sidebar */}
        <aside className="col-span-12 lg:col-span-4 border-b lg:border-b-0 lg:border-r border-rule-structural bg-surface flex flex-col">
          <div className="p-4 border-b border-rule-hairline flex flex-col gap-3">
            <div className="flex items-center justify-between gap-2">
              <span className="mono-xs uppercase text-muted-ink">COMPETITION FILTER</span>
              {loadingBank && <span className="mono-xs text-muted-ink">Loading banks...</span>}
            </div>
            <div role="group" aria-label="Competition filter" className="grid grid-cols-3 border border-primary">
              {(
                [
                  { id: "all", label: `All (${replayIndex.length})` },
                  {
                    id: "wc2022",
                    label: `WC22 (${replayIndex.filter((r) => r.competition === "wc2022").length})`,
                  },
                  {
                    id: "euro2024",
                    label: `Euro24 (${replayIndex.filter((r) => r.competition === "euro2024").length})`,
                  },
                ] as const
              ).map((opt, idx) => (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={compFilter === opt.id}
                  onClick={() => setCompFilter(opt.id)}
                  className={`py-1.5 px-2 mono-xs text-center transition-colors duration-100 ${
                    idx > 0 ? "border-l border-primary" : ""
                  } ${
                    compFilter === opt.id
                      ? "bg-primary text-on-primary"
                      : "bg-surface-plot text-on-surface hover:bg-surface"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
            {loadError && (
              <p role="alert" className="mono-xs text-danger-red">
                {loadError}
              </p>
            )}
          </div>

          <div className="max-h-[680px] overflow-y-auto divide-y divide-rule-hairline bg-surface-plot">
            {filteredIndex.map((item) => {
              const key = `${item.competition}:${item.replay_id}`;
              const isSelected = key === selectedKey;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => selectReplay(item)}
                  aria-current={isSelected ? "true" : undefined}
                  className={`w-full text-left p-3.5 transition-colors duration-100 border-l-2 ${
                    isSelected
                      ? "bg-surface border-pitch-emerald"
                      : "bg-surface-plot border-transparent hover:bg-surface"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="mono-xs uppercase text-muted-ink">
                      {item.competition === "wc2022" ? "WC22" : "EURO24"} #{item.replay_id} ·{" "}
                      {item.stage_name}
                    </span>
                    <span className="mono-xs tabular-nums text-danger-red font-semibold">
                      P̂ {formatFixed(item.peak_danger_prob, 2)}
                    </span>
                  </div>
                  <div className="text-sm font-medium text-on-surface mt-1">
                    {item.match_label} ({item.score_label})
                  </div>
                  <div className="flex flex-wrap items-center gap-2 mt-1 mono-xs text-muted-ink tabular-nums">
                    <span>{item.possession_team_name}</span>
                    <span>·</span>
                    <span>Poss #{item.possession}</span>
                    <span>·</span>
                    <span>{item.total_events} ev</span>
                    {item.ended_in_danger && (
                      <span className="text-pitch-emerald font-semibold">· DANGER</span>
                    )}
                    {item.has_shot && <span className="text-danger-red">· SHOT</span>}
                  </div>
                </button>
              );
            })}
          </div>
        </aside>

        {/* Right Interactive Pitch + Step Scrubber + Twin Readout */}
        <div className="col-span-12 lg:col-span-8 p-6 lg:p-8 flex flex-col gap-5 bg-surface">
          {/* Replay Metadata Header */}
          <div className="border border-rule-structural bg-surface-plot">
            <div className="px-4 py-3 border-b border-rule-hairline bg-surface flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-col gap-0.5">
                <span className="mono-xs uppercase text-muted-ink tabular-nums">
                  {currentReplay.evaluation_regime === "external_transfer_euro2024"
                    ? "UEFA EURO 2024 (ZERO-TUNING TRANSFER)"
                    : `FIFA WORLD CUP 2022 (OOF FOLD ${currentReplay.oof_test_fold})`}{" "}
                  · {currentReplay.match.stage_name} · {currentReplay.match.match_date}
                </span>
                <h2 className="headline-md text-on-surface">
                  {currentReplay.match.home_team} {currentReplay.match.home_score} -{" "}
                  {currentReplay.match.away_score} {currentReplay.match.away_team} ·{" "}
                  {currentReplay.possession_team_name} Possession #{currentReplay.possession}
                </h2>
              </div>
              <div className="flex items-center gap-3 mono-xs tabular-nums">
                <span className="px-2 py-1 border border-rule-structural bg-surface-plot text-on-surface">
                  {currentReplay.play_pattern}
                </span>
                <span
                  className={`px-2 py-1 border mono-xs ${
                    currentReplay.ended_in_danger
                      ? "border-pitch-emerald text-pitch-emerald bg-surface-plot"
                      : "border-rule-structural text-muted-ink bg-surface-plot"
                  }`}
                >
                  {currentReplay.ended_in_danger ? "ENDED IN DANGER" : "NO DANGER-10S"}
                </span>
              </div>
            </div>

            {/* Full 120x80 StatsBomb Pitch SVG */}
            <div className="p-4 bg-surface-plot">
              <PitchDiagram
                events={currentReplay.events}
                mode="full"
                activeStepIndex={clampedStepIdx}
                onSelectStep={(idx) => setActiveStepIdx(idx)}
                ariaLabel={`Full 120 by 80 StatsBomb pitch diagram for ${currentReplay.match.home_team} vs ${currentReplay.match.away_team}, possession ${currentReplay.possession}, active step ${clampedStepIdx + 1} of ${currentReplay.events.length}`}
              />
            </div>

            {/* Legend & Scrubber Controls */}
            <div className="px-4 py-3 border-t border-rule-hairline bg-surface flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setActiveStepIdx((i) => Math.max(0, i - 1))}
                    disabled={clampedStepIdx === 0}
                    className="px-3 py-1 border border-primary bg-surface-plot mono-xs text-on-surface disabled:opacity-40 hover:bg-surface"
                  >
                    ← Prev
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      setActiveStepIdx((i) => Math.min(currentReplay.events.length - 1, i + 1))
                    }
                    disabled={clampedStepIdx >= currentReplay.events.length - 1}
                    className="px-3 py-1 border border-primary bg-surface-plot mono-xs text-on-surface disabled:opacity-40 hover:bg-surface"
                  >
                    Next →
                  </button>
                  <span className="mono-sm text-on-surface tabular-nums ml-2">
                    Step {clampedStepIdx + 1} / {currentReplay.events.length}
                  </span>
                </div>

                <div className="flex flex-wrap items-center gap-3 mono-xs">
                  <span className="text-pitch-emerald">Solid: Pass/Action</span>
                  <span className="text-sequence-cobalt">Dashed: Carry</span>
                  <span className="text-danger-red">Red: Shot</span>
                  <span className="text-tabular-amber">Amber: Opponent</span>
                </div>
              </div>

              <div className="flex items-center gap-3">
                <label htmlFor="replay-step-slider" className="mono-xs text-muted-ink shrink-0">
                  Scrub event
                </label>
                <input
                  id="replay-step-slider"
                  type="range"
                  min={0}
                  max={Math.max(0, currentReplay.events.length - 1)}
                  value={clampedStepIdx}
                  onChange={(e) => setActiveStepIdx(Number(e.target.value))}
                  className="w-full accent-primary cursor-pointer"
                />
              </div>

              {/* Active Event Telemetry Readout */}
              {activeEvent && (
                <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 pt-2 border-t border-rule-hairline mono-xs tabular-nums">
                  <div>
                    <div className="text-muted-ink uppercase">Event Type</div>
                    <div className="text-on-surface font-semibold mt-0.5">
                      {activeEvent.event_type}
                    </div>
                  </div>
                  <div>
                    <div className="text-muted-ink uppercase">Team &amp; Clock</div>
                    <div className="text-on-surface mt-0.5">
                      {activeEvent.team_name} ({activeEvent.minute}:{String(activeEvent.second).padStart(2, "0")})
                    </div>
                  </div>
                  <div>
                    <div className="text-muted-ink uppercase">Coordinates</div>
                    <div className="text-on-surface mt-0.5">
                      {activeEvent.x !== null && activeEvent.y !== null
                        ? `(${formatFixed(activeEvent.x, 1)}, ${formatFixed(activeEvent.y, 1)})`
                        : "N/A"}
                      {activeEvent.under_pressure ? " · Pressed" : ""}
                    </div>
                  </div>
                  <div>
                    <div className="text-muted-ink uppercase">Calibrated P̂</div>
                    <div className="text-sequence-cobalt font-semibold mt-0.5">
                      {activeEvent.calibrated_danger_prob !== null
                        ? formatFixed(activeEvent.calibrated_danger_prob, 4)
                        : "Ineligible"}
                    </div>
                  </div>
                  <div>
                    <div className="text-muted-ink uppercase">Step STP ΔP̂</div>
                    <div
                      className={`font-semibold mt-0.5 ${
                        activeEvent.stp_delta !== null
                          ? activeEvent.stp_delta >= 0
                            ? "text-pitch-emerald"
                            : "text-danger-red"
                          : "text-muted-ink"
                      }`}
                    >
                      {activeEvent.stp_delta !== null
                        ? formatSigned(activeEvent.stp_delta, 4)
                        : "Boundary / N/A"}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Twin Readout Row: Probability & STP Curve + Occlusion vs Optional Attention */}
          <div className="grid grid-cols-12 gap-5">
            {/* (1) Probability & STP Strip */}
            <div className="col-span-12 xl:col-span-6 border border-rule-structural bg-surface-plot p-4 flex flex-col gap-3">
              <div className="flex items-center justify-between gap-2">
                <span className="mono-xs uppercase text-muted-ink">
                  DANGER-10S P̂ CURVE &amp; STP DELTA PER STEP
                </span>
                <span className="mono-xs text-on-surface tabular-nums">
                  PEAK {formatFixed(currentReplay.peak_danger_prob, 3)}
                </span>
              </div>

              {(() => {
                const w = 420;
                const h = 165;
                const padL = 34;
                const padR = 14;
                const probTop = 14;
                const probBottom = 86;
                const stpMid = 128;
                const stpHalfH = 26;
                const maxP = Math.max(
                  0.4,
                  ...timelineEvents.map((e) => (e.prob !== null ? e.prob : 0)),
                );
                const maxStp = Math.max(
                  0.05,
                  ...timelineEvents.map((e) => (e.stp !== null ? Math.abs(e.stp) : 0)),
                );
                const xFor = (i: number) =>
                  timelineEvents.length > 1
                    ? padL + (i / (timelineEvents.length - 1)) * (w - padL - padR)
                    : (padL + w - padR) / 2;
                const yForP = (p: number) =>
                  probBottom - (p / maxP) * (probBottom - probTop);

                const validProbPts = timelineEvents
                  .filter((e) => e.prob !== null)
                  .map((e) => `${xFor(e.idx)},${yForP(e.prob as number)}`)
                  .join(" ");

                const activeX = xFor(clampedStepIdx);
                const barW = Math.max(
                  2.5,
                  Math.min(10, (w - padL - padR) / Math.max(8, timelineEvents.length) - 1.5),
                );

                return (
                  <svg
                    viewBox={`0 0 ${w} ${h}`}
                    className="w-full h-auto block"
                    role="img"
                    aria-label="Synchronized Danger-10s probability trajectory and per-step STP delta bars"
                  >
                    {/* Active step vertical cursor */}
                    <line
                      x1={activeX}
                      y1={probTop - 4}
                      x2={activeX}
                      y2={h - 14}
                      stroke="#0F172A"
                      strokeWidth="1"
                      strokeDasharray="2 2"
                    />
                    {/* Prob axis */}
                    <line x1={padL} y1={probBottom} x2={w - padR} y2={probBottom} stroke="#CBD5E1" />
                    <line
                      x1={padL}
                      y1={probTop}
                      x2={w - padR}
                      y2={probTop}
                      stroke="#E2E8F0"
                      strokeDasharray="2 2"
                    />
                    <text
                      x={padL - 5}
                      y={probTop + 4}
                      textAnchor="end"
                      fontFamily="var(--font-jetbrains-mono), monospace"
                      fontSize="8.5"
                      fill="#475569"
                    >
                      {formatFixed(maxP, 2)}
                    </text>
                    <text
                      x={padL - 5}
                      y={probBottom}
                      textAnchor="end"
                      fontFamily="var(--font-jetbrains-mono), monospace"
                      fontSize="8.5"
                      fill="#475569"
                    >
                      0.00
                    </text>
                    <polyline fill="none" stroke="#047857" strokeWidth="1.75" points={validProbPts} />
                    {timelineEvents.map((e) =>
                      e.prob !== null ? (
                        <circle
                          key={`p-${e.idx}`}
                          cx={xFor(e.idx)}
                          cy={yForP(e.prob)}
                          r={e.idx === clampedStepIdx ? 4 : 2.25}
                          fill={e.idx === clampedStepIdx ? "#DC2626" : "#047857"}
                          className="cursor-pointer"
                          onClick={() => setActiveStepIdx(e.idx)}
                        />
                      ) : null,
                    )}

                    {/* STP Delta bars */}
                    <line x1={padL} y1={stpMid} x2={w - padR} y2={stpMid} stroke="#CBD5E1" />
                    <text
                      x={padL - 5}
                      y={stpMid + 3}
                      textAnchor="end"
                      fontFamily="var(--font-jetbrains-mono), monospace"
                      fontSize="8.5"
                      fill="#475569"
                    >
                      STP 0
                    </text>
                    {timelineEvents.map((e) => {
                      if (e.stp === null) return null;
                      const bh = Math.max(1.5, (Math.abs(e.stp) / maxStp) * stpHalfH);
                      const y = e.stp >= 0 ? stpMid - bh : stpMid;
                      return (
                        <rect
                          key={`stp-${e.idx}`}
                          x={xFor(e.idx) - barW / 2}
                          y={y}
                          width={barW}
                          height={bh}
                          fill={e.stp >= 0 ? "#047857" : "#DC2626"}
                          opacity={e.idx === clampedStepIdx ? 1 : 0.72}
                          className="cursor-pointer"
                          onClick={() => setActiveStepIdx(e.idx)}
                        />
                      );
                    })}
                    <text
                      x={padL}
                      y={h - 2}
                      fontFamily="var(--font-jetbrains-mono), monospace"
                      fontSize="8.5"
                      fill="#475569"
                    >
                      Step 1
                    </text>
                    <text
                      x={w - padR}
                      y={h - 2}
                      textAnchor="end"
                      fontFamily="var(--font-jetbrains-mono), monospace"
                      fontSize="8.5"
                      fill="#475569"
                    >
                      Step {timelineEvents.length}
                    </text>
                  </svg>
                );
              })()}
            </div>

            {/* (2) Transformer Event Occlusion + Optional Descriptive Attention Toggle */}
            <div className="col-span-12 xl:col-span-6 border border-rule-structural bg-surface-plot p-4 flex flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="mono-xs uppercase text-muted-ink">
                  TRANSFORMER OCCLUSION ΔP (STEP #{attributionSourceEvent?.stepNum ?? 0})
                </span>
                <label className="inline-flex items-center gap-1.5 mono-xs text-sequence-cobalt cursor-pointer">
                  <input
                    type="checkbox"
                    checked={showAttention}
                    onChange={(e) => setShowAttention(e.target.checked)}
                    className="accent-sequence-cobalt"
                  />
                  <span>Show descriptive attention</span>
                </label>
              </div>

              {attributionSourceEvent?.inherited && (
                <p className="mono-xs text-muted-ink">
                  Active step #{clampedStepIdx + 1} ({activeEvent?.event_type}) is ineligible for
                  Danger-10s scoring; displaying attribution from preceding eligible step #
                  {attributionSourceEvent.stepNum}.
                </p>
              )}

              {showAttention && (
                <div className="border-l-2 border-sequence-cobalt bg-surface px-3 py-1.5 text-xs text-muted-ink">
                  Descriptive attention weights are supplementary visualization only, not a causal
                  explanation (Spearman ρ = 0.188 vs event occlusion).
                </div>
              )}

              <div className="flex flex-col gap-2">
                {occlusionItems.length === 0 ? (
                  <p className="mono-xs text-muted-ink">
                    No occlusion attribution available for this event.
                  </p>
                ) : (
                  occlusionItems.map((item) => {
                    const stepNum = eventIndexToStep.get(item.event_index) ?? item.slot + 1;
                    const pct = Math.min(100, (Math.abs(item.delta_p) / maxAbsDeltaP) * 100);
                    const attn = attentionByEventIdx.get(item.event_index);
                    const attnPct =
                      attn !== undefined ? Math.min(100, (attn / maxAttnWeight) * 100) : 0;
                    return (
                      <div key={`attr-${item.event_index}-${item.slot}`} className="flex flex-col gap-1">
                        <div className="flex items-center justify-between gap-2 mono-xs tabular-nums">
                          <span className="text-on-surface">
                            #{stepNum} {item.event_type}
                          </span>
                          <span className="flex items-center gap-3">
                            <span
                              className={
                                item.delta_p >= 0
                                  ? "text-danger-red font-semibold"
                                  : "text-muted-ink"
                              }
                            >
                              Δp {formatSigned(item.delta_p, 4)}
                            </span>
                            {showAttention && attn !== undefined && (
                              <span className="text-sequence-cobalt">
                                attn {formatFixed(attn, 3)}
                              </span>
                            )}
                          </span>
                        </div>
                        <div className="w-full h-2 bg-surface border border-rule-hairline">
                          <div
                            className={`h-full ${item.delta_p >= 0 ? "bg-danger-red" : "bg-muted-ink"}`}
                            style={{ width: `${Math.max(2, pct)}%` }}
                          />
                        </div>
                        {showAttention && attn !== undefined && (
                          <div className="w-full h-1.5 bg-surface border border-rule-hairline">
                            <div
                              className="h-full bg-sequence-cobalt"
                              style={{ width: `${Math.max(2, attnPct)}%` }}
                            />
                          </div>
                        )}
                      </div>
                    );
                  })
                )}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Team STP Tactical Profiles Section */}
      <section className="p-6 lg:p-10 xl:p-12 bg-surface-plot flex flex-col gap-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-col gap-1">
            <span className="mono-xs uppercase tracking-widest text-muted-ink">
              TEAM TACTICAL PROFILES · SEQUENTIAL THREAT PROGRESSION (STP)
            </span>
            <h2 className="headline-lg text-on-surface">
              Team STP Profiles ({stpComp === "wc2022" ? "FIFA World Cup 2022" : "UEFA Euro 2024"})
            </h2>
            <p className="text-sm text-muted-ink">
              Same-possession expected danger delta aggregated per team across{" "}
              <span className="mono-sm text-on-surface tabular-nums">
                {formatInt(activeStpData.overall.valid_same_possession_transitions)}
              </span>{" "}
              valid transitions ({sortedTeams.length} teams).
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div role="group" aria-label="STP competition selector" className="inline-flex border border-primary">
              <button
                type="button"
                aria-pressed={stpComp === "wc2022"}
                onClick={() => setStpComp("wc2022")}
                className={`px-3 py-1.5 mono-xs uppercase ${
                  stpComp === "wc2022"
                    ? "bg-primary text-on-primary"
                    : "bg-surface-plot text-on-surface hover:bg-surface"
                }`}
              >
                Qatar 2022 ({wc22Stp.team_profiles.length})
              </button>
              <button
                type="button"
                aria-pressed={stpComp === "euro2024"}
                onClick={() => setStpComp("euro2024")}
                className={`px-3 py-1.5 mono-xs uppercase border-l border-primary ${
                  stpComp === "euro2024"
                    ? "bg-primary text-on-primary"
                    : "bg-surface-plot text-on-surface hover:bg-surface"
                }`}
              >
                Euro 2024 ({euro24Stp.team_profiles.length})
              </button>
            </div>

            <label className="inline-flex items-center gap-2 mono-xs text-muted-ink">
              <span>Sort:</span>
              <select
                value={teamSort}
                onChange={(e) => setTeamSort(e.target.value as TeamSortKey)}
                className="border border-rule-structural bg-surface-plot px-2.5 py-1.5 mono-xs text-on-surface"
              >
                <option value="mean_stp">Mean STP</option>
                <option value="sum_positive_stp">Sum Positive STP</option>
                <option value="positive_stp_rate">Positive STP Rate</option>
                <option value="mean_danger_prob">Mean Danger P̂</option>
              </select>
            </label>
          </div>
        </div>

        {/* Action-type STP strip */}
        <div className="grid grid-cols-2 sm:grid-cols-4 border border-rule-structural divide-y sm:divide-y-0 sm:divide-x divide-rule-hairline bg-surface">
          {(["Transition", "Pass", "Recovery", "Carry"] as const).map((action) => {
            const stat = activeStpData.by_action_type[action];
            return (
              <div key={action} className="p-4 flex flex-col gap-1">
                <span className="mono-xs uppercase text-muted-ink">{action}</span>
                <span className="font-mono text-xl font-semibold text-pitch-emerald tabular-nums">
                  {formatSigned(stat.mean_stp, 4)}
                </span>
                <span className="mono-xs text-muted-ink tabular-nums">
                  n={formatInt(stat.count)} · pos {formatPercent(stat.positive_stp_rate, 1)}
                </span>
              </div>
            );
          })}
        </div>

        {/* Team STP Table with inline bar */}
        <div
          tabIndex={0}
          role="region"
          aria-label="Team Sequential Threat Progression table"
          className="table-scroll-region border-t border-b border-rule-structural bg-surface-plot"
        >
          <table className="w-full border-collapse text-left min-w-[820px]">
            <thead>
              <tr className="border-b border-rule-structural bg-surface">
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink">
                  RANK &amp; TEAM
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                  MATCHES
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                  TRANSITIONS
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                  MEAN STP
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink">
                  PROFILE BAR ({teamSort.replaceAll("_", " ").toUpperCase()})
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                  POS STP RATE
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                  SUM +STP
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                  MEAN P̂
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule-hairline">
              {sortedTeams.map((team, idx) => {
                const barPct = Math.min(100, (Math.abs(team[teamSort]) / maxTeamMetric) * 100);
                return (
                  <tr key={`${stpComp}-${team.team_id}`} className="hover:bg-surface">
                    <th scope="row" className="py-2.5 px-3 text-sm font-normal text-on-surface">
                      <span className="mono-xs text-muted-ink mr-2 tabular-nums">
                        {String(idx + 1).padStart(2, "0")}
                      </span>
                      {team.team_name}
                    </th>
                    <td className="py-2.5 px-3 mono-sm tabular-nums text-right text-muted-ink">
                      {team.matches_played}
                    </td>
                    <td className="py-2.5 px-3 mono-sm tabular-nums text-right text-muted-ink">
                      {formatInt(team.n_stp_transitions)}
                    </td>
                    <td className="py-2.5 px-3 mono-sm tabular-nums text-right text-pitch-emerald font-semibold">
                      {formatSigned(team.mean_stp, 4)}
                    </td>
                    <td className="py-2.5 px-3 w-44">
                      <div className="w-full h-2.5 bg-surface border border-rule-hairline">
                        <div
                          className="h-full bg-pitch-emerald"
                          style={{ width: `${Math.max(3, barPct)}%` }}
                        />
                      </div>
                    </td>
                    <td className="py-2.5 px-3 mono-sm tabular-nums text-right text-on-surface">
                      {formatPercent(team.positive_stp_rate, 1)}
                    </td>
                    <td className="py-2.5 px-3 mono-sm tabular-nums text-right text-on-surface">
                      {formatFixed(team.sum_positive_stp, 1)}
                    </td>
                    <td className="py-2.5 px-3 mono-sm tabular-nums text-right text-muted-ink">
                      {formatFixed(team.mean_danger_prob, 4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
