"use client";

import Link from "next/link";
import { useState } from "react";
import { CiRangePlot } from "@/components/CiRangePlot";
import { ReliabilityChart } from "@/components/ReliabilityChart";
import {
  formatCiInterval,
  formatFixed,
  formatInt,
  formatMeanStd,
  formatModelName,
  formatPercent,
} from "@/lib/format";
import type {
  Euro2024Audit,
  EuroDangerSequenceCalBlock,
  EuroDangerTabularCalBlock,
  Phase3Summary,
} from "@/lib/types";

interface GeneralizationClientProps {
  phase3: Phase3Summary;
  wc22DangerBaseRate: number;
  euroAudit: Euro2024Audit;
}

const MODEL_ORDER = [
  "last_state_spatial",
  "logistic_k8",
  "xgboost_k8",
  "temporal_cnn_1d",
  "small_causal_transformer",
] as const;

const MODEL_COLORS: Record<string, string> = {
  last_state_spatial: "#475569",
  logistic_k8: "#0F172A",
  xgboost_k8: "#D97706",
  temporal_cnn_1d: "#047857",
  small_causal_transformer: "#2563EB",
};

function isSeqCal(
  block: EuroDangerTabularCalBlock | EuroDangerSequenceCalBlock,
): block is EuroDangerSequenceCalBlock {
  return "ensemble_metrics" in block;
}

export function GeneralizationClient({
  phase3,
  wc22DangerBaseRate,
  euroAudit,
}: GeneralizationClientProps) {
  const [ltoTask, setLtoTask] = useState<"danger_10s" | "next_action">("danger_10s");
  const [euroCal, setEuroCal] = useState<"platt" | "raw">("platt");
  const [stratumTask, setStratumTask] = useState<"danger_10s" | "next_action">("danger_10s");

  const lto = phase3.leave_teams_out_wc2022;
  const ext = phase3.external_transfer_euro2024;
  const overlap = ext.team_overlap;
  const strata = ext.stratified_breakdown.strata;
  const firstOobEvent = euroAudit.out_of_bounds_events?.[0];

  // Build Euro 2024 reliability series for all 5 models
  const euroReliabilitySeries = MODEL_ORDER.map((modelKey) => {
    const block = ext.danger_10s.models[modelKey].calibrations[euroCal];
    const bins = isSeqCal(block) ? block.ensemble_reliability_curve : block.reliability_curve;
    return {
      id: modelKey,
      label: formatModelName(modelKey),
      color: MODEL_COLORS[modelKey],
      dashed: modelKey === "last_state_spatial" || modelKey === "logistic_k8",
      bins,
    };
  });

  return (
    <div className="flex flex-col">
      {/* Page Header */}
      <section className="p-6 lg:p-10 xl:p-12 border-b border-rule-structural bg-surface flex flex-col gap-3">
        <span className="mono-xs uppercase tracking-widest text-pitch-emerald">
          04 · GENERALIZATION · FROZEN MODELS · ZERO TEST TUNING
        </span>
        <h1 className="display-xl text-on-surface">
          Leave-Teams-Out &amp; External Transfer to UEFA Euro 2024
        </h1>
        <p className="text-base leading-6 text-muted-ink max-w-3xl">
          All five frozen model families are evaluated under two strict out-of-distribution tests:
          4-group Leave-Teams-Out across Qatar 2022 (held-out teams are entirely absent from
          training and internal validation; all matches involving any held-out team are excluded
          from the training pool) and direct zero-tuning transfer to all{" "}
          <span className="mono-md text-on-surface tabular-nums">
            {ext.external_test_dataset.n_matches}
          </span>{" "}
          UEFA Euro 2024 matches (
          <span className="mono-md text-on-surface tabular-nums">
            {formatInt(phase3.euro2024_audit_overview.total_events)}
          </span>{" "}
          audited events).
        </p>
      </section>

      {/* SECTION 1: 4-GROUP LEAVE-TEAMS-OUT (QATAR 2022) */}
      <section className="p-6 lg:p-10 xl:p-12 border-b border-rule-structural bg-surface-plot flex flex-col gap-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-col gap-1">
            <span className="mono-xs uppercase tracking-widest text-muted-ink">
              LEVEL 2 VALIDATION · 4 DISJOINT 8-TEAM GROUPS (HELD-OUT TEAMS EXCLUDED FROM TRAINING)
            </span>
            <h2 className="headline-lg text-on-surface">
              Multi-Group Leave-Teams-Out on FIFA World Cup 2022
            </h2>
            <p className="text-sm text-muted-ink">
              Held-out teams are entirely absent from training and internal validation. All matches
              involving any held-out team are excluded from the training pool.
            </p>
          </div>

          <div role="group" aria-label="LTO task selector" className="inline-flex border border-primary">
            <button
              type="button"
              aria-pressed={ltoTask === "danger_10s"}
              onClick={() => setLtoTask("danger_10s")}
              className={`px-3.5 py-1.5 mono-xs uppercase ${
                ltoTask === "danger_10s"
                  ? "bg-primary text-on-primary"
                  : "bg-surface-plot text-on-surface hover:bg-surface"
              }`}
            >
              Danger-10s (Platt)
            </button>
            <button
              type="button"
              aria-pressed={ltoTask === "next_action"}
              onClick={() => setLtoTask("next_action")}
              className={`px-3.5 py-1.5 mono-xs uppercase border-l border-primary ${
                ltoTask === "next_action"
                  ? "bg-primary text-on-primary"
                  : "bg-surface-plot text-on-surface hover:bg-surface"
              }`}
            >
              Next-Action
            </button>
          </div>
        </div>

        {/* 4-Group Per-Model Breakdown Table */}
        <div
          tabIndex={0}
          role="region"
          aria-label="Leave-Teams-Out 4-group breakdown table"
          className="table-scroll-region border-t border-b border-rule-structural bg-surface-plot"
        >
          <table className="w-full border-collapse text-left min-w-[920px]">
            <thead>
              <tr className="border-b border-rule-structural bg-surface">
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink">
                  FROZEN MODEL
                </th>
                {lto.groups.map((g) => (
                  <th
                    key={g.group_name}
                    scope="col"
                    className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right"
                  >
                    {g.group_name.replace("group_", "GRP ")} ({g.n_test_matches}m)
                  </th>
                ))}
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                  4-GRP MEAN ± SD
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink">
                  POOLED 95% MATCH CI
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink">
                  CI PLOT
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule-hairline">
              {MODEL_ORDER.map((modelKey) => {
                if (ltoTask === "danger_10s") {
                  const block = lto.danger_10s.models[modelKey].calibrations.platt;
                  const ci = block.pooled_bootstrap_ci.pr_auc;
                  const ms = block.group_mean_std.pr_auc;
                  const isBest = modelKey === "small_causal_transformer";
                  return (
                    <tr key={modelKey} className={isBest ? "bg-surface" : "hover:bg-surface"}>
                      <th scope="row" className="py-3 px-3 text-sm font-normal text-on-surface">
                        {formatModelName(modelKey)}
                      </th>
                      {block.per_group.map((g) => (
                        <td
                          key={g.group_name}
                          className="py-3 px-3 mono-sm tabular-nums text-right text-muted-ink"
                        >
                          {formatFixed(g.pr_auc, 4)}
                        </td>
                      ))}
                      <td className="py-3 px-3 mono-sm tabular-nums text-right text-on-surface font-semibold">
                        {formatMeanStd(ms.mean, ms.std, 4)}
                      </td>
                      <td
                        className={`py-3 px-3 mono-sm tabular-nums ${
                          isBest ? "text-sequence-cobalt font-semibold" : "text-on-surface"
                        }`}
                      >
                        {formatCiInterval(ci.point_estimate, ci.ci_95_low, ci.ci_95_high)}
                      </td>
                      <td className="py-3 px-3">
                        <CiRangePlot
                          point={ci.point_estimate}
                          low={ci.ci_95_low}
                          high={ci.ci_95_high}
                          domainMin={0.21}
                          domainMax={0.32}
                          color={MODEL_COLORS[modelKey]}
                          highlighted={isBest}
                          label={`LTO ${formatModelName(modelKey)} PR-AUC`}
                        />
                      </td>
                    </tr>
                  );
                }

                const block = lto.next_action.models[modelKey];
                const ci = block.pooled_bootstrap_ci.macro_f1;
                const ms = block.group_mean_std.macro_f1;
                const isBest = modelKey === "small_causal_transformer";
                return (
                  <tr key={modelKey} className={isBest ? "bg-surface" : "hover:bg-surface"}>
                    <th scope="row" className="py-3 px-3 text-sm font-normal text-on-surface">
                      {formatModelName(modelKey)}
                    </th>
                    {block.per_group.map((g) => (
                      <td
                        key={g.group_name}
                        className="py-3 px-3 mono-sm tabular-nums text-right text-muted-ink"
                      >
                        {formatFixed(g.macro_f1, 4)}
                      </td>
                    ))}
                    <td className="py-3 px-3 mono-sm tabular-nums text-right text-on-surface font-semibold">
                      {formatMeanStd(ms.mean, ms.std, 4)}
                    </td>
                    <td
                      className={`py-3 px-3 mono-sm tabular-nums ${
                        isBest ? "text-pitch-emerald font-semibold" : "text-on-surface"
                      }`}
                    >
                      {formatCiInterval(ci.point_estimate, ci.ci_95_low, ci.ci_95_high)}
                    </td>
                    <td className="py-3 px-3">
                      <CiRangePlot
                        point={ci.point_estimate}
                        low={ci.ci_95_low}
                        high={ci.ci_95_high}
                        domainMin={0.2}
                        domainMax={0.56}
                        color={MODEL_COLORS[modelKey]}
                        highlighted={isBest}
                        label={`LTO ${formatModelName(modelKey)} Next-Action Macro-F1`}
                      />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* 4-Group Split Composition Details */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 border border-rule-structural divide-y sm:divide-y-0 sm:divide-x divide-rule-hairline bg-surface">
          {lto.groups.map((g) => (
            <div key={g.group_name} className="p-4 flex flex-col gap-1.5">
              <div className="flex items-center justify-between">
                <span className="mono-xs uppercase font-semibold text-on-surface">
                  {g.group_name}
                </span>
                <span className="mono-xs text-muted-ink tabular-nums">
                  {g.n_test_matches} test · {g.n_excluded_bridge_matches} bridge excl.
                </span>
              </div>
              <p className="text-xs leading-5 text-muted-ink">{g.test_teams.join(", ")}</p>
              <span className="mono-xs text-muted-ink tabular-nums mt-auto pt-1">
                {formatInt(g.n_danger_test_samples)} Danger samples (
                {formatPercent(g.danger_test_positive_rate, 2)} pos)
              </span>
            </div>
          ))}
        </div>
      </section>

      {/* SECTION 2: EXTERNAL CROSS-COMPETITION TRANSFER (UEFA EURO 2024) */}
      <section className="p-6 lg:p-10 xl:p-12 border-b border-rule-structural bg-surface flex flex-col gap-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-col gap-1">
            <span className="mono-xs uppercase tracking-widest text-pitch-emerald">
              LEVEL 3 VALIDATION · ZERO RETUNING · TRAINED EXCLUSIVELY ON WC 2022
            </span>
            <h2 className="headline-lg text-on-surface">
              External Cross-Competition Transfer: UEFA Euro 2024 (
              {ext.external_test_dataset.n_matches} Matches)
            </h2>
            <p className="text-sm text-muted-ink">
              Frozen scalers, Platt calibrators, and decision thresholds fitted on Qatar 2022 (
              <span className="mono-xs text-on-surface tabular-nums">
                {formatPercent(wc22DangerBaseRate, 2)}
              </span>{" "}
              base rate) applied directly to{" "}
              <span className="mono-xs text-on-surface tabular-nums">
                {formatInt(ext.danger_10s.n_samples)}
              </span>{" "}
              Euro 2024 Danger-10s samples (
              <span className="mono-xs text-on-surface tabular-nums">
                {formatPercent(ext.danger_10s.positive_rate, 2)}
              </span>{" "}
              base rate) and{" "}
              <span className="mono-xs text-on-surface tabular-nums">
                {formatInt(ext.next_action.n_samples)}
              </span>{" "}
              Next-Action samples.
            </p>
          </div>

          <div
            role="group"
            aria-label="Euro 2024 calibration variant"
            className="inline-flex border border-primary"
          >
            {(["platt", "raw"] as const).map((cal, idx) => (
              <button
                key={cal}
                type="button"
                aria-pressed={euroCal === cal}
                onClick={() => setEuroCal(cal)}
                className={`px-3.5 py-1.5 mono-xs uppercase ${
                  idx > 0 ? "border-l border-primary" : ""
                } ${
                  euroCal === cal
                    ? "bg-primary text-on-primary"
                    : "bg-surface-plot text-on-surface hover:bg-surface"
                }`}
              >
                {cal}
              </button>
            ))}
          </div>
        </div>

        {/* Full Euro 2024 Transfer Table */}
        <div
          tabIndex={0}
          role="region"
          aria-label="UEFA Euro 2024 zero-tuning transfer comparison table"
          className="table-scroll-region border-t border-b border-rule-structural bg-surface-plot"
        >
          <table className="w-full border-collapse text-left min-w-[920px]">
            <thead>
              <tr className="border-b border-rule-structural bg-surface">
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink">
                  FROZEN MODEL ({euroCal.toUpperCase()})
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink">
                  DANGER PR-AUC (95% MATCH CI)
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink">
                  CI PLOT [0.230, 0.340]
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                  ROC-AUC
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                  BRIER / ECE
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                  NEXT-ACTION MACRO-F1
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule-hairline">
              {MODEL_ORDER.map((modelKey) => {
                const dBlock = ext.danger_10s.models[modelKey].calibrations[euroCal];
                const naBlock = ext.next_action.models[modelKey];
                const ci = isSeqCal(dBlock) ? dBlock.ensemble_bootstrap_ci : dBlock.bootstrap_ci;
                const metrics = isSeqCal(dBlock) ? dBlock.ensemble_metrics : dBlock.metrics;
                const seedMean = isSeqCal(dBlock) ? dBlock.seed_mean_std.pr_auc : null;
                const naF1 =
                  naBlock.ensemble_metrics?.macro_f1 ?? naBlock.metrics?.macro_f1 ?? 0;
                const isBest = modelKey === "small_causal_transformer";
                return (
                  <tr key={modelKey} className={isBest ? "bg-surface" : "hover:bg-surface"}>
                    <th scope="row" className="py-3 px-3 text-left font-normal">
                      <div className="text-sm text-on-surface">
                        {formatModelName(modelKey)}
                        {isSeqCal(dBlock) ? " (5-seed ensemble)" : ""}
                      </div>
                      {seedMean && (
                        <div className="mono-xs text-muted-ink tabular-nums">
                          5-seed mean: {formatMeanStd(seedMean.mean, seedMean.std, 4)}
                        </div>
                      )}
                    </th>
                    <td
                      className={`py-3 px-3 mono-sm tabular-nums ${
                        isBest ? "text-sequence-cobalt font-semibold" : "text-on-surface"
                      }`}
                    >
                      {formatCiInterval(
                        ci.pr_auc.point_estimate,
                        ci.pr_auc.ci_95_low,
                        ci.pr_auc.ci_95_high,
                      )}
                    </td>
                    <td className="py-3 px-3">
                      <CiRangePlot
                        point={ci.pr_auc.point_estimate}
                        low={ci.pr_auc.ci_95_low}
                        high={ci.pr_auc.ci_95_high}
                        domainMin={0.23}
                        domainMax={0.34}
                        color={MODEL_COLORS[modelKey]}
                        highlighted={isBest}
                        label={`Euro 2024 ${formatModelName(modelKey)} PR-AUC`}
                      />
                    </td>
                    <td className="py-3 px-3 mono-sm tabular-nums text-right text-on-surface">
                      {formatFixed(metrics.roc_auc, 4)}
                    </td>
                    <td className="py-3 px-3 mono-sm tabular-nums text-right text-muted-ink">
                      {formatFixed(metrics.brier_score, 4)} / {formatFixed(metrics.ece, 4)}
                    </td>
                    <td
                      className={`py-3 px-3 mono-sm tabular-nums text-right ${
                        isBest ? "text-pitch-emerald font-semibold" : "text-on-surface"
                      }`}
                    >
                      {formatFixed(naF1, 4)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        {/* Euro 2024 Reliability Curve + Base-Rate Shift Note */}
        <div className="grid grid-cols-12 border border-rule-structural bg-surface-plot">
          <div className="col-span-12 lg:col-span-5 p-6 border-b lg:border-b-0 lg:border-r border-rule-hairline flex flex-col justify-between gap-4">
            <div className="flex flex-col gap-2">
              <span className="mono-xs uppercase tracking-widest text-muted-ink">
                OUT-OF-DOMAIN CALIBRATION · EURO 2024
              </span>
              <h3 className="headline-md text-on-surface">
                Reliability Under Cross-Tournament Base-Rate Shift
              </h3>
              <p className="text-sm leading-6 text-muted-ink">
                Euro 2024 has a higher Danger-10s base rate (
                <span className="mono-xs text-on-surface tabular-nums">
                  {formatPercent(ext.danger_10s.positive_rate, 2)}
                </span>
                ) than Qatar 2022 (
                <span className="mono-xs text-on-surface tabular-nums">
                  {formatPercent(wc22DangerBaseRate, 2)}
                </span>
                ). Because calibrators are frozen on WC 2022, probabilities stay well aligned
                across the primary low-probability bins while upper bins reflect tournament tempo
                differences.
              </p>
            </div>
            <div className="flex flex-col gap-1.5 border-t border-rule-hairline pt-3 mono-xs">
              {euroReliabilitySeries.map((s) => (
                <div key={s.id} className="flex items-center gap-2">
                  <span
                    className="w-4 h-0.5 inline-block"
                    style={{ backgroundColor: s.color }}
                  />
                  <span className="text-on-surface">{s.label}</span>
                </div>
              ))}
            </div>
          </div>

          <div className="col-span-12 lg:col-span-7 p-6">
            <ReliabilityChart
              series={euroReliabilitySeries}
              ariaLabel={`UEFA Euro 2024 10-bin reliability diagram across all five frozen models using ${euroCal} probabilities`}
            />
          </div>
        </div>

        {/* 1-line Euro 2024 coordinate audit note */}
        <p className="text-xs leading-5 text-muted-ink">
          <span className="mono-xs uppercase text-on-surface">Euro 2024 coordinate audit:</span>{" "}
          {euroAudit.total_out_of_bounds_coordinates} of{" "}
          <span className="mono-xs tabular-nums text-on-surface">
            {formatInt(euroAudit.total_coordinates_checked)}
          </span>{" "}
          checked coordinates falls outside [0, 120] x [0, 80]
          {firstOobEvent
            ? ` (match ${firstOobEvent.match_id}, raw (${formatFixed(firstOobEvent.raw_x, 1)}, ${formatFixed(firstOobEvent.raw_y, 1)}), kept unclipped and excluded from eligible sample sets)`
            : ""}
          .{" "}
          <Link
            href="/methodology/#euro2024-anomaly-provenance"
            className="text-sequence-cobalt underline hover:text-on-surface"
          >
            Inspect Data Anomaly Provenance on Methodology →
          </Link>
        </p>
      </section>

      {/* SECTION 3: TRANSPARENT STRATIFIED BREAKDOWN (WC22-OVERLAPPING VS NON-WC22 TEAMS) */}
      <section className="p-6 lg:p-10 xl:p-12 bg-surface-plot flex flex-col gap-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="flex flex-col gap-1">
            <span className="mono-xs uppercase tracking-widest text-muted-ink">
              TEAM OVERLAP AUDIT &amp; STRATIFIED TRANSFER
            </span>
            <h2 className="headline-lg text-on-surface">
              WC 2022-Overlapping Teams vs Non-WC 2022 Teams on Euro 2024
            </h2>
            <p className="text-sm text-muted-ink max-w-3xl">
              Half of the 24 UEFA Euro 2024 squads appeared in Qatar 2022 ({overlap.overlapping_team_count}{" "}
              overlapping teams, {overlap.euro2024_only_team_count} unseen teams). Match composition:{" "}
              {overlap.euro2024_match_composition.both_teams_in_wc2022.count} both-in-WC22,{" "}
              {overlap.euro2024_match_composition.one_team_in_wc2022.count} one-in-WC22,{" "}
              {overlap.euro2024_match_composition.neither_team_in_wc2022.count} neither-in-WC22.
            </p>
          </div>

          <div
            role="group"
            aria-label="Stratified breakdown task selector"
            className="inline-flex border border-primary"
          >
            <button
              type="button"
              aria-pressed={stratumTask === "danger_10s"}
              onClick={() => setStratumTask("danger_10s")}
              className={`px-3.5 py-1.5 mono-xs uppercase ${
                stratumTask === "danger_10s"
                  ? "bg-primary text-on-primary"
                  : "bg-surface-plot text-on-surface hover:bg-surface"
              }`}
            >
              Danger-10s
            </button>
            <button
              type="button"
              aria-pressed={stratumTask === "next_action"}
              onClick={() => setStratumTask("next_action")}
              className={`px-3.5 py-1.5 mono-xs uppercase border-l border-primary ${
                stratumTask === "next_action"
                  ? "bg-primary text-on-primary"
                  : "bg-surface-plot text-on-surface hover:bg-surface"
              }`}
            >
              Next-Action
            </button>
          </div>
        </div>

        {/* Team Roster Comparison */}
        <div className="grid grid-cols-12 border border-rule-structural bg-surface divide-y md:divide-y-0 md:divide-x divide-rule-hairline">
          <div className="col-span-12 md:col-span-6 p-4 flex flex-col gap-1.5">
            <span className="mono-xs uppercase text-sequence-cobalt font-semibold">
              IN WC 2022 ({strata.in_wc2022.team_count} TEAMS ·{" "}
              {formatInt(strata.in_wc2022.danger_10s.n_samples)} DANGER SAMPLES ·{" "}
              {formatPercent(strata.in_wc2022.danger_10s.positive_rate, 2)} POS)
            </span>
            <p className="text-xs leading-5 text-muted-ink">{strata.in_wc2022.teams.join(", ")}</p>
          </div>
          <div className="col-span-12 md:col-span-6 p-4 flex flex-col gap-1.5">
            <span className="mono-xs uppercase text-pitch-emerald font-semibold">
              ABSENT FROM WC 2022 ({strata.absent_from_wc2022.team_count} TEAMS ·{" "}
              {formatInt(strata.absent_from_wc2022.danger_10s.n_samples)} DANGER SAMPLES ·{" "}
              {formatPercent(strata.absent_from_wc2022.danger_10s.positive_rate, 2)} POS)
            </span>
            <p className="text-xs leading-5 text-muted-ink">
              {strata.absent_from_wc2022.teams.join(", ")}
            </p>
          </div>
        </div>

        {/* Stratified Performance Table */}
        <div
          tabIndex={0}
          role="region"
          aria-label="Stratified team-overlap transfer comparison table"
          className="table-scroll-region border-t border-b border-rule-structural bg-surface-plot"
        >
          <table className="w-full border-collapse text-left min-w-[820px]">
            <thead>
              <tr className="border-b border-rule-structural bg-surface">
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink">
                  FROZEN MODEL
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink">
                  IN WC 2022 ({stratumTask === "danger_10s" ? "PR-AUC 95% CI" : "MACRO-F1 95% CI"})
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink">
                  ABSENT FROM WC 2022 (
                  {stratumTask === "danger_10s" ? "PR-AUC 95% CI" : "MACRO-F1 95% CI"})
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                  {stratumTask === "danger_10s" ? "IN-WC22 ROC-AUC" : "IN-WC22 ACC"}
                </th>
                <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                  {stratumTask === "danger_10s" ? "UNSEEN ROC-AUC" : "UNSEEN ACC"}
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule-hairline">
              {MODEL_ORDER.map((modelKey) => {
                const isBest = modelKey === "small_causal_transformer";
                if (stratumTask === "danger_10s") {
                  const inM = strata.in_wc2022.danger_10s.models[modelKey];
                  const absM = strata.absent_from_wc2022.danger_10s.models[modelKey];
                  return (
                    <tr key={modelKey} className={isBest ? "bg-surface" : "hover:bg-surface"}>
                      <th scope="row" className="py-3 px-3 text-sm font-normal text-on-surface">
                        {formatModelName(modelKey)}
                      </th>
                      <td className="py-3 px-3 mono-sm tabular-nums text-on-surface">
                        {formatCiInterval(
                          inM.bootstrap_ci.pr_auc.point_estimate,
                          inM.bootstrap_ci.pr_auc.ci_95_low,
                          inM.bootstrap_ci.pr_auc.ci_95_high,
                        )}
                      </td>
                      <td
                        className={`py-3 px-3 mono-sm tabular-nums ${
                          isBest ? "text-pitch-emerald font-semibold" : "text-on-surface"
                        }`}
                      >
                        {formatCiInterval(
                          absM.bootstrap_ci.pr_auc.point_estimate,
                          absM.bootstrap_ci.pr_auc.ci_95_low,
                          absM.bootstrap_ci.pr_auc.ci_95_high,
                        )}
                      </td>
                      <td className="py-3 px-3 mono-sm tabular-nums text-right text-muted-ink">
                        {formatFixed(inM.metrics.roc_auc, 4)}
                      </td>
                      <td className="py-3 px-3 mono-sm tabular-nums text-right text-muted-ink">
                        {formatFixed(absM.metrics.roc_auc, 4)}
                      </td>
                    </tr>
                  );
                }

                const inM = strata.in_wc2022.next_action.models[modelKey];
                const absM = strata.absent_from_wc2022.next_action.models[modelKey];
                return (
                  <tr key={modelKey} className={isBest ? "bg-surface" : "hover:bg-surface"}>
                    <th scope="row" className="py-3 px-3 text-sm font-normal text-on-surface">
                      {formatModelName(modelKey)}
                    </th>
                    <td className="py-3 px-3 mono-sm tabular-nums text-on-surface">
                      {formatCiInterval(
                        inM.bootstrap_ci.macro_f1.point_estimate,
                        inM.bootstrap_ci.macro_f1.ci_95_low,
                        inM.bootstrap_ci.macro_f1.ci_95_high,
                      )}
                    </td>
                    <td
                      className={`py-3 px-3 mono-sm tabular-nums ${
                        isBest ? "text-pitch-emerald font-semibold" : "text-on-surface"
                      }`}
                    >
                      {formatCiInterval(
                        absM.bootstrap_ci.macro_f1.point_estimate,
                        absM.bootstrap_ci.macro_f1.ci_95_low,
                        absM.bootstrap_ci.macro_f1.ci_95_high,
                      )}
                    </td>
                    <td className="py-3 px-3 mono-sm tabular-nums text-right text-muted-ink">
                      {formatFixed(inM.metrics.accuracy, 4)}
                    </td>
                    <td className="py-3 px-3 mono-sm tabular-nums text-right text-muted-ink">
                      {formatFixed(absM.metrics.accuracy, 4)}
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
