"use client";

import { useState } from "react";
import { CiRangePlot } from "@/components/CiRangePlot";
import { ReliabilityChart } from "@/components/ReliabilityChart";
import {
  formatCiInterval,
  formatFixed,
  formatMeanStd,
  formatModelName,
  formatSigned,
} from "@/lib/format";
import type {
  AblationsSummary,
  CalibrationCurvesMap,
  CalibrationMethod,
  ModelProgressionRow,
  Phase2Summary,
  ShapFeatureEntry,
} from "@/lib/types";

interface BenchmarksClientProps {
  rowsByCalibration: Record<CalibrationMethod, ModelProgressionRow[]>;
  calibrationCurves: CalibrationCurvesMap;
  transformerCalAnalysis: Phase2Summary["danger_10s"]["models"]["small_causal_transformer"]["calibration_analysis"];
  cnnCalAnalysis: Phase2Summary["danger_10s"]["models"]["temporal_cnn_1d"]["calibration_analysis"];
  ablations: AblationsSummary;
  transformerRawSeedStd: number;
  topShap: ShapFeatureEntry[];
  dangerSamples: number;
  nextActionSamples: number;
}

const CALIBRATION_MODELS = [
  { id: "small_causal_transformer", label: "Small Causal Transformer" },
  { id: "temporal_cnn_1d", label: "Temporal CNN 1D" },
  { id: "xgboost_k8", label: "XGBoost (k=8)" },
  { id: "logistic_k8", label: "Logistic Regression (k=8)" },
  { id: "last_state_spatial", label: "Last-State Spatial (k=1)" },
] as const;

const ABLATION_ORDER = ["no_pressure", "k1_no_history", "no_tempo_score", "no_spatial"] as const;

const ABLATION_LABELS: Record<string, string> = {
  no_pressure: "Drop Pressure Features",
  k1_no_history: "k=1 (Drop Sequence History)",
  no_tempo_score: "Drop Tempo & Score State",
  no_spatial: "Drop Spatial Coordinates",
};

export function BenchmarksClient({
  rowsByCalibration,
  calibrationCurves,
  transformerCalAnalysis,
  cnnCalAnalysis,
  ablations,
  transformerRawSeedStd,
  topShap,
  dangerSamples,
  nextActionSamples,
}: BenchmarksClientProps) {
  const [task, setTask] = useState<"danger_10s" | "next_action">("danger_10s");
  const [calibration, setCalibration] = useState<CalibrationMethod>("platt");
  const [calModel, setCalModel] = useState<string>("small_causal_transformer");

  const rows = rowsByCalibration[calibration];
  const selectedCurves = calibrationCurves[calModel];

  // Ablation chart scaling
  const ablationDeltas = ABLATION_ORDER.map((key) => ({
    key,
    label: ABLATION_LABELS[key] ?? key,
    description: ablations.ablation_descriptions[key] ?? "",
    xgbDelta: ablations.deltas_vs_full[key].xgboost.delta_pr_auc,
    tfDelta: ablations.deltas_vs_full[key].small_causal_transformer.delta_pr_auc,
    xgbPrAuc: ablations.results[key].xgboost.bootstrap_ci.pr_auc.point_estimate,
    tfPrAuc: ablations.results[key].small_causal_transformer.bootstrap_ci.pr_auc.point_estimate,
    xgbBrierDelta: ablations.deltas_vs_full[key].xgboost.delta_brier_score,
    tfBrierDelta: ablations.deltas_vs_full[key].small_causal_transformer.delta_brier_score,
  }));

  const fullXgbPrAuc = ablations.results.full.xgboost.bootstrap_ci.pr_auc.point_estimate;
  const fullTfPrAuc =
    ablations.results.full.small_causal_transformer.bootstrap_ci.pr_auc.point_estimate;
  const maxAbsAblation = Math.max(
    0.01,
    ...ablationDeltas.flatMap((d) => [Math.abs(d.xgbDelta), Math.abs(d.tfDelta)]),
  );

  // SHAP scaling
  const maxShap = Math.max(0.01, ...topShap.map((s) => s.mean_abs_shap + s.std_abs_shap));

  return (
    <div className="flex flex-col">
      {/* Page Header */}
      <section className="p-6 lg:p-10 xl:p-12 border-b border-rule-structural bg-surface flex flex-col gap-4">
        <span className="mono-xs uppercase tracking-widest text-pitch-emerald">
          02 · BENCHMARKS &amp; ABLATIONS · FIFA WORLD CUP 2022 (5-FOLD MATCH CV)
        </span>
        <h1 className="display-xl text-on-surface">
          Model Benchmarks, Calibration &amp; Controlled Ablations
        </h1>
        <p className="text-base leading-6 text-muted-ink max-w-3xl">
          All evaluations run on identical match-grouped 5-fold splits across{" "}
          <span className="mono-md text-on-surface tabular-nums">
            {dangerSamples.toLocaleString("en-US")}
          </span>{" "}
          Danger-10s samples and{" "}
          <span className="mono-md text-on-surface tabular-nums">
            {nextActionSamples.toLocaleString("en-US")}
          </span>{" "}
          Next-Action samples with match-level bootstrap confidence intervals (B=1,000).
        </p>
      </section>

      {/* Section 1: Interactive Model Benchmark Comparison */}
      <section className="p-6 lg:p-10 xl:p-12 border-b border-rule-structural bg-surface-plot flex flex-col gap-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-col gap-1">
            <h2 className="headline-lg text-on-surface">
              {task === "danger_10s"
                ? "Danger-10s Task Comparison (Binary)"
                : "Next-Action Task Comparison (4-Class FSM)"}
            </h2>
            <p className="text-sm text-muted-ink">
              {task === "danger_10s"
                ? "Predicting non-penalty shot or penalty-box carry entry within (t, t + 10s] in the same possession."
                : "Predicting next terminal decision (Pass, Carry, Shot, or Turnover) from strictly causal k=8 history."}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div role="group" aria-label="Benchmark task selector" className="inline-flex border border-primary">
              <button
                type="button"
                aria-pressed={task === "danger_10s"}
                onClick={() => setTask("danger_10s")}
                className={`px-3.5 py-1.5 mono-xs uppercase transition-colors duration-100 ${
                  task === "danger_10s"
                    ? "bg-primary text-on-primary"
                    : "bg-surface-plot text-on-surface hover:bg-surface"
                }`}
              >
                Danger-10s
              </button>
              <button
                type="button"
                aria-pressed={task === "next_action"}
                onClick={() => setTask("next_action")}
                className={`px-3.5 py-1.5 mono-xs uppercase border-l border-primary transition-colors duration-100 ${
                  task === "next_action"
                    ? "bg-primary text-on-primary"
                    : "bg-surface-plot text-on-surface hover:bg-surface"
                }`}
              >
                Next-Action
              </button>
            </div>

            {task === "danger_10s" && (
              <div
                role="group"
                aria-label="Calibration variant selector"
                className="inline-flex border border-rule-structural"
              >
                {(["platt", "raw", "isotonic"] as const).map((cal, idx) => (
                  <button
                    key={cal}
                    type="button"
                    aria-pressed={calibration === cal}
                    onClick={() => setCalibration(cal)}
                    className={`px-3 py-1.5 mono-xs uppercase transition-colors duration-100 ${
                      idx > 0 ? "border-l border-rule-structural" : ""
                    } ${
                      calibration === cal
                        ? "bg-surface text-on-surface font-semibold underline decoration-pitch-emerald decoration-2 underline-offset-4"
                        : "bg-surface-plot text-muted-ink hover:text-on-surface"
                    }`}
                  >
                    {cal}
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>

        <div
          tabIndex={0}
          role="region"
          aria-label="Benchmark comparison table"
          className="table-scroll-region border-t border-b border-rule-structural bg-surface-plot"
        >
          {task === "danger_10s" ? (
            <table className="w-full border-collapse text-left min-w-[880px]">
              <thead>
                <tr className="border-b border-rule-structural bg-surface">
                  <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink">
                    MODEL FAMILY ({calibration.toUpperCase()})
                  </th>
                  <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink">
                    PR-AUC (95% CI / SD)
                  </th>
                  <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink">
                    95% CI RANGE [0.220, 0.315]
                  </th>
                  <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink text-right">
                    ROC-AUC
                  </th>
                  <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink text-right">
                    BRIER
                  </th>
                  <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink text-right">
                    ECE (10-BIN)
                  </th>
                  <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink text-right">
                    F1
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule-hairline">
                {rows.map((row) => (
                  <tr
                    key={row.id}
                    className={row.isHighlighted ? "bg-surface" : "hover:bg-surface"}
                  >
                    <th scope="row" className="py-3 px-4 text-sm font-normal text-on-surface">
                      {row.label}
                    </th>
                    <td
                      className={`py-3 px-4 mono-md tabular-nums ${
                        row.isHighlighted ? "text-sequence-cobalt font-semibold" : "text-on-surface"
                      }`}
                    >
                      {row.dangerUncertaintyKind === "seed_std" && row.dangerSeedStd !== undefined
                        ? formatMeanStd(row.dangerPrAuc, row.dangerSeedStd, 4)
                        : formatCiInterval(row.dangerPrAuc, row.dangerCiLow, row.dangerCiHigh)}
                    </td>
                    <td className="py-3 px-4">
                      <CiRangePlot
                        point={row.dangerPrAuc}
                        low={row.dangerCiLow}
                        high={row.dangerCiHigh}
                        domainMin={0.22}
                        domainMax={0.315}
                        color={row.accentHex}
                        highlighted={row.isHighlighted}
                        label={`${row.label} PR-AUC`}
                      />
                    </td>
                    <td className="py-3 px-4 mono-md tabular-nums text-right text-on-surface">
                      {formatFixed(row.dangerRocAuc, 4)}
                    </td>
                    <td className="py-3 px-4 mono-md tabular-nums text-right text-muted-ink">
                      {formatFixed(row.dangerBrier, 4)}
                    </td>
                    <td className="py-3 px-4 mono-md tabular-nums text-right text-on-surface">
                      {formatFixed(row.dangerEce, 4)}
                    </td>
                    <td className="py-3 px-4 mono-md tabular-nums text-right text-muted-ink">
                      {formatFixed(row.dangerF1, 4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <table className="w-full border-collapse text-left min-w-[820px]">
              <thead>
                <tr className="border-b border-rule-structural bg-surface">
                  <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink">
                    MODEL FAMILY
                  </th>
                  <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink">
                    MACRO-F1 (95% MATCH CI)
                  </th>
                  <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink">
                    INLINE RANGE [0.200, 0.560]
                  </th>
                  <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink text-right">
                    ACCURACY
                  </th>
                  <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink text-right">
                    LOG-LOSS
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule-hairline">
                {rows.map((row) => {
                  const low = row.nextActionMacroF1CiLow ?? row.nextActionMacroF1;
                  const high = row.nextActionMacroF1CiHigh ?? row.nextActionMacroF1;
                  return (
                    <tr
                      key={row.id}
                      className={row.isHighlighted ? "bg-surface" : "hover:bg-surface"}
                    >
                      <th scope="row" className="py-3 px-4 text-sm font-normal text-on-surface">
                        {row.label}
                      </th>
                      <td
                        className={`py-3 px-4 mono-md tabular-nums ${
                          row.isHighlighted ? "text-pitch-emerald font-semibold" : "text-on-surface"
                        }`}
                      >
                        {formatCiInterval(row.nextActionMacroF1, low, high)}
                      </td>
                      <td className="py-3 px-4">
                        <CiRangePlot
                          point={row.nextActionMacroF1}
                          low={low}
                          high={high}
                          domainMin={0.2}
                          domainMax={0.56}
                          color={row.accentHex}
                          highlighted={row.isHighlighted}
                          label={`${row.label} Next-Action Macro-F1`}
                        />
                      </td>
                      <td className="py-3 px-4 mono-md tabular-nums text-right text-on-surface">
                        {formatFixed(row.nextActionAccuracy, 4)}
                      </td>
                      <td className="py-3 px-4 mono-md tabular-nums text-right text-muted-ink">
                        {formatFixed(row.nextActionLogLoss, 4)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>
      </section>

      {/* Section 2: Calibration 10-bin Reliability Diagrams */}
      <section className="grid grid-cols-12 border-b border-rule-structural bg-surface">
        <div className="col-span-12 lg:col-span-5 p-6 lg:p-10 xl:p-12 border-b lg:border-b-0 lg:border-r border-rule-hairline flex flex-col gap-5">
          <div className="flex flex-col gap-2">
            <span className="mono-xs uppercase tracking-widest text-muted-ink">
              PROBABILITY CALIBRATION · 10-BIN RELIABILITY
            </span>
            <h2 className="headline-lg text-on-surface">Why Raw &amp; Platt Beat Isotonic</h2>
            <p className="text-sm leading-6 text-muted-ink">
              {transformerCalAnalysis.comparison_note}
            </p>
            <p className="text-sm leading-6 text-muted-ink">
              Temporal CNN 1D shows the same pattern: {cnnCalAnalysis.comparison_note}
            </p>
          </div>

          {/* Model selector for reliability diagram */}
          <div className="flex flex-col gap-2">
            <label htmlFor="cal-model-select" className="mono-xs uppercase text-muted-ink">
              Inspect 10-Bin Curve For Model
            </label>
            <select
              id="cal-model-select"
              value={calModel}
              onChange={(e) => setCalModel(e.target.value)}
              className="border border-rule-structural bg-surface-plot px-3 py-2 mono-sm text-on-surface"
            >
              {CALIBRATION_MODELS.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>

          {/* Transformer Internal Validation vs OOF summary */}
          <div className="border-t border-rule-hairline pt-4 flex flex-col gap-2">
            <span className="mono-xs uppercase text-muted-ink">
              TRANSFORMER INTERNAL VAL MEANS (ECE OVERFITTING CHECK)
            </span>
            <div className="grid grid-cols-3 gap-2 mono-xs tabular-nums">
              {(["raw", "platt", "isotonic"] as const).map((m) => {
                const stat = transformerCalAnalysis.internal_validation_means[m];
                return (
                  <div key={m} className="border border-rule-hairline bg-surface-plot p-2.5">
                    <div className="uppercase text-muted-ink">{m}</div>
                    <div className="text-on-surface mt-1">PR {formatFixed(stat.pr_auc, 4)}</div>
                    <div className="text-muted-ink">ECE {formatFixed(stat.ece, 4)}</div>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        <div className="col-span-12 lg:col-span-7 p-6 lg:p-10 xl:p-12 bg-surface-plot flex flex-col gap-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="headline-md text-on-surface">
              {formatModelName(calModel)} · Reliability Diagram (WC 2022 OOF)
            </h3>
            <div className="flex items-center gap-4 mono-xs">
              <span className="inline-flex items-center gap-1.5 text-pitch-emerald">
                <span className="w-3 h-0.5 bg-pitch-emerald inline-block" /> Platt
              </span>
              <span className="inline-flex items-center gap-1.5 text-sequence-cobalt">
                <span className="w-3 h-0.5 bg-sequence-cobalt inline-block" /> Raw
              </span>
              <span className="inline-flex items-center gap-1.5 text-tabular-amber">
                <span className="w-3 h-0.5 bg-tabular-amber inline-block" /> Isotonic
              </span>
            </div>
          </div>

          {selectedCurves && (
            <ReliabilityChart
              ariaLabel={`10-bin reliability diagram comparing Platt, Raw, and Isotonic calibration for ${formatModelName(calModel)}`}
              series={[
                { id: "platt", label: "Platt", color: "#047857", bins: selectedCurves.platt },
                {
                  id: "raw",
                  label: "Raw",
                  color: "#2563EB",
                  dashed: true,
                  bins: selectedCurves.raw,
                },
                {
                  id: "isotonic",
                  label: "Isotonic",
                  color: "#D97706",
                  bins: selectedCurves.isotonic,
                },
              ]}
            />
          )}
        </div>
      </section>

      {/* Section 3: 4 Controlled Ablations */}
      <section className="p-6 lg:p-10 xl:p-12 border-b border-rule-structural bg-surface flex flex-col gap-6">
        <div className="flex flex-wrap items-baseline justify-between gap-4">
          <div className="flex flex-col gap-1">
            <span className="mono-xs uppercase tracking-widest text-muted-ink">
              CONTROLLED ABLATIONS · SEED {ablations.seed}
            </span>
            <h2 className="headline-lg text-on-surface">
              Feature Group Sensitivity: XGBoost vs Small Causal Transformer
            </h2>
          </div>
          <div className="flex items-center gap-4 mono-xs">
            <span className="inline-flex items-center gap-1.5 text-tabular-amber">
              <span className="w-3 h-3 bg-tabular-amber inline-block" /> XGBoost (Full:{" "}
              {formatFixed(fullXgbPrAuc, 4)})
            </span>
            <span className="inline-flex items-center gap-1.5 text-sequence-cobalt">
              <span className="w-3 h-3 bg-sequence-cobalt inline-block" /> Transformer (Full:{" "}
              {formatFixed(fullTfPrAuc, 4)})
            </span>
          </div>
        </div>

        <div className="grid grid-cols-12 gap-6">
          {/* Delta PR-AUC Chart */}
          <div className="col-span-12 lg:col-span-6 border border-rule-structural bg-surface-plot p-5 flex flex-col gap-3">
            <span className="mono-xs uppercase text-muted-ink">
              Δ PR-AUC VS FULL MODEL (NEGATIVE = PERFORMANCE DROP)
            </span>
            <svg
              viewBox="0 0 540 220"
              className="w-full h-auto block"
              role="img"
              aria-label="Horizontal bar chart comparing Danger-10s PR-AUC delta across four ablations for XGBoost and Small Causal Transformer"
            >
              {/* Zero axis line positioned cleanly so negative bars extend left */}
              {(() => {
                const zeroX = 460;
                const maxNegWidth = 250;
                const maxPosWidth = 45;
                const scaleX = (delta: number) =>
                  delta < 0
                    ? (Math.abs(delta) / maxAbsAblation) * maxNegWidth
                    : (delta / maxAbsAblation) * maxPosWidth;
                return (
                  <>
                    <line x1={zeroX} y1={12} x2={zeroX} y2={204} stroke="#0F172A" strokeWidth="1" />
                    {ablationDeltas.map((row, idx) => {
                      const baseY = 18 + idx * 46;
                      const xgbW = Math.max(2, scaleX(row.xgbDelta));
                      const tfW = Math.max(2, scaleX(row.tfDelta));
                      const xgbX = row.xgbDelta < 0 ? zeroX - xgbW : zeroX;
                      const tfX = row.tfDelta < 0 ? zeroX - tfW : zeroX;
                      return (
                        <g
                          key={row.key}
                          fontFamily="var(--font-jetbrains-mono), monospace"
                          fontSize="10"
                        >
                          <text x={8} y={baseY + 14} fill="#0F172A" fontWeight="600">
                            {row.key}
                          </text>
                          {/* XGBoost bar */}
                          <rect x={xgbX} y={baseY} width={xgbW} height={11} fill="#D97706" />
                          <text
                            x={row.xgbDelta < 0 ? xgbX - 5 : xgbX + xgbW + 5}
                            y={baseY + 9}
                            textAnchor={row.xgbDelta < 0 ? "end" : "start"}
                            fill="#B45309"
                          >
                            {formatSigned(row.xgbDelta, 4)}
                          </text>
                          {/* Transformer bar */}
                          <rect x={tfX} y={baseY + 14} width={tfW} height={11} fill="#2563EB" />
                          <text
                            x={row.tfDelta < 0 ? tfX - 5 : tfX + tfW + 5}
                            y={baseY + 23}
                            textAnchor={row.tfDelta < 0 ? "end" : "start"}
                            fill="#1D4ED8"
                          >
                            {formatSigned(row.tfDelta, 4)}
                          </text>
                        </g>
                      );
                    })}
                  </>
                );
              })()}
            </svg>
          </div>

          {/* Ablations Table */}
          <div
            tabIndex={0}
            role="region"
            aria-label="Controlled ablations numeric breakdown"
            className="col-span-12 lg:col-span-6 table-scroll-region border border-rule-structural bg-surface-plot"
          >
            <table className="w-full border-collapse text-left min-w-[460px]">
              <thead>
                <tr className="border-b border-rule-structural bg-surface">
                  <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink">
                    ABLATION
                  </th>
                  <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                    XGB ΔPR-AUC
                  </th>
                  <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                    TF ΔPR-AUC
                  </th>
                  <th scope="col" className="py-2.5 px-3 mono-xs uppercase text-muted-ink text-right">
                    TF PR-AUC
                  </th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule-hairline">
                {ablationDeltas.map((row) => (
                  <tr key={row.key} className="hover:bg-surface">
                    <th scope="row" className="py-3 px-3 text-left font-normal">
                      <div className="mono-sm text-on-surface">{row.label}</div>
                      <div className="text-xs text-muted-ink mt-0.5">{row.description}</div>
                    </th>
                    <td className="py-3 px-3 mono-md tabular-nums text-right text-tabular-amber">
                      {formatSigned(row.xgbDelta, 4)}
                    </td>
                    <td className="py-3 px-3 mono-md tabular-nums text-right text-sequence-cobalt">
                      {formatSigned(row.tfDelta, 4)}
                    </td>
                    <td className="py-3 px-3 mono-md tabular-nums text-right text-on-surface">
                      {formatFixed(row.tfPrAuc, 4)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Single-Seed Ablation Stability Callout */}
        <aside
          aria-label="Single-seed ablation stability note"
          className="border border-rule-structural border-l-4 border-l-sequence-cobalt bg-surface-plot p-5 flex flex-col gap-2"
        >
          <span className="mono-xs uppercase tracking-widest text-sequence-cobalt">
            METHODOLOGICAL NOTE · SINGLE-SEED ABLATION STABILITY (SEED {ablations.seed})
          </span>
          <p className="text-sm leading-6 text-muted-ink">
            All four controlled ablations are evaluated on seed{" "}
            <span className="mono-xs text-on-surface tabular-nums">{ablations.seed}</span> only
            (raw OOF probabilities). On the Small Causal Transformer, the small positive PR-AUC
            deltas from removing pressure (
            <span className="mono-xs text-on-surface tabular-nums">
              {formatSigned(
                ablations.deltas_vs_full.no_pressure.small_causal_transformer.delta_pr_auc,
                4,
              )}
            </span>
            ) and tempo/score state (
            <span className="mono-xs text-on-surface tabular-nums">
              {formatSigned(
                ablations.deltas_vs_full.no_tempo_score.small_causal_transformer.delta_pr_auc,
                4,
              )}
            </span>
            ) fall within roughly 1 SD of the 5-seed Transformer standard deviation (
            <span className="mono-xs text-on-surface tabular-nums">
              ±{formatFixed(transformerRawSeedStd, 4)}
            </span>
            ). These deltas are consistent with single-seed variance or feature redundancy and do
            not establish a stable effect without multi-seed replication. By contrast, removing
            spatial geometry drops PR-AUC by{" "}
            <span className="mono-xs text-danger-red font-semibold tabular-nums">
              {formatSigned(
                ablations.deltas_vs_full.no_spatial.small_causal_transformer.delta_pr_auc,
                4,
              )}
            </span>
            , an effect an order of magnitude larger than seed variance.
          </p>
        </aside>
      </section>

      {/* Section 4: Top-15 XGBoost SHAP Feature Importance */}
      <section className="p-6 lg:p-10 xl:p-12 bg-surface-plot flex flex-col gap-5">
        <div className="flex flex-wrap items-baseline justify-between gap-4">
          <div className="flex flex-col gap-1">
            <span className="mono-xs uppercase tracking-widest text-muted-ink">
              TABULAR FEATURE ATTRIBUTION · 5-FOLD MEAN |SHAP| ± SD
            </span>
            <h2 className="headline-lg text-on-surface">
              Top-15 XGBoost SHAP Features (Danger-10s)
            </h2>
          </div>
          <span className="mono-xs text-muted-ink tabular-nums">
            78 CAUSAL FEATURES EVALUATED · SHOWING TOP {topShap.length}
          </span>
        </div>

        <div className="border border-rule-structural bg-surface-plot p-5">
          <svg
            viewBox="0 0 860 390"
            className="w-full h-auto block"
            role="img"
            aria-label="Horizontal bar chart of top 15 XGBoost features ranked by mean absolute SHAP value"
          >
            <line x1="215" y1="8" x2="215" y2="376" stroke="#CBD5E1" strokeWidth="1" />
            {topShap.map((item, idx) => {
              const y = 14 + idx * 24;
              const barMaxW = 540;
              const barW = Math.max(4, (item.mean_abs_shap / maxShap) * barMaxW);
              const errLow = Math.max(
                0,
                ((item.mean_abs_shap - item.std_abs_shap) / maxShap) * barMaxW,
              );
              const errHigh = ((item.mean_abs_shap + item.std_abs_shap) / maxShap) * barMaxW;
              const isSpatial =
                item.feature.includes("dist") ||
                item.feature.includes("_x") ||
                item.feature.includes("_y") ||
                item.feature.includes("angle") ||
                item.feature.includes("dx");
              return (
                <g
                  key={item.feature}
                  fontFamily="var(--font-jetbrains-mono), monospace"
                  fontSize="11"
                >
                  <text x={205} y={y + 11} textAnchor="end" fill="#0F172A">
                    {String(item.rank).padStart(2, "0")}. {item.feature}
                  </text>
                  <rect
                    x={215}
                    y={y}
                    width={barW}
                    height={14}
                    fill={isSpatial ? "#047857" : "#D97706"}
                  />
                  {/* Fold SD whisker */}
                  <line
                    x1={215 + errLow}
                    y1={y + 7}
                    x2={215 + errHigh}
                    y2={y + 7}
                    stroke="#0F172A"
                    strokeWidth="1.25"
                  />
                  <line
                    x1={215 + errHigh}
                    y1={y + 3}
                    x2={215 + errHigh}
                    y2={y + 11}
                    stroke="#0F172A"
                    strokeWidth="1.25"
                  />
                  <text x={215 + errHigh + 8} y={y + 11} fill="#475569">
                    {formatFixed(item.mean_abs_shap, 4)} ± {formatFixed(item.std_abs_shap, 3)}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      </section>
    </div>
  );
}
