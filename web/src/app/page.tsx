import Link from "next/link";
import { CiRangePlot } from "@/components/CiRangePlot";
import { HeroReplayCard } from "@/components/HeroReplayCard";
import {
  buildModelProgressionRows,
  getSiteGlobalCounts,
  loadEuro2024CuratedReplays,
  loadPhase1Summary,
  loadPhase2Summary,
  loadWc22CuratedReplays,
  loadWc22CuratedReplays360,
  loadWc22StpProfiles,
  selectHeroReplay,
  sliceReplay360Data,
} from "@/lib/data";
import { formatCiInterval, formatFixed, formatInt, formatMeanStd, formatSigned } from "@/lib/format";

export default function OverviewPage() {
  const counts = getSiteGlobalCounts();
  const phase1 = loadPhase1Summary();
  const phase2 = loadPhase2Summary();
  const stpProfiles = loadWc22StpProfiles();
  const wcReplays = loadWc22CuratedReplays();
  const euroReplays = loadEuro2024CuratedReplays();
  const wcReplays360 = loadWc22CuratedReplays360();
  const heroReplay = selectHeroReplay(wcReplays);
  const hero360 = sliceReplay360Data(heroReplay, wcReplays360);
  const totalReplayCount = wcReplays.length + euroReplays.length;

  // Use raw OOF probabilities consistently for the primary progression table
  const progressionRows = buildModelProgressionRows(phase1, phase2, "raw");

  const tfEnsRaw =
    phase2.danger_10s.models.small_causal_transformer.seed_ensemble_bootstrap_ci.raw;
  const tfEnsPlatt =
    phase2.danger_10s.models.small_causal_transformer.seed_ensemble_bootstrap_ci.platt;
  const xgbRaw = phase1.danger_10s.bootstrap_ci.xgboost_k8.raw;
  const spatialRaw = phase1.danger_10s.bootstrap_ci.last_state_spatial.raw;

  const tfNaSeedMean = phase2.next_action.models.small_causal_transformer.seed_mean_std.macro_f1;
  const xgbNa = phase1.next_action.bootstrap_ci.xgboost_k8.macro_f1;

  const occSummary = phase2.transformer_occlusion_summary;
  const spearmanRho = occSummary.occlusion_vs_descriptive_attention_spearman.mean_spearman_rho;
  const lagSeries = [...occSummary.by_lag].sort(
    (a, b) => b.lag_from_current - a.lag_from_current,
  );
  const lag0 = lagSeries.find((l) => l.lag_from_current === 0);
  const lag1 = lagSeries.find((l) => l.lag_from_current === 1);
  const lag0ToLag1Ratio =
    lag0 && lag1 && lag1.mean_abs_delta_p > 0
      ? lag0.mean_abs_delta_p / lag1.mean_abs_delta_p
      : 1;

  // STP bar chart rows (ordered descending by mean STP)
  const stpActionOrder = ["Transition", "Pass", "Recovery", "Carry"] as const;
  const stpBars = stpActionOrder.map((action) => {
    const stat = stpProfiles.by_action_type[action];
    return {
      action,
      meanStp: stat.mean_stp,
      count: stat.count,
      color: action === "Carry" ? "#2563EB" : "#047857",
    };
  });
  const maxStpVal = Math.max(0.001, ...stpBars.map((b) => b.meanStp));

  // Dual-series chart geometry for Attention vs Event Occlusion by Lag
  const lagChartLeft = 56;
  const lagChartRight = 490;
  const lagChartTop = 24;
  const lagChartBottom = 118;
  const maxAttn = Math.max(0.01, ...lagSeries.map((l) => l.mean_descriptive_attention));
  const maxOcc = Math.max(0.001, ...lagSeries.map((l) => l.mean_abs_delta_p));
  const lagPts = lagSeries.map((entry, idx) => {
    const t = lagSeries.length > 1 ? idx / (lagSeries.length - 1) : 0;
    const x = lagChartLeft + t * (lagChartRight - lagChartLeft);
    const yAttn =
      lagChartBottom - (entry.mean_descriptive_attention / (maxAttn * 1.08)) * (lagChartBottom - lagChartTop);
    const yOcc =
      lagChartBottom - (entry.mean_abs_delta_p / (maxOcc * 1.08)) * (lagChartBottom - lagChartTop);
    return { ...entry, x, yAttn, yOcc };
  });

  const ciDomainMin = 0.22;
  const ciDomainMax = 0.315;

  return (
    <>
      {/* 1. SPLIT HERO SECTION (5 col / 7 col) */}
      <section className="grid grid-cols-12 border-b border-rule-structural">
        {/* Left (5 cols): Research Question & Actions */}
        <div className="col-span-12 lg:col-span-5 p-6 lg:p-10 xl:p-12 flex flex-col justify-between gap-8 border-b lg:border-b-0 lg:border-r border-rule-hairline">
          <div className="flex flex-col gap-6">
            <span className="mono-xs uppercase tracking-widest text-pitch-emerald">
              APPLIED ML OBSERVATORY · STATSBOMB OPEN DATA
            </span>

            <h1 className="display-xl text-on-surface text-balance">
              Do sequence models beat tabular features in football?
            </h1>

            <p className="text-base leading-6 text-muted-ink max-w-prose">
              An anti-leakage benchmark comparing spatial baselines, XGBoost, Temporal CNNs, and
              Causal Transformers on{" "}
              <span className="mono-md text-on-surface tabular-nums">
                {formatInt(counts.wc22Events)}
              </span>{" "}
              real World Cup 2022 events ({counts.wc22Matches} matches), evaluated zero-tuning on{" "}
              <span className="mono-md text-on-surface tabular-nums">
                {formatInt(counts.euro24Events)}
              </span>{" "}
              Euro 2024 events ({counts.euro24Matches} matches).
            </p>

            <div className="flex flex-wrap items-center gap-3 pt-1">
              <Link
                href="/replays/"
                className="inline-flex items-center justify-center gap-2 bg-primary text-on-primary border border-primary rounded-none px-5 py-2.5 mono-md transition-colors duration-100 hover:bg-muted-ink hover:border-muted-ink"
              >
                <span>Inspect Pitch Replays →</span>
              </Link>

              <Link
                href="/benchmarks/"
                className="inline-flex items-center justify-center gap-2 bg-surface-plot text-primary border border-primary rounded-none px-5 py-2.5 mono-md transition-colors duration-100 hover:bg-surface"
              >
                <span>Compare Models &amp; Ablations</span>
              </Link>
            </div>
          </div>

          <div className="pt-5 border-t border-rule-hairline flex flex-wrap items-center justify-between gap-3">
            <span className="mono-xs text-muted-ink tabular-nums">
              Static observatory of pre-computed experiments · SHA-256 verified
            </span>
            <span className="mono-xs text-on-surface tabular-nums">5-FOLD MATCH CV</span>
          </div>
        </div>

        {/* Right (7 cols): Real Curated Qatar 2022 Sequence + Twin-Strip Tufte Readout */}
        <div className="col-span-12 lg:col-span-7 p-6 lg:p-10 xl:p-12 flex flex-col justify-center bg-surface">
          <HeroReplayCard
            replay={heroReplay}
            data360={hero360}
            lag0ToLag1Ratio={lag0ToLag1Ratio}
            totalReplayCount={totalReplayCount}
          />
        </div>
      </section>

      {/* 2. ASYMMETRIC KEY FINDINGS EDITORIAL LEDGER */}
      <section className="grid grid-cols-12 border-b border-rule-structural bg-surface px-6 lg:px-10 xl:px-12 py-8 gap-8">
        <div className="col-span-12 lg:col-span-3 flex flex-col gap-2">
          <span className="mono-xs uppercase tracking-widest text-muted-ink">
            01 · KEY FINDINGS
          </span>
          <p className="text-sm leading-5 text-muted-ink">
            Summary readouts from 5-fold match-grouped cross-validation on{" "}
            <span className="tabular-nums">{formatInt(counts.wc22Events)}</span> World Cup 2022
            events (<span className="tabular-nums">{formatInt(counts.wc22DangerSamples)}</span>{" "}
            eligible Danger-10s samples).
          </p>
        </div>

        <div className="col-span-12 lg:col-span-9 divide-y divide-rule-hairline border-t border-b border-rule-hairline">
          <div className="py-4 grid grid-cols-12 items-center gap-4">
            <span className="col-span-12 sm:col-span-4 mono-xs uppercase text-muted-ink">
              DANGER-10S BEST PR-AUC
            </span>
            <span className="col-span-12 sm:col-span-3 font-mono text-2xl font-semibold text-sequence-cobalt tabular-nums">
              {formatFixed(tfEnsRaw.pr_auc.point_estimate, 4)}
            </span>
            <div className="col-span-12 sm:col-span-5 flex flex-col gap-0.5">
              <span className="text-sm text-on-surface">5-seed Transformer ensemble (raw OOF)</span>
              <span className="mono-xs text-muted-ink tabular-nums">
                vs XGBoost {formatFixed(xgbRaw.pr_auc.point_estimate, 4)} · Spatial k=1{" "}
                {formatFixed(spatialRaw.pr_auc.point_estimate, 4)}
              </span>
            </div>
          </div>

          <div className="py-4 grid grid-cols-12 items-center gap-4">
            <span className="col-span-12 sm:col-span-4 mono-xs uppercase text-muted-ink">
              NEXT-ACTION MACRO-F1
            </span>
            <span className="col-span-12 sm:col-span-3 font-mono text-2xl font-semibold text-pitch-emerald tabular-nums">
              {formatFixed(tfNaSeedMean.mean, 4)}
            </span>
            <div className="col-span-12 sm:col-span-5 flex flex-col gap-0.5">
              <span className="text-sm text-on-surface">Causal Transformer (5-seed mean)</span>
              <span className="mono-xs text-muted-ink tabular-nums">
                Beats XGBoost ({formatFixed(xgbNa.point_estimate, 4)}) on Shot and Turnover classes
              </span>
            </div>
          </div>

          <div className="py-4 grid grid-cols-12 items-center gap-4">
            <span className="col-span-12 sm:col-span-4 mono-xs uppercase text-muted-ink">
              CALIBRATION (ECE 10-BIN)
            </span>
            <span className="col-span-12 sm:col-span-3 font-mono text-2xl font-semibold text-on-surface tabular-nums">
              {formatFixed(tfEnsPlatt.ece.point_estimate, 4)}
            </span>
            <div className="col-span-12 sm:col-span-5 flex flex-col gap-0.5">
              <span className="text-sm text-on-surface">Platt scaling (5-seed Transformer)</span>
              <span className="mono-xs text-muted-ink tabular-nums">
                Outperforms Isotonic on single-seed OOF PR-AUC and ECE
              </span>
            </div>
          </div>

          <div className="py-4 grid grid-cols-12 items-center gap-4">
            <span className="col-span-12 sm:col-span-4 mono-xs uppercase text-muted-ink">
              ATTENTION VS OCCLUSION
            </span>
            <span className="col-span-12 sm:col-span-3 font-mono text-2xl font-semibold text-danger-red tabular-nums">
              ρ = {formatFixed(spearmanRho, 3)}
            </span>
            <div className="col-span-12 sm:col-span-5 flex flex-col gap-0.5">
              <span className="text-sm text-on-surface">
                Mean Spearman correlation (n=
                {formatInt(
                  occSummary.occlusion_vs_descriptive_attention_spearman.n_multievent_sequences,
                )}
                )
              </span>
              <span className="mono-xs text-muted-ink tabular-nums">
                Attention is descriptive only, not a causal explanation
              </span>
            </div>
          </div>
        </div>
      </section>

      {/* 3. MODEL PROGRESSION LEDGER */}
      <section className="p-6 lg:p-10 xl:p-12 flex flex-col gap-5 bg-surface">
        <div className="flex flex-wrap items-baseline justify-between gap-4">
          <h2 className="headline-lg text-on-surface">
            Model Progression · Danger-10s &amp; Next-Action (FIFA World Cup 2022, 5-Fold
            Match-Grouped CV)
          </h2>
          <span className="mono-xs text-muted-ink tabular-nums">
            B=1,000 MATCH BOOTSTRAP · RAW OOF PROBABILITIES · RANGE [{formatFixed(ciDomainMin, 3)},{" "}
            {formatFixed(ciDomainMax, 3)}]
          </span>
        </div>

        <div
          tabIndex={0}
          role="region"
          aria-label="Model progression ledger comparing all six baseline and sequence model rows"
          className="table-scroll-region border-t border-b border-rule-structural bg-surface-plot"
        >
          <table className="w-full border-collapse text-left min-w-[820px]">
            <thead>
              <tr className="border-b border-rule-structural bg-surface">
                <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink">
                  MODEL FAMILY
                </th>
                <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink">
                  WINDOW
                </th>
                <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink">
                  DANGER PR-AUC (95% CI / SEED SD)
                </th>
                <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink">
                  INLINE RANGE PLOT
                </th>
                <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink">
                  BRIER / ECE
                </th>
                <th scope="col" className="py-2.5 px-4 mono-xs uppercase text-muted-ink text-right">
                  NEXT-ACTION MACRO-F1
                </th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule-hairline">
              {progressionRows.map((row) => (
                <tr
                  key={row.id}
                  className={`${
                    row.isHighlighted ? "bg-surface" : ""
                  } hover:bg-surface transition-colors duration-100`}
                >
                  <th
                    scope="row"
                    className="py-3.5 px-4 text-sm font-normal text-on-surface whitespace-nowrap"
                  >
                    {row.label}
                  </th>
                  <td className="py-3.5 px-4 mono-md tabular-nums text-muted-ink whitespace-nowrap">
                    {row.windowLabel}
                  </td>
                  <td
                    className={`py-3.5 px-4 mono-md tabular-nums whitespace-nowrap ${
                      row.isHighlighted ? "text-sequence-cobalt font-semibold" : "text-on-surface"
                    }`}
                  >
                    {row.dangerUncertaintyKind === "seed_std" && row.dangerSeedStd !== undefined
                      ? formatMeanStd(row.dangerPrAuc, row.dangerSeedStd, 4)
                      : formatCiInterval(row.dangerPrAuc, row.dangerCiLow, row.dangerCiHigh)}
                  </td>
                  <td className="py-3.5 px-4">
                    <CiRangePlot
                      point={row.dangerPrAuc}
                      low={row.dangerCiLow}
                      high={row.dangerCiHigh}
                      domainMin={ciDomainMin}
                      domainMax={ciDomainMax}
                      color={row.accentHex}
                      highlighted={row.isHighlighted}
                      label={row.label}
                    />
                  </td>
                  <td className="py-3.5 px-4 mono-md tabular-nums text-muted-ink whitespace-nowrap">
                    {formatFixed(row.dangerBrier, 4)} / {formatFixed(row.dangerEce, 4)}
                  </td>
                  <td
                    className={`py-3.5 px-4 mono-md tabular-nums text-right whitespace-nowrap ${
                      row.isHighlighted ? "text-pitch-emerald font-semibold" : "text-on-surface"
                    }`}
                  >
                    {formatFixed(row.nextActionMacroF1, 4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-ink">
          <span>
            Note: Single-seed neural rows report 5-seed mean ± SD; ensemble and classical rows
            report 95% match-level bootstrap CIs. Platt calibration comparison is detailed on the{" "}
            <Link href="/benchmarks/" className="text-on-surface underline hover:text-pitch-emerald">
              Benchmarks &amp; Ablations
            </Link>{" "}
            page.
          </span>
        </div>
      </section>

      {/* 4. TWO-COLUMN SCIENTIFIC CALLOUT ROW (6 col / 6 col) */}
      <section className="grid grid-cols-12 border-t border-rule-structural bg-surface-plot">
        {/* Left (6 col): Sequential Threat Progression (STP) */}
        <div className="col-span-12 lg:col-span-6 p-6 lg:p-10 xl:p-12 border-b lg:border-b-0 lg:border-r border-rule-hairline flex flex-col gap-4">
          <div className="flex flex-wrap items-baseline justify-between gap-3">
            <h3 className="headline-md text-on-surface">Sequential Threat Progression (STP)</h3>
            <span className="mono-xs text-muted-ink tabular-nums">
              N = {formatInt(stpProfiles.overall.valid_same_possession_transitions)} TRANSITIONS
            </span>
          </div>
          <p className="text-sm text-muted-ink">
            Mean expected-danger delta (<span className="font-mono">STP_t = p̂_t - p̂_(t-1)</span>)
            across same-possession action types on World Cup 2022.
          </p>

          <svg
            viewBox="0 0 540 150"
            className="w-full h-auto block pt-1"
            role="img"
            aria-label={`Horizontal bar chart of Sequential Threat Progression by action type: ${stpBars
              .map((b) => `${b.action} ${formatSigned(b.meanStp, 4)}`)
              .join(", ")}`}
          >
            <line x1="116" y1="8" x2="116" y2="132" stroke="#CBD5E1" strokeWidth="1" />
            <line x1="116" y1="132" x2="524" y2="132" stroke="#E2E8F0" strokeWidth="1" />

            <g fontFamily="var(--font-jetbrains-mono), monospace" fontSize="11">
              {stpBars.map((bar, idx) => {
                const y = 12 + idx * 30;
                const barWidth = Math.max(8, (bar.meanStp / maxStpVal) * 336);
                return (
                  <g key={bar.action}>
                    <text x={106} y={y + 13} fill="#0F172A" textAnchor="end">
                      {bar.action}
                    </text>
                    <rect x={116} y={y} width={barWidth} height={18} fill={bar.color} />
                    <text
                      x={116 + barWidth + 8}
                      y={y + 13}
                      fill={idx === 0 ? "#047857" : "#0F172A"}
                      fontWeight={idx === 0 ? "600" : "400"}
                    >
                      {formatSigned(bar.meanStp, 4)}
                    </text>
                  </g>
                );
              })}
            </g>
          </svg>
        </div>

        {/* Right (6 col): Attention vs Event Occlusion by Lag */}
        <div className="col-span-12 lg:col-span-6 p-6 lg:p-10 xl:p-12 flex flex-col gap-4">
          <div className="flex flex-wrap items-baseline justify-between gap-3">
            <h3 className="headline-md text-on-surface">Attention vs Event Occlusion by Lag</h3>
            <div className="flex items-center gap-4">
              <span className="inline-flex items-center gap-1.5 mono-xs text-sequence-cobalt">
                <svg className="w-3 h-1" viewBox="0 0 12 4" aria-hidden="true">
                  <line x1="0" y1="2" x2="12" y2="2" stroke="#2563EB" strokeWidth="2" />
                </svg>
                Descriptive Attention
              </span>
              <span className="inline-flex items-center gap-1.5 mono-xs text-danger-red">
                <svg className="w-3 h-1" viewBox="0 0 12 4" aria-hidden="true">
                  <line x1="0" y1="2" x2="12" y2="2" stroke="#DC2626" strokeWidth="2" />
                </svg>
                Occlusion |Δp|
              </span>
            </div>
          </div>
          <p className="text-sm text-muted-ink">
            Descriptive attention peaks at lag 1 (
            <span className="font-mono tabular-nums">
              {formatFixed(lag1?.mean_descriptive_attention ?? 0, 3)}
            </span>
            ) while event occlusion peaks sharply at lag 0 (
            <span className="font-mono tabular-nums">
              {formatFixed(lag0?.mean_abs_delta_p ?? 0, 4)}
            </span>
            , Spearman ρ ={" "}
            <span className="font-mono tabular-nums">{formatFixed(spearmanRho, 3)}</span>).
            Attention is descriptive, not causal.
          </p>

          <svg
            viewBox="0 0 540 150"
            className="w-full h-auto block pt-1"
            role="img"
            aria-label={`Dual-series normalized line chart comparing descriptive attention peaking at lag 1 (${formatFixed(
              lag1?.mean_descriptive_attention ?? 0,
              3,
            )}) and event occlusion peaking at lag 0 (${formatFixed(lag0?.mean_abs_delta_p ?? 0, 4)})`}
          >
            <line x1="40" y1={lagChartBottom} x2="508" y2={lagChartBottom} stroke="#CBD5E1" strokeWidth="1" />
            <line
              x1="40"
              y1={(lagChartTop + lagChartBottom) / 2}
              x2="508"
              y2={(lagChartTop + lagChartBottom) / 2}
              stroke="#E2E8F0"
              strokeWidth="1"
              strokeDasharray="2 2"
            />
            <line
              x1="40"
              y1={lagChartTop}
              x2="508"
              y2={lagChartTop}
              stroke="#E2E8F0"
              strokeWidth="1"
              strokeDasharray="2 2"
            />

            <g
              fontFamily="var(--font-jetbrains-mono), monospace"
              fontSize="10"
              fill="#475569"
              textAnchor="middle"
            >
              {lagPts.map((pt) => (
                <text
                  key={`lag-label-${pt.lag_from_current}`}
                  x={pt.x}
                  y={136}
                  fill={pt.lag_from_current === 0 ? "#0F172A" : "#475569"}
                  fontWeight={pt.lag_from_current === 0 ? "600" : "400"}
                >
                  {pt.lag_from_current === 7 ? "lag 7" : String(pt.lag_from_current)}
                </text>
              ))}
            </g>

            {/* Attention series */}
            <polyline
              fill="none"
              stroke="#2563EB"
              strokeWidth="2"
              points={lagPts.map((p) => `${p.x},${p.yAttn}`).join(" ")}
            />
            {lagPts.map((p) => (
              <circle
                key={`attn-${p.lag_from_current}`}
                cx={p.x}
                cy={p.yAttn}
                r={p.lag_from_current === 1 ? 4 : 2.5}
                fill="#2563EB"
              />
            ))}
            {(() => {
              const p1 = lagPts.find((p) => p.lag_from_current === 1);
              if (!p1) return null;
              return (
                <text
                  x={p1.x - 10}
                  y={15}
                  fill="#2563EB"
                  fontFamily="var(--font-jetbrains-mono), monospace"
                  fontSize="10"
                  fontWeight="600"
                  textAnchor="end"
                >
                  {formatFixed(p1.mean_descriptive_attention, 3)} (lag 1)
                </text>
              );
            })()}

            {/* Occlusion series */}
            <polyline
              fill="none"
              stroke="#DC2626"
              strokeWidth="2"
              points={lagPts.map((p) => `${p.x},${p.yOcc}`).join(" ")}
            />
            {lagPts.map((p) => (
              <circle
                key={`occ-${p.lag_from_current}`}
                cx={p.x}
                cy={p.yOcc}
                r={p.lag_from_current === 0 ? 4 : 2.5}
                fill="#DC2626"
              />
            ))}
            {(() => {
              const p0 = lagPts.find((p) => p.lag_from_current === 0);
              if (!p0) return null;
              return (
                <text
                  x={p0.x + 8}
                  y={15}
                  fill="#DC2626"
                  fontFamily="var(--font-jetbrains-mono), monospace"
                  fontSize="10"
                  fontWeight="600"
                  textAnchor="end"
                >
                  {formatFixed(p0.mean_abs_delta_p, 4)}
                </text>
              );
            })()}
          </svg>
        </div>
      </section>
    </>
  );
}
