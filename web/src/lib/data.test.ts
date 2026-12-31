import { describe, expect, it } from "vitest";
import {
  buildModelProgressionRows,
  buildReplayIndex,
  getSiteGlobalCounts,
  isEuroSequenceCalBlock,
  loadAblationsSummary,
  loadEuro2024Audit,
  loadEuro2024CuratedReplays,
  loadEuro2024StpProfiles,
  loadPhase1CalibrationCurves,
  loadPhase1Manifest,
  loadPhase1Summary,
  loadPhase2Manifest,
  loadPhase2Summary,
  loadPhase3Manifest,
  loadPhase3Summary,
  loadPretrainingAudit,
  loadShapImportance,
  loadWc22CuratedReplays,
  loadWc22StpProfiles,
  selectHeroReplay,
} from "./data";
import {
  formatCiInterval,
  formatFixed,
  formatInt,
  formatMeanStd,
  formatPercent,
  formatSigned,
  shortHash,
} from "./format";

function assertNoBadStrings(values: string[]) {
  for (const s of values) {
    expect(s).not.toContain("NaN");
    expect(s).not.toContain("undefined");
    expect(s).not.toContain("Infinity");
  }
}

describe("Data loaders and real pre-computed artifacts", () => {
  it("loads global match and event counts accurately from Phase 1 and Phase 3 audits", () => {
    const counts = getSiteGlobalCounts();
    expect(counts.wc22Matches).toBe(64);
    expect(counts.wc22Events).toBeGreaterThan(200_000);
    expect(counts.euro24Matches).toBe(51);
    expect(counts.euro24Events).toBeGreaterThan(150_000);
    expect(counts.wc22DangerSamples).toBeGreaterThan(100_000);
    expect(counts.euro24DangerSamples).toBeGreaterThan(100_000);

    assertNoBadStrings([
      formatInt(counts.wc22Matches),
      formatInt(counts.wc22Events),
      formatInt(counts.euro24Matches),
      formatInt(counts.euro24Events),
    ]);
  });

  it("builds all 6 model progression rows across raw, platt, and isotonic calibrations without NaN", () => {
    const p1 = loadPhase1Summary();
    const p2 = loadPhase2Summary();

    for (const cal of ["raw", "platt", "isotonic"] as const) {
      const rows = buildModelProgressionRows(p1, p2, cal);
      expect(rows).toHaveLength(6);
      for (const row of rows) {
        expect(Number.isFinite(row.dangerPrAuc)).toBe(true);
        expect(Number.isFinite(row.dangerCiLow)).toBe(true);
        expect(Number.isFinite(row.dangerCiHigh)).toBe(true);
        expect(row.dangerCiLow).toBeLessThanOrEqual(row.dangerPrAuc);
        expect(row.dangerCiHigh).toBeGreaterThanOrEqual(row.dangerPrAuc);
        expect(Number.isFinite(row.dangerBrier)).toBe(true);
        expect(Number.isFinite(row.dangerEce)).toBe(true);
        expect(Number.isFinite(row.nextActionMacroF1)).toBe(true);

        assertNoBadStrings([
          formatCiInterval(row.dangerPrAuc, row.dangerCiLow, row.dangerCiHigh),
          formatFixed(row.dangerBrier, 4),
          formatFixed(row.dangerEce, 4),
          formatFixed(row.nextActionMacroF1, 4),
        ]);
      }
    }
  });

  it("selects a valid real Qatar 2022 hero replay with coordinates, probabilities, and occlusion", () => {
    const wcReplays = loadWc22CuratedReplays();
    const euroReplays = loadEuro2024CuratedReplays();
    expect(wcReplays.length).toBe(20);
    expect(euroReplays.length).toBe(10);

    const hero = selectHeroReplay(wcReplays);
    expect(hero.events.length).toBeGreaterThanOrEqual(6);
    const eligible = hero.events.filter(
      (e) => e.is_eligible_danger_event && e.calibrated_danger_prob !== null,
    );
    expect(eligible.length).toBeGreaterThanOrEqual(4);
    const lastEligible = eligible[eligible.length - 1];
    expect(lastEligible.occlusion_attributions?.length).toBeGreaterThan(0);

    const index = buildReplayIndex(wcReplays, euroReplays);
    expect(index).toHaveLength(30);
  });

  it("loads calibration curves, ablations, SHAP top-15, and STP team profiles cleanly", () => {
    const cal1 = loadPhase1CalibrationCurves();
    const p2 = loadPhase2Summary();
    expect(cal1.xgboost_k8.platt.length).toBeGreaterThan(0);
    expect(p2.danger_10s.calibration_curves.small_causal_transformer.platt.length).toBeGreaterThan(
      0,
    );

    const ablations = loadAblationsSummary();
    expect(Object.keys(ablations.deltas_vs_full).sort()).toEqual([
      "k1_no_history",
      "no_pressure",
      "no_spatial",
      "no_tempo_score",
    ]);

    const shap = loadShapImportance();
    expect(shap.length).toBeGreaterThanOrEqual(15);
    expect(shap[0].mean_abs_shap).toBeGreaterThan(0);

    const wcStp = loadWc22StpProfiles();
    const euroStp = loadEuro2024StpProfiles();
    expect(wcStp.team_profiles.length).toBe(32);
    expect(euroStp.team_profiles.length).toBe(24);
  });

  it("loads Phase 3 LTO, Euro 2024 transfer, stratified breakdown, and SHA-256 manifests", () => {
    const p3 = loadPhase3Summary();
    expect(p3.leave_teams_out_wc2022.groups).toHaveLength(4);
    expect(Object.keys(p3.leave_teams_out_wc2022.danger_10s.models)).toHaveLength(5);

    const tfEuro = p3.external_transfer_euro2024.danger_10s.models.small_causal_transformer
      .calibrations.platt;
    expect(isEuroSequenceCalBlock(tfEuro)).toBe(true);
    if (isEuroSequenceCalBlock(tfEuro)) {
      expect(Number.isFinite(tfEuro.ensemble_metrics.pr_auc)).toBe(true);
      expect(tfEuro.ensemble_reliability_curve.length).toBeGreaterThan(0);
    }

    const strata = p3.external_transfer_euro2024.stratified_breakdown.strata;
    expect(strata.in_wc2022.team_count).toBe(12);
    expect(strata.absent_from_wc2022.team_count).toBe(12);

    const m1 = loadPhase1Manifest();
    const m2 = loadPhase2Manifest();
    const m3 = loadPhase3Manifest();
    const a1 = loadPretrainingAudit();
    const a3 = loadEuro2024Audit();

    assertNoBadStrings([
      shortHash(m1.git_commit),
      shortHash(m2.git_commit),
      shortHash(m3.git_commit),
      shortHash(a1.matches_file_sha256),
      shortHash(a3.matches_file_sha256),
    ]);

    expect(a3.out_of_bounds_events).toHaveLength(a3.total_out_of_bounds_coordinates);
    const oob = a3.out_of_bounds_events?.[0];
    expect(oob?.match_id).toBe(3938638);
    expect(oob?.raw_x).toBe(120.1);
    expect(oob?.raw_y).toBe(0.8);
    expect(oob?.silent_clipping_applied).toBe(false);
    expect(oob?.enters_danger_10s_eligible_set).toBe(false);
    expect(oob?.enters_next_action_eligible_set).toBe(false);
  });
});

describe("Metric formatting guards", () => {
  it("formats fixed, signed, percent, CI, and mean/std strings deterministically", () => {
    expect(formatFixed(0.28384, 4)).toBe("0.2838");
    expect(formatSigned(0.0281, 4)).toBe("+0.0281");
    expect(formatSigned(-0.1394, 4)).toBe("-0.1394");
    expect(formatPercent(0.073886, 2)).toBe("7.39%");
    expect(formatCiInterval(0.2838, 0.2651, 0.3049)).toBe("0.2838 [0.265, 0.305]");
    expect(formatMeanStd(0.2773, 0.0025)).toBe("0.2773 ± 0.0025");
  });

  it("throws instead of emitting NaN or Infinity", () => {
    expect(() => formatFixed(Number.NaN)).toThrow();
    expect(() => formatSigned(Number.POSITIVE_INFINITY)).toThrow();
  });
});
