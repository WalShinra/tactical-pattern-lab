import fs from "node:fs";
import path from "node:path";
import type {
  AblationsSummary,
  CalibrationCurvesMap,
  CalibrationMethod,
  CuratedReplay,
  CuratedReplays360File,
  Euro2024Audit,
  EuroDangerSequenceCalBlock,
  EuroDangerTabularCalBlock,
  ModelProgressionRow,
  Phase1Summary,
  Phase2Summary,
  Phase3Summary,
  PhaseManifest,
  PretrainingAudit,
  Replay360Data,
  ReplayIndexItem,
  ShapFeatureEntry,
  SiteGlobalCounts,
  StpTeamProfilesFile,
} from "./types";

function resolveDataFile(relativePath: string): string {
  const candidates = [
    path.join(process.cwd(), "public", "data", relativePath),
    path.join(process.cwd(), "web", "public", "data", relativePath),
    path.join(process.cwd(), "..", "results", relativePath),
    path.join(process.cwd(), "results", relativePath),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  throw new Error(
    `Pre-computed artifact not found for "${relativePath}". Checked: ${candidates.join(", ")}`,
  );
}

function readJsonArtifact<T>(relativePath: string): T {
  const filePath = resolveDataFile(relativePath);
  const raw = fs.readFileSync(filePath, "utf-8");
  return JSON.parse(raw) as T;
}

export function loadPhase1Summary(): Phase1Summary {
  return readJsonArtifact<Phase1Summary>("phase1/phase1_summary.json");
}

export function loadPretrainingAudit(): PretrainingAudit {
  return readJsonArtifact<PretrainingAudit>("phase1/pretraining_audit.json");
}

export function loadPhase1CalibrationCurves(): CalibrationCurvesMap {
  return readJsonArtifact<CalibrationCurvesMap>("phase1/danger_10s_calibration_curves.json");
}

export function loadShapImportance(): ShapFeatureEntry[] {
  return readJsonArtifact<ShapFeatureEntry[]>("phase1/shap_importance_danger_10s.json");
}

export function loadPhase1Manifest(): PhaseManifest {
  return readJsonArtifact<PhaseManifest>("phase1/experiment_manifest.json");
}

export function loadPhase2Summary(): Phase2Summary {
  return readJsonArtifact<Phase2Summary>("phase2/phase2_summary.json");
}

export function loadAblationsSummary(): AblationsSummary {
  return readJsonArtifact<AblationsSummary>("phase2/ablations_summary.json");
}

export function loadWc22StpProfiles(): StpTeamProfilesFile {
  return readJsonArtifact<StpTeamProfilesFile>("phase2/stp_team_profiles.json");
}

export function loadWc22CuratedReplays(): CuratedReplay[] {
  return readJsonArtifact<CuratedReplay[]>("phase2/curated_replays.json");
}

export function loadWc22CuratedReplays360(): CuratedReplays360File {
  return readJsonArtifact<CuratedReplays360File>("phase2/curated_replays_360.json");
}

export function loadPhase2Manifest(): PhaseManifest {
  return readJsonArtifact<PhaseManifest>("phase2/phase2_manifest.json");
}

export function loadPhase3Summary(): Phase3Summary {
  return readJsonArtifact<Phase3Summary>("phase3/phase3_summary.json");
}

export function loadEuro2024Audit(): Euro2024Audit {
  return readJsonArtifact<Euro2024Audit>("phase3/euro2024_audit.json");
}

export function loadEuro2024StpProfiles(): StpTeamProfilesFile {
  return readJsonArtifact<StpTeamProfilesFile>("phase3/euro2024_stp_team_profiles.json");
}

export function loadEuro2024CuratedReplays(): CuratedReplay[] {
  return readJsonArtifact<CuratedReplay[]>("phase3/euro2024_curated_replays.json");
}

export function loadEuro2024CuratedReplays360(): CuratedReplays360File {
  return readJsonArtifact<CuratedReplays360File>("phase3/euro2024_curated_replays_360.json");
}

export function sliceReplay360Data(
  replay: CuratedReplay,
  source: CuratedReplays360File,
): Replay360Data {
  const frames: Replay360Data["frames"] = {};
  const players: Record<string, string | null> = {};
  const matchId = replay.match.match_id;
  for (const ev of replay.events) {
    const key = `${matchId}:${ev.event_index}`;
    frames[key] = source.frames[key] ?? null;
    players[key] = source.players[key] ?? null;
  }
  return { frames, players };
}

export function loadPhase3Manifest(): PhaseManifest {
  return readJsonArtifact<PhaseManifest>("phase3/phase3_manifest.json");
}

export function getSiteGlobalCounts(): SiteGlobalCounts {
  const wcAudit = loadPretrainingAudit();
  const phase1 = loadPhase1Summary();
  const euroAudit = loadEuro2024Audit();

  return {
    wc22Matches: wcAudit.match_count,
    wc22Events: wcAudit.total_events,
    wc22DangerSamples: phase1.labeling.danger_distribution.total,
    wc22NextActionSamples: phase1.labeling.next_action_distribution.total,
    euro24Matches: euroAudit.match_count,
    euro24Events: euroAudit.total_events,
    euro24DangerSamples: euroAudit.labeling.danger_distribution.total,
    euro24NextActionSamples: euroAudit.labeling.next_action_distribution.total,
  };
}

/**
 * Selects a compact attacking-half Qatar 2022 curated sequence that ends in danger and a shot,
 * preferring the World Cup Final sequence (#3 Argentina vs France, possession 221) where every
 * event stays in the attacking half (x >= 60) and demonstrates occlusion vs attention divergence.
 */
export function selectHeroReplay(replays: CuratedReplay[]): CuratedReplay {
  const preferred = replays.find(
    (r) =>
      r.ended_in_danger &&
      r.total_events >= 8 &&
      r.total_events <= 14 &&
      r.events.some((e) => e.event_type === "Shot") &&
      r.events.every((e) => e.x === null || e.x >= 58),
  );
  if (preferred) return preferred;
  const fallback = replays.find((r) => r.ended_in_danger && r.eligible_events >= 5);
  if (fallback) return fallback;
  if (replays.length === 0) {
    throw new Error("Curated replays array is empty.");
  }
  return replays[0];
}

export function buildReplayIndex(
  wc22Replays: CuratedReplay[],
  euro24Replays: CuratedReplay[],
): ReplayIndexItem[] {
  const toIndex = (
    replays: CuratedReplay[],
    competition: "wc2022" | "euro2024",
  ): ReplayIndexItem[] =>
    replays.map((r) => ({
      competition,
      replay_id: r.replay_id,
      match_label: `${r.match.home_team} vs ${r.match.away_team}`,
      stage_name: r.match.stage_name,
      score_label: `${r.match.home_score}-${r.match.away_score}`,
      possession: r.possession,
      possession_team_name: r.possession_team_name,
      play_pattern: r.play_pattern,
      total_events: r.total_events,
      eligible_events: r.eligible_events,
      ended_in_danger: r.ended_in_danger,
      peak_danger_prob: r.peak_danger_prob,
      max_stp_delta: r.max_stp_delta,
      has_shot: r.events.some((e) => e.event_type === "Shot"),
    }));

  return [...toIndex(wc22Replays, "wc2022"), ...toIndex(euro24Replays, "euro2024")];
}

/**
 * Builds the 6-row Model Progression Ledger dynamically from Phase 1 and Phase 2 summaries.
 * Calibration method applies consistently across every metric in a row so PR-AUC, Brier, and ECE
 * always come from the exact same probability predictions.
 */
export function buildModelProgressionRows(
  phase1: Phase1Summary,
  phase2: Phase2Summary,
  calibration: CalibrationMethod = "raw",
): ModelProgressionRow[] {
  const spatialD = phase1.danger_10s.bootstrap_ci.last_state_spatial[calibration];
  const spatialNa = phase1.next_action.bootstrap_ci.last_state_spatial;

  const logD = phase1.danger_10s.bootstrap_ci.logistic_k8[calibration];
  const logNa = phase1.next_action.bootstrap_ci.logistic_k8;

  const xgbD = phase1.danger_10s.bootstrap_ci.xgboost_k8[calibration];
  const xgbNa = phase1.next_action.bootstrap_ci.xgboost_k8;

  const cnnD = phase2.danger_10s.models.temporal_cnn_1d;
  const cnnNa = phase2.next_action.models.temporal_cnn_1d;

  const tfD = phase2.danger_10s.models.small_causal_transformer;
  const tfNa = phase2.next_action.models.small_causal_transformer;

  const cnnMean = cnnD.seed_mean_std[calibration];
  const tfMean = tfD.seed_mean_std[calibration];
  const tfEns = tfD.seed_ensemble_bootstrap_ci[calibration];

  return [
    {
      id: "last_state_spatial",
      label: "Last-State Spatial Baseline",
      windowLabel: "k=1",
      accentHex: "#475569",
      isHighlighted: false,
      dangerPrAuc: spatialD.pr_auc.point_estimate,
      dangerCiLow: spatialD.pr_auc.ci_95_low,
      dangerCiHigh: spatialD.pr_auc.ci_95_high,
      dangerUncertaintyKind: "ci95",
      dangerRocAuc: spatialD.roc_auc.point_estimate,
      dangerBrier: spatialD.brier_score.point_estimate,
      dangerEce: spatialD.ece.point_estimate,
      dangerF1: spatialD.f1.point_estimate,
      calibrationUsed: calibration,
      nextActionMacroF1: spatialNa.macro_f1.point_estimate,
      nextActionMacroF1CiLow: spatialNa.macro_f1.ci_95_low,
      nextActionMacroF1CiHigh: spatialNa.macro_f1.ci_95_high,
      nextActionAccuracy: spatialNa.accuracy.point_estimate,
      nextActionLogLoss: spatialNa.log_loss.point_estimate,
    },
    {
      id: "logistic_k8",
      label: "Logistic Regression",
      windowLabel: "k=8",
      accentHex: "#0F172A",
      isHighlighted: false,
      dangerPrAuc: logD.pr_auc.point_estimate,
      dangerCiLow: logD.pr_auc.ci_95_low,
      dangerCiHigh: logD.pr_auc.ci_95_high,
      dangerUncertaintyKind: "ci95",
      dangerRocAuc: logD.roc_auc.point_estimate,
      dangerBrier: logD.brier_score.point_estimate,
      dangerEce: logD.ece.point_estimate,
      dangerF1: logD.f1.point_estimate,
      calibrationUsed: calibration,
      nextActionMacroF1: logNa.macro_f1.point_estimate,
      nextActionMacroF1CiLow: logNa.macro_f1.ci_95_low,
      nextActionMacroF1CiHigh: logNa.macro_f1.ci_95_high,
      nextActionAccuracy: logNa.accuracy.point_estimate,
      nextActionLogLoss: logNa.log_loss.point_estimate,
    },
    {
      id: "temporal_cnn_1d_mean",
      label: "Temporal CNN 1D (5-seed mean)",
      windowLabel: "k=8",
      accentHex: "#2563EB",
      isHighlighted: false,
      dangerPrAuc: cnnMean.pr_auc.mean,
      dangerCiLow: cnnMean.pr_auc.mean - cnnMean.pr_auc.std,
      dangerCiHigh: cnnMean.pr_auc.mean + cnnMean.pr_auc.std,
      dangerUncertaintyKind: "seed_std",
      dangerSeedStd: cnnMean.pr_auc.std,
      dangerRocAuc: cnnMean.roc_auc.mean,
      dangerBrier: cnnMean.brier_score.mean,
      dangerEce: cnnMean.ece.mean,
      dangerF1: cnnMean.f1.mean,
      calibrationUsed: calibration,
      nextActionMacroF1: cnnNa.seed_mean_std.macro_f1.mean,
      nextActionMacroF1CiLow: cnnNa.primary_seed_bootstrap_ci.macro_f1.ci_95_low,
      nextActionMacroF1CiHigh: cnnNa.primary_seed_bootstrap_ci.macro_f1.ci_95_high,
      nextActionAccuracy: cnnNa.seed_mean_std.accuracy.mean,
      nextActionLogLoss: cnnNa.seed_mean_std.log_loss.mean,
    },
    {
      id: "small_causal_transformer_mean",
      label: "Small Causal Transformer (5-seed mean)",
      windowLabel: "k=8",
      accentHex: "#2563EB",
      isHighlighted: false,
      dangerPrAuc: tfMean.pr_auc.mean,
      dangerCiLow: tfMean.pr_auc.mean - tfMean.pr_auc.std,
      dangerCiHigh: tfMean.pr_auc.mean + tfMean.pr_auc.std,
      dangerUncertaintyKind: "seed_std",
      dangerSeedStd: tfMean.pr_auc.std,
      dangerRocAuc: tfMean.roc_auc.mean,
      dangerBrier: tfMean.brier_score.mean,
      dangerEce: tfMean.ece.mean,
      dangerF1: tfMean.f1.mean,
      calibrationUsed: calibration,
      nextActionMacroF1: tfNa.seed_mean_std.macro_f1.mean,
      nextActionMacroF1CiLow: tfNa.primary_seed_bootstrap_ci.macro_f1.ci_95_low,
      nextActionMacroF1CiHigh: tfNa.primary_seed_bootstrap_ci.macro_f1.ci_95_high,
      nextActionAccuracy: tfNa.seed_mean_std.accuracy.mean,
      nextActionLogLoss: tfNa.seed_mean_std.log_loss.mean,
    },
    {
      id: "xgboost_k8",
      label: "XGBoost (tabular window)",
      windowLabel: "k=8",
      accentHex: "#D97706",
      isHighlighted: false,
      dangerPrAuc: xgbD.pr_auc.point_estimate,
      dangerCiLow: xgbD.pr_auc.ci_95_low,
      dangerCiHigh: xgbD.pr_auc.ci_95_high,
      dangerUncertaintyKind: "ci95",
      dangerRocAuc: xgbD.roc_auc.point_estimate,
      dangerBrier: xgbD.brier_score.point_estimate,
      dangerEce: xgbD.ece.point_estimate,
      dangerF1: xgbD.f1.point_estimate,
      calibrationUsed: calibration,
      nextActionMacroF1: xgbNa.macro_f1.point_estimate,
      nextActionMacroF1CiLow: xgbNa.macro_f1.ci_95_low,
      nextActionMacroF1CiHigh: xgbNa.macro_f1.ci_95_high,
      nextActionAccuracy: xgbNa.accuracy.point_estimate,
      nextActionLogLoss: xgbNa.log_loss.point_estimate,
    },
    {
      id: "small_causal_transformer_ensemble",
      label: "Transformer (5-seed ensemble)",
      windowLabel: "k=8",
      accentHex: "#2563EB",
      isHighlighted: true,
      dangerPrAuc: tfEns.pr_auc.point_estimate,
      dangerCiLow: tfEns.pr_auc.ci_95_low,
      dangerCiHigh: tfEns.pr_auc.ci_95_high,
      dangerUncertaintyKind: "ci95",
      dangerRocAuc: tfEns.roc_auc.point_estimate,
      dangerBrier: tfEns.brier_score.point_estimate,
      dangerEce: tfEns.ece.point_estimate,
      dangerF1: tfEns.f1.point_estimate,
      calibrationUsed: calibration,
      nextActionMacroF1: tfNa.seed_ensemble_bootstrap_ci.macro_f1.point_estimate,
      nextActionMacroF1CiLow: tfNa.seed_ensemble_bootstrap_ci.macro_f1.ci_95_low,
      nextActionMacroF1CiHigh: tfNa.seed_ensemble_bootstrap_ci.macro_f1.ci_95_high,
      nextActionAccuracy: tfNa.seed_ensemble_bootstrap_ci.accuracy.point_estimate,
      nextActionLogLoss: tfNa.seed_ensemble_bootstrap_ci.log_loss.point_estimate,
    },
  ];
}

export function isEuroSequenceCalBlock(
  block: EuroDangerTabularCalBlock | EuroDangerSequenceCalBlock,
): block is EuroDangerSequenceCalBlock {
  return "ensemble_metrics" in block;
}
