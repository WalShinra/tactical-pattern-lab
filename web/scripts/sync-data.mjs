import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const webRoot = path.resolve(__dirname, "..");
const repoRoot = path.resolve(webRoot, "..");
const sourceResultsDir = path.join(repoRoot, "results");
const targetDataDir = path.join(webRoot, "public", "data");

const REQUIRED_FILES = [
  "phase1/phase1_summary.json",
  "phase1/pretraining_audit.json",
  "phase1/labeling_audit.json",
  "phase1/danger_10s_calibration_curves.json",
  "phase1/danger_10s_bootstrap_ci.json",
  "phase1/next_action_bootstrap_ci.json",
  "phase1/shap_importance_danger_10s.json",
  "phase1/experiment_manifest.json",
  "phase2/phase2_summary.json",
  "phase2/ablations_summary.json",
  "phase2/stp_team_profiles.json",
  "phase2/curated_replays.json",
  "phase2/curated_replays_360.json",
  "phase2/phase2_manifest.json",
  "phase3/phase3_summary.json",
  "phase3/euro2024_audit.json",
  "phase3/euro2024_stp_team_profiles.json",
  "phase3/euro2024_curated_replays.json",
  "phase3/euro2024_curated_replays_360.json",
  "phase3/phase3_manifest.json",
];

function summarize360Coverage(relPath) {
  const fullPath = path.join(sourceResultsDir, relPath);
  const parsed = JSON.parse(fs.readFileSync(fullPath, "utf-8"));
  const frames = parsed?.frames ?? {};
  const total = Object.keys(frames).length;
  const matched = Object.values(frames).filter((v) => v !== null).length;
  const pct = total > 0 ? ((matched / total) * 100).toFixed(1) : "0.0";
  return `${parsed?.dataset ?? relPath}: ${matched}/${total} events (${pct}%)`;
}

function main() {
  if (!fs.existsSync(sourceResultsDir)) {
    throw new Error(
      `Source results directory not found at ${sourceResultsDir}. Ensure results/phase1, phase2, and phase3 are present.`,
    );
  }

  let copiedCount = 0;
  for (const relPath of REQUIRED_FILES) {
    const src = path.join(sourceResultsDir, relPath);
    const dst = path.join(targetDataDir, relPath);
    if (!fs.existsSync(src)) {
      throw new Error(`Missing required pre-computed artifact: ${src}`);
    }
    fs.mkdirSync(path.dirname(dst), { recursive: true });
    fs.copyFileSync(src, dst);
    copiedCount += 1;
  }

  const wc360 = summarize360Coverage("phase2/curated_replays_360.json");
  const euro360 = summarize360Coverage("phase3/euro2024_curated_replays_360.json");

  console.log(
    `[sync-data] Synced ${copiedCount} real pre-computed artifacts from results/ to web/public/data/`,
  );
  console.log(`[sync-data] StatsBomb 360 coverage -> ${wc360} | ${euro360}`);
}

main();
