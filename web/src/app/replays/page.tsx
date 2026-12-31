import type { Metadata } from "next";
import { ReplaysClient } from "@/components/ReplaysClient";
import {
  buildReplayIndex,
  loadEuro2024CuratedReplays,
  loadEuro2024StpProfiles,
  loadWc22CuratedReplays,
  loadWc22StpProfiles,
  selectHeroReplay,
} from "@/lib/data";

export const metadata: Metadata = {
  title: "Pitch Replay 2D",
  description:
    "Interactive 2D StatsBomb pitch explorer across 20 Qatar 2022 and 10 UEFA Euro 2024 curated possessions with Danger-10s curves, STP deltas, and Transformer occlusion.",
};

export default function ReplaysPage() {
  const wcReplays = loadWc22CuratedReplays();
  const euroReplays = loadEuro2024CuratedReplays();
  const initialReplay = selectHeroReplay(wcReplays);
  const replayIndex = buildReplayIndex(wcReplays, euroReplays);
  const wc22Stp = loadWc22StpProfiles();
  const euro24Stp = loadEuro2024StpProfiles();

  return (
    <ReplaysClient
      initialReplay={initialReplay}
      replayIndex={replayIndex}
      wc22Stp={wc22Stp}
      euro24Stp={euro24Stp}
    />
  );
}
