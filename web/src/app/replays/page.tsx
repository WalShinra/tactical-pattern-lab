import type { Metadata } from "next";
import { ReplaysClient } from "@/components/ReplaysClient";
import {
  buildReplayIndex,
  loadEuro2024CuratedReplays,
  loadEuro2024StpProfiles,
  loadWc22CuratedReplays,
  loadWc22CuratedReplays360,
  loadWc22StpProfiles,
  selectHeroReplay,
  sliceReplay360Data,
} from "@/lib/data";

export const metadata: Metadata = {
  title: "Pitch Replay 2D",
  description:
    "Animated 60 fps 2D StatsBomb & 360 tactical pitch explorer across 20 Qatar 2022 and 10 UEFA Euro 2024 curated possessions with Danger-10s curves, STP deltas, Transformer occlusion, and HD WebM export.",
};

export default function ReplaysPage() {
  const wcReplays = loadWc22CuratedReplays();
  const wcReplays360 = loadWc22CuratedReplays360();
  const euroReplays = loadEuro2024CuratedReplays();
  const initialReplay = selectHeroReplay(wcReplays);
  const initialReplay360 = sliceReplay360Data(initialReplay, wcReplays360);
  const replayIndex = buildReplayIndex(wcReplays, euroReplays);
  const wc22Stp = loadWc22StpProfiles();
  const euro24Stp = loadEuro2024StpProfiles();

  return (
    <ReplaysClient
      initialReplay={initialReplay}
      initialReplay360={initialReplay360}
      replayIndex={replayIndex}
      wc22Stp={wc22Stp}
      euro24Stp={euro24Stp}
    />
  );
}
