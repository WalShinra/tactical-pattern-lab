import type { Metadata } from "next";
import { GeneralizationClient } from "@/components/GeneralizationClient";
import { loadEuro2024Audit, loadPhase1Summary, loadPhase3Summary } from "@/lib/data";

export const metadata: Metadata = {
  title: "Generalization",
  description:
    "Multi-group Leave-Teams-Out validation on FIFA World Cup 2022 and zero-tuning external cross-competition transfer to UEFA Euro 2024.",
};

export default function GeneralizationPage() {
  const phase3 = loadPhase3Summary();
  const phase1 = loadPhase1Summary();
  const euroAudit = loadEuro2024Audit();

  return (
    <GeneralizationClient
      phase3={phase3}
      wc22DangerBaseRate={phase1.labeling.danger_distribution.positive_rate}
      euroAudit={euroAudit}
    />
  );
}
