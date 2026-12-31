import { formatInt } from "@/lib/format";

interface SiteFooterProps {
  wc22Events: number;
  euro24Events: number;
}

export function SiteFooter({ wc22Events, euro24Events }: SiteFooterProps) {
  return (
    <footer className="w-full border-t border-rule-structural bg-surface px-6 xl:px-8 py-6 flex flex-wrap items-center justify-between gap-4">
      <span className="mono-xs text-muted-ink tabular-nums">
        TACTICALPATTERNLAB v1.1.0 · Static Observatory of Pre-Computed Experiments · StatsBomb Open
        Data &amp; 360 · Match-Level Bootstrap (B=1,000)
      </span>
      <span className="mono-xs text-muted-ink tabular-nums">
        {formatInt(wc22Events)} WC22 EVENTS · {formatInt(euro24Events)} EURO24 EVENTS
      </span>
    </footer>
  );
}
