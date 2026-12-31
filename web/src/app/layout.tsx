import "@fontsource/space-grotesk/500.css";
import "@fontsource/space-grotesk/600.css";
import "@fontsource/inter/400.css";
import "@fontsource/inter/500.css";
import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/500.css";
import "@fontsource/jetbrains-mono/600.css";
import "./globals.css";

import type { Metadata } from "next";
import { Masthead } from "@/components/Masthead";
import { SiteFooter } from "@/components/SiteFooter";
import { getSiteGlobalCounts } from "@/lib/data";

export const metadata: Metadata = {
  title: {
    default: "TacticalPatternLab | Applied ML & Football Sequence Modeling Observatory",
    template: "%s | TacticalPatternLab",
  },
  description:
    "Static research observatory of pre-computed football sequence modeling experiments on official StatsBomb Open Data (FIFA World Cup 2022 and UEFA Euro 2024).",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  const counts = getSiteGlobalCounts();

  return (
    <html lang="en">
      <body className="bg-surface text-on-surface antialiased">
        <a href="#main-content" className="skip-link">
          Skip to main content
        </a>
        <div className="min-h-screen w-full max-w-[1440px] mx-auto bg-surface border-x border-rule-hairline flex flex-col">
          <Masthead
            wc22Matches={counts.wc22Matches}
            euro24Matches={counts.euro24Matches}
          />
          <main id="main-content" tabIndex={-1} className="flex-1 flex flex-col focus:outline-none">
            {children}
          </main>
          <SiteFooter
            wc22Events={counts.wc22Events}
            euro24Events={counts.euro24Events}
          />
        </div>
      </body>
    </html>
  );
}
