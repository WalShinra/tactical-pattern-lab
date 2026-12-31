"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";

interface MastheadProps {
  wc22Matches: number;
  euro24Matches: number;
}

const NAV_ITEMS = [
  { href: "/", label: "Overview" },
  { href: "/benchmarks/", label: "Benchmarks & Ablations" },
  { href: "/replays/", label: "Pitch Replay 2D" },
  { href: "/generalization/", label: "Generalization" },
  { href: "/methodology/", label: "Methodology" },
] as const;

const GITHUB_URL = "https://github.com/WalShinra/tactical-pattern-lab";

function normalizePath(path: string | null): string {
  if (!path || path === "/") return "/";
  return path.endsWith("/") ? path : `${path}/`;
}

export function Masthead({ wc22Matches, euro24Matches }: MastheadProps) {
  const pathname = normalizePath(usePathname());
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  return (
    <header className="w-full border-b border-rule-hairline bg-surface">
      <div className="px-4 lg:px-6 xl:px-8 py-3.5 flex items-center justify-between gap-4">
        <div className="flex items-center gap-5 xl:gap-7 min-w-0">
          <Link
            href="/"
            className="flex items-center gap-2 text-on-surface hover:text-pitch-emerald transition-colors duration-100 shrink-0 whitespace-nowrap"
          >
            <svg
              className="w-5 h-5 shrink-0"
              viewBox="0 0 20 20"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.25"
              aria-hidden="true"
            >
              <rect x="1.5" y="3.5" width="17" height="13" />
              <line x1="10" y1="3.5" x2="10" y2="16.5" />
              <rect x="1.5" y="6.5" width="3.5" height="7" />
              <rect x="15" y="6.5" width="3.5" height="7" />
              <circle cx="10" cy="10" r="2.2" />
            </svg>
            <span className="mono-md tracking-wider uppercase font-semibold">
              TACTICALPATTERNLAB
            </span>
          </Link>

          <nav aria-label="Primary" className="hidden xl:flex items-center gap-5">
            {NAV_ITEMS.map((item) => {
              const isActive = pathname === item.href;
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  aria-current={isActive ? "page" : undefined}
                  className={`py-1 border-b-2 mono-sm whitespace-nowrap transition-colors duration-100 ${
                    isActive
                      ? "border-pitch-emerald text-on-surface"
                      : "border-transparent text-muted-ink hover:text-on-surface"
                  }`}
                >
                  {item.label}
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="flex items-center gap-3 xl:gap-4 shrink-0">
          <span className="hidden sm:inline-flex items-center px-2 py-1 border border-rule-structural bg-surface-plot mono-xs text-muted-ink tabular-nums whitespace-nowrap">
            WC22 {wc22Matches} · EURO24 {euro24Matches}
          </span>
          <a
            href={GITHUB_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 mono-sm text-on-surface hover:text-pitch-emerald transition-colors duration-100 whitespace-nowrap"
          >
            <span>GitHub</span>
            <svg
              className="w-3.5 h-3.5 shrink-0"
              viewBox="0 0 16 16"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.5"
              aria-hidden="true"
            >
              <path d="M5 11L11 5M11 5H6.5M11 5V9.5" />
            </svg>
          </a>

          <button
            type="button"
            className="xl:hidden inline-flex items-center gap-1.5 px-2.5 py-1 border border-rule-structural bg-surface-plot mono-xs text-on-surface"
            aria-expanded={mobileMenuOpen}
            aria-controls="mobile-primary-nav"
            onClick={() => setMobileMenuOpen((prev) => !prev)}
          >
            <span>{mobileMenuOpen ? "Close" : "Menu"}</span>
          </button>
        </div>
      </div>

      {mobileMenuOpen && (
        <nav
          id="mobile-primary-nav"
          aria-label="Mobile Primary"
          className="xl:hidden border-t border-rule-hairline bg-surface-plot px-4 py-3 flex flex-col gap-2"
        >
          {NAV_ITEMS.map((item) => {
            const isActive = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                aria-current={isActive ? "page" : undefined}
                onClick={() => setMobileMenuOpen(false)}
                className={`py-1.5 px-2 border-l-2 mono-sm ${
                  isActive
                    ? "border-pitch-emerald text-on-surface bg-surface"
                    : "border-transparent text-muted-ink hover:text-on-surface"
                }`}
              >
                {item.label}
              </Link>
            );
          })}
          <div className="pt-2 mt-1 border-t border-rule-hairline mono-xs text-muted-ink tabular-nums sm:hidden">
            WC22 {wc22Matches} MATCHES · EURO24 {euro24Matches} MATCHES
          </div>
        </nav>
      )}
    </header>
  );
}
