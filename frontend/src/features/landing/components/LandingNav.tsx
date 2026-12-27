import { ArrowUpRight } from "lucide-react";
import { Link } from "react-router-dom";

import type { AuthMode } from "@/features/auth/AuthModal";

interface LandingNavProps {
  isAuthenticated: boolean;
  onJump: (id: string) => void;
  onOpenAuth: (mode: AuthMode) => void;
}

const NAV_LINKS = [
  { label: "Sources", id: "sources" },
  { label: "Extraction", id: "extraction" },
  { label: "Pipeline", id: "pipeline" },
  { label: "Verification", id: "verification" },
];

export function LandingNav({ isAuthenticated, onJump, onOpenAuth }: LandingNavProps) {
  return (
    <header className="fixed inset-x-0 top-0 z-40 border-b border-white/[0.06] bg-[#08080a]/72 backdrop-blur-md">
      <div className="mx-auto flex h-16 max-w-7xl items-center justify-between px-5 md:px-10">
        <button
          type="button"
          onClick={() => onJump("hero")}
          className="group inline-flex items-center gap-3 text-left focus-visible:outline-none"
        >
          <span className="flex size-7 items-center justify-center rounded-[6px] border border-[#c8b48c]/35 bg-[#121215] transition-colors group-hover:border-[#c8b48c]/70">
            <svg viewBox="0 0 24 24" className="size-4" aria-hidden>
              <path
                d="M7 18V6h5.5a4 4 0 0 1 0 8H7"
                fill="none"
                stroke="#f0ece4"
                strokeWidth="1.9"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <path
                d="M15 18h2.5"
                stroke="#c8b48c"
                strokeWidth="1.9"
                strokeLinecap="round"
              />
            </svg>
          </span>
          <span className="leading-none">
            <span className="block text-[13px] font-medium tracking-[0.02em] text-[#f0ece4]">
              Proof-Loom
            </span>
            <span className="mt-0.5 block font-mono text-[9px] uppercase tracking-[0.22em] text-[#8d877e]">
              Studio
            </span>
          </span>
        </button>

        <nav aria-label="Landing sections" className="hidden items-center gap-7 md:flex">
          {NAV_LINKS.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => onJump(item.id)}
              className="text-[12px] tracking-[0.04em] text-[#a7a197] transition-colors hover:text-[#f0ece4]"
            >
              {item.label}
            </button>
          ))}
        </nav>

        <div className="flex items-center gap-3">
          {isAuthenticated ? (
            <Link
              to="/"
              className="inline-flex items-center gap-1.5 rounded-[6px] border border-[#c8b48c]/45 bg-[#f0ece4] px-3.5 py-1.5 text-[12px] font-medium tracking-[0.01em] text-[#0c0c0f] transition-colors hover:bg-white"
            >
              Open Workspace
              <ArrowUpRight className="size-3.5" />
            </Link>
          ) : (
            <>
              <button
                type="button"
                onClick={() => onOpenAuth("login")}
                className="px-2.5 py-1.5 text-[12px] tracking-[0.02em] text-[#c7c1b7] transition-colors hover:text-[#f0ece4]"
              >
                Sign in
              </button>
              <button
                type="button"
                onClick={() => onOpenAuth("login")}
                className="inline-flex items-center gap-1.5 rounded-[6px] border border-[#f0ece4]/15 bg-[#f0ece4] px-3.5 py-1.5 text-[12px] font-medium tracking-[0.01em] text-[#0c0c0f] transition-colors hover:bg-white"
              >
                Start Research
                <ArrowUpRight className="size-3.5" />
              </button>
            </>
          )}
        </div>
      </div>
    </header>
  );
}
