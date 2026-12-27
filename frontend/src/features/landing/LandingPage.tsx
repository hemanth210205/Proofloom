import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";
import Lenis from "lenis";
import { ArrowDown, ArrowRight, CheckCircle2, FileText, ShieldAlert } from "lucide-react";
import { Component, type ReactNode, Suspense, lazy, useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";

import { AuthModal, type AuthMode } from "@/features/auth/AuthModal";
import { StaticSceneCard } from "@/features/landing/components/LandingFallback";
import { LandingNav } from "@/features/landing/components/LandingNav";
import { ScrollProgressRail } from "@/features/landing/components/ScrollProgressRail";
import {
  PIPELINE_STAGES,
  REPORT_SECTIONS,
  SCENES,
  SOURCE_ITEMS,
  VERIFICATION_CLAIMS,
} from "@/features/landing/landingData";
import { resetScrollState, scrollState } from "@/features/landing/sceneState";
import { cx } from "@/lib/cx";
import { useSession } from "@/stores/session";

if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
  gsap.registerPlugin(ScrollTrigger);
}

const ResearchUniverse = lazy(() => import("@/features/landing/components/ResearchUniverse"));

class CanvasBoundary extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}

function canUseWebGL(): boolean {
  if (typeof window === "undefined") return false;
  try {
    const canvas = document.createElement("canvas");
    return Boolean(window.WebGLRenderingContext && (canvas.getContext("webgl2") || canvas.getContext("webgl")));
  } catch {
    return false;
  }
}

export default function LandingPage({ suppressAuthModal = false }: { suppressAuthModal?: boolean }) {
  const session = useSession();
  const navigate = useNavigate();
  const isAuthenticated = Boolean(session);
  const rootRef = useRef<HTMLDivElement>(null);
  const lenisRef = useRef<Lenis | null>(null);
  const [activeScene, setActiveScene] = useState(0);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [compact, setCompact] = useState(false);
  const [webglReady, setWebglReady] = useState(false);
  const [authOpen, setAuthOpen] = useState(false);
  const [authMode, setAuthMode] = useState<AuthMode>("login");

  const openAuth = (mode: AuthMode = "login") => {
    setAuthMode(mode);
    setAuthOpen(true);
  };

  useEffect(() => {
    if (!lenisRef.current) return;
    if (authOpen || suppressAuthModal) lenisRef.current.stop();
    else lenisRef.current.start();
  }, [authOpen, suppressAuthModal]);

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      setReducedMotion(true);
      setWebglReady(false);
      return;
    }
    const mqMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
    const mqCompact = window.matchMedia("(max-width: 1023px)");
    const update = () => {
      setReducedMotion(mqMotion.matches);
      setCompact(mqCompact.matches);
    };
    update();
    setWebglReady(canUseWebGL());
    mqMotion.addEventListener("change", update);
    mqCompact.addEventListener("change", update);
    return () => {
      mqMotion.removeEventListener("change", update);
      mqCompact.removeEventListener("change", update);
    };
  }, []);

  useEffect(() => {
    resetScrollState();

    let lenis: Lenis | null = null;
    let raf: ((time: number) => void) | null = null;
    if (!reducedMotion && typeof window.matchMedia === "function") {
      lenis = new Lenis({ lerp: 0.085, smoothWheel: true });
      lenisRef.current = lenis;
      lenis.on("scroll", ScrollTrigger.update);
      raf = (time: number) => {
        lenis?.raf(time * 1000);
      };
      gsap.ticker.add(raf);
      gsap.ticker.lagSmoothing(0);
    }

    const onMove = (e: MouseEvent) => {
      scrollState.mouseX = (e.clientX / window.innerWidth) * 2 - 1;
      scrollState.mouseY = -((e.clientY / window.innerHeight) * 2 - 1);
    };
    window.addEventListener("mousemove", onMove, { passive: true });

    const ctx = gsap.context(() => {
      if (typeof window.matchMedia !== "function") return;
      // Overall scroll progress driving the unified 3D ResearchUniverse camera and scenes.
      ScrollTrigger.create({
        trigger: rootRef.current,
        start: "top top",
        end: "bottom bottom",
        scrub: 0.45,
        onUpdate: (self) => {
          scrollState.progress = self.progress;
          const idx = Math.min(SCENES.length - 1, Math.floor(self.progress * SCENES.length));
          if (idx !== scrollState.activeScene) {
            scrollState.activeScene = idx;
            setActiveScene(idx);
          }
        },
      });

      // Individual subtle editorial copy reveals for each scene.
      SCENES.forEach((scene, i) => {
        const el = document.getElementById(scene.id);
        if (!el) return;
        const copy = el.querySelector("[data-scene-copy]");
        if (copy && !reducedMotion && i > 0) {
          gsap.fromTo(
            copy,
            { y: 36, opacity: 0.18 },
            {
              y: 0,
              opacity: 1,
              duration: 0.9,
              ease: "power3.out",
              scrollTrigger: {
                trigger: el,
                start: "top 76%",
                end: "top 30%",
                scrub: 0.5,
              },
            },
          );
        }
      });
    }, rootRef);

    return () => {
      window.removeEventListener("mousemove", onMove);
      ctx.revert();
      if (raf) gsap.ticker.remove(raf);
      lenis?.destroy();
      lenisRef.current = null;
      resetScrollState();
    };
  }, [reducedMotion]);

  const jumpTo = (id: string) => {
    const target = document.getElementById(id);
    if (!target) return;
    if (lenisRef.current) {
      lenisRef.current.scrollTo(target, { duration: 1.15 });
    } else {
      target.scrollIntoView({ behavior: reducedMotion ? "auto" : "smooth" });
    }
  };

  const show3D = webglReady && !reducedMotion;
  const ctaTo = isAuthenticated ? "/research/new" : "/register";

  return (
    <div ref={rootRef} className="relative min-h-screen bg-[#08080a] text-[#f0ece4] selection:bg-[#c8b48c]/25">
      {/* Persistent fixed 3D canvas background */}
      {show3D ? (
        <div className="pointer-events-none fixed inset-0 z-0" aria-hidden>
          <CanvasBoundary fallback={<div className="size-full bg-[#08080a]" />}>
            <Suspense fallback={<div className="size-full bg-[#08080a]" />}>
              <ResearchUniverse compact={compact} />
            </Suspense>
          </CanvasBoundary>
        </div>
      ) : (
        <div
          aria-hidden
          className="pointer-events-none fixed inset-0 z-0 bg-[radial-gradient(circle_at_50%_0%,#171614_0%,#08080a_62%)]"
        />
      )}

      {/* Subtle architectural vignette & grain lines so typography always stays crisp */}
      <div
        aria-hidden
        className="pointer-events-none fixed inset-0 z-10 bg-[linear-gradient(180deg,rgba(8,8,10,0.55)_0%,rgba(8,8,10,0.12)_28%,rgba(8,8,10,0.18)_78%,rgba(8,8,10,0.85)_100%)]"
      />

      <div aria-hidden={authOpen || suppressAuthModal || undefined}>
      <LandingNav isAuthenticated={isAuthenticated} onJump={jumpTo} onOpenAuth={openAuth} />
      <ScrollProgressRail activeScene={activeScene} onJump={jumpTo} />

      <main className="relative z-20">
        {/* Scene 1 — Hero */}
        <section
          id="hero"
          className="relative flex min-h-screen items-center px-6 pb-20 pt-28 md:px-12 lg:px-16"
        >
          <div className="mx-auto grid w-full max-w-7xl items-center gap-12 lg:grid-cols-12">
            <div data-scene-copy className="max-w-xl lg:col-span-6">
              <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-[#c8b48c]">
                01 · Proof-Loom Studio
              </p>
              <h1 className="mt-5 font-serif text-[clamp(2.65rem,5.4vw,4.6rem)] font-medium leading-[1.03] tracking-[-0.025em] text-[#f0ece4]">
                Research deeper.
                <br />
                Think clearer.
                <br />
                Prove everything.
              </h1>
              <p className="mt-6 max-w-lg text-[16px] leading-[1.7] text-[#b4aea4]">
                An intelligent research workspace that transforms scattered information into
                structured, evidence-backed knowledge.
              </p>
              <div className="mt-9 flex flex-wrap items-center gap-3.5">
                {isAuthenticated ? (
                  <Link
                    to={ctaTo}
                    className="inline-flex items-center gap-2 rounded-[6px] bg-[#f0ece4] px-5 py-3 text-[13px] font-medium tracking-[0.01em] text-[#0b0b0e] transition-all hover:bg-white"
                  >
                    Start Research
                    <ArrowRight className="size-4" />
                  </Link>
                ) : (
                  <button
                    type="button"
                    onClick={() => openAuth("login")}
                    className="inline-flex items-center gap-2 rounded-[6px] bg-[#f0ece4] px-5 py-3 text-[13px] font-medium tracking-[0.01em] text-[#0b0b0e] transition-all hover:bg-white"
                  >
                    Start Research
                    <ArrowRight className="size-4" />
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => jumpTo("sources")}
                  className="inline-flex items-center gap-2 rounded-[6px] border border-white/15 bg-white/[0.03] px-5 py-3 text-[13px] font-medium tracking-[0.01em] text-[#e6e1d8] backdrop-blur-sm transition-colors hover:border-[#c8b48c]/50 hover:text-white"
                >
                  Explore How It Works
                  <ArrowDown className="size-3.5 text-[#c8b48c]" />
                </button>
              </div>
              <div className="mt-10 flex flex-wrap items-center gap-x-6 gap-y-2 border-t border-white/[0.08] pt-5 font-mono text-[10px] uppercase tracking-[0.16em] text-[#8d877e]">
                <span>Local-First Models</span>
                <span>•</span>
                <span>SSRF-Safe Retrieval</span>
                <span>•</span>
                <span>Immutable Citations</span>
              </div>
            </div>
            {!show3D && (
              <div className="lg:col-span-6">
                <StaticSceneCard sceneId="hero" />
              </div>
            )}
          </div>
        </section>

        {/* Scene 2 — Research Sources */}
        <section
          id="sources"
          className="relative flex min-h-[115vh] items-center px-6 py-24 md:px-12 lg:px-16"
        >
          <div className="mx-auto grid w-full max-w-7xl items-center gap-12 lg:grid-cols-12">
            {!show3D ? (
              <div className="order-2 lg:order-1 lg:col-span-6">
                <StaticSceneCard sceneId="sources" />
              </div>
            ) : (
              <div className="hidden lg:col-span-6 lg:block" />
            )}
            <div data-scene-copy className="order-1 max-w-xl rounded-xl border border-white/[0.07] bg-[#0b0b0e]/70 p-7 backdrop-blur-md lg:order-2 lg:col-span-6 lg:ml-auto lg:p-9">
              <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-[#c8b48c]">
                {SCENES[1]!.index} · {SCENES[1]!.eyebrow}
              </p>
              <h2 className="mt-4 font-serif text-[clamp(2rem,3.6vw,3.15rem)] font-medium leading-[1.08] tracking-[-0.02em] text-[#f0ece4]">
                {SCENES[1]!.headline}
              </h2>
              <p className="mt-4 text-[15px] leading-[1.7] text-[#b4aea4]">
                {SCENES[1]!.body}
              </p>
              <div className="mt-7 flex flex-wrap gap-2">
                {SOURCE_ITEMS.map((item) => (
                  <span
                    key={item.id}
                    className="rounded-[4px] border border-white/10 bg-[#141418]/90 px-2.5 py-1 font-mono text-[10px] tracking-[0.12em] text-[#cfc9bf]"
                  >
                    {item.kind}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* Scene 3 — Extraction */}
        <section
          id="extraction"
          className="relative flex min-h-[120vh] items-center px-6 py-24 md:px-12 lg:px-16"
        >
          <div className="mx-auto grid w-full max-w-7xl items-center gap-12 lg:grid-cols-12">
            <div data-scene-copy className="max-w-xl rounded-xl border border-white/[0.07] bg-[#0b0b0e]/70 p-7 backdrop-blur-md lg:col-span-5 lg:p-9">
              <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-[#c8b48c]">
                {SCENES[2]!.index} · {SCENES[2]!.eyebrow}
              </p>
              <h2 className="mt-4 font-serif text-[clamp(2rem,3.5vw,3.05rem)] font-medium leading-[1.08] tracking-[-0.02em] text-[#f0ece4]">
                {SCENES[2]!.headline}
              </h2>
              <p className="mt-4 text-[15px] leading-[1.7] text-[#b4aea4]">
                {SCENES[2]!.body}
              </p>
              <ol className="mt-7 space-y-2.5 border-t border-white/[0.08] pt-5 text-[13px] text-[#ccc6bc]">
                {[
                  "Open documents into clean, structured text layers",
                  "Highlight high-signal passages with BM25 evidence ranking",
                  "Bind extracted claims directly to citation references",
                ].map((line, i) => (
                  <li key={line} className="flex items-start gap-3">
                    <span className="mt-0.5 font-mono text-[10px] text-[#c8b48c]">0{i + 1}</span>
                    <span>{line}</span>
                  </li>
                ))}
              </ol>
            </div>
            {!show3D && (
              <div className="lg:col-span-7">
                <StaticSceneCard sceneId="extraction" />
              </div>
            )}
          </div>
        </section>

        {/* Scene 4 — Multi-Agent Research Pipeline */}
        <section
          id="pipeline"
          className="relative flex min-h-[120vh] items-center px-6 py-24 md:px-12 lg:px-16"
        >
          <div className="mx-auto grid w-full max-w-7xl items-center gap-12 lg:grid-cols-12">
            {!show3D ? (
              <div className="order-2 lg:order-1 lg:col-span-6">
                <StaticSceneCard sceneId="pipeline" />
              </div>
            ) : (
              <div className="hidden lg:col-span-6 lg:block" />
            )}
            <div data-scene-copy className="order-1 max-w-xl rounded-xl border border-white/[0.07] bg-[#0b0b0e]/74 p-7 backdrop-blur-md lg:order-2 lg:col-span-6 lg:ml-auto lg:p-9">
              <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-[#c8b48c]">
                {SCENES[3]!.index} · {SCENES[3]!.eyebrow}
              </p>
              <h2 className="mt-4 font-serif text-[clamp(2rem,3.5vw,3.05rem)] font-medium leading-[1.08] tracking-[-0.02em] text-[#f0ece4]">
                {SCENES[3]!.headline}
              </h2>
              <p className="mt-4 text-[15px] leading-[1.7] text-[#b4aea4]">
                {SCENES[3]!.body}
              </p>
              <div className="mt-6 grid gap-2 sm:grid-cols-2">
                {PIPELINE_STAGES.map((stage) => (
                  <div
                    key={stage.index}
                    className="rounded-md border border-white/[0.06] bg-[#131317]/80 px-3 py-2"
                  >
                    <span className="font-mono text-[10px] text-[#c8b48c]">{stage.index}</span>
                    <p className="mt-0.5 text-[12px] font-medium text-[#ede8df]">{stage.name}</p>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* Scene 5 — Evidence Verification */}
        <section
          id="verification"
          className="relative flex min-h-[120vh] items-center px-6 py-24 md:px-12 lg:px-16"
        >
          <div className="mx-auto grid w-full max-w-7xl items-center gap-12 lg:grid-cols-12">
            <div data-scene-copy className="max-w-xl rounded-xl border border-white/[0.07] bg-[#0b0b0e]/74 p-7 backdrop-blur-md lg:col-span-5 lg:p-9">
              <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-[#c8b48c]">
                {SCENES[4]!.index} · {SCENES[4]!.eyebrow}
              </p>
              <h2 className="mt-4 font-serif text-[clamp(2rem,3.5vw,3.05rem)] font-medium leading-[1.08] tracking-[-0.02em] text-[#f0ece4]">
                {SCENES[4]!.headline}
              </h2>
              <p className="mt-4 text-[15px] leading-[1.7] text-[#b4aea4]">
                {SCENES[4]!.body}
              </p>
              <div className="mt-6 space-y-2.5">
                {VERIFICATION_CLAIMS.map((claim) => (
                  <div
                    key={claim.label}
                    className={cx(
                      "rounded-md border px-3.5 py-2.5",
                      claim.status === "conflict"
                        ? "border-[#d9a441]/30 bg-[#d9a441]/[0.07]"
                        : "border-[#4fb286]/25 bg-[#4fb286]/[0.06]",
                    )}
                  >
                    <div className="flex items-center justify-between gap-2 font-mono text-[10px] uppercase tracking-[0.12em]">
                      <span className="text-[#c5bfb4]">{claim.label}</span>
                      {claim.status === "conflict" ? (
                        <span className="inline-flex items-center gap-1 text-[#d9a441]">
                          <ShieldAlert className="size-3" /> Conflict surfaced
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 text-[#4fb286]">
                          <CheckCircle2 className="size-3" /> Verified
                        </span>
                      )}
                    </div>
                    <p className="mt-1 text-[12px] leading-snug text-[#e8e3da]">{claim.text}</p>
                  </div>
                ))}
              </div>
            </div>
            {!show3D && (
              <div className="lg:col-span-7">
                <StaticSceneCard sceneId="verification" />
              </div>
            )}
          </div>
        </section>

        {/* Scene 6 — Final Research Report */}
        <section
          id="report"
          className="relative flex min-h-[115vh] items-center px-6 py-24 md:px-12 lg:px-16"
        >
          <div className="mx-auto grid w-full max-w-7xl items-center gap-12 lg:grid-cols-12">
            {!show3D ? (
              <div className="order-2 lg:order-1 lg:col-span-6">
                <StaticSceneCard sceneId="report" />
              </div>
            ) : (
              <div className="hidden lg:col-span-6 lg:block" />
            )}
            <div data-scene-copy className="order-1 max-w-xl rounded-xl border border-white/[0.07] bg-[#0b0b0e]/74 p-7 backdrop-blur-md lg:order-2 lg:col-span-6 lg:ml-auto lg:p-9">
              <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-[#c8b48c]">
                {SCENES[5]!.index} · {SCENES[5]!.eyebrow}
              </p>
              <h2 className="mt-4 font-serif text-[clamp(2rem,3.5vw,3.05rem)] font-medium leading-[1.08] tracking-[-0.02em] text-[#f0ece4]">
                {SCENES[5]!.headline}
              </h2>
              <p className="mt-4 text-[15px] leading-[1.7] text-[#b4aea4]">
                {SCENES[5]!.body}
              </p>
              <div className="mt-6 grid grid-cols-1 gap-2 sm:grid-cols-2">
                {REPORT_SECTIONS.map((sec, idx) => (
                  <div
                    key={sec}
                    className="flex items-center gap-2.5 border-b border-white/[0.08] pb-2 text-[13px] text-[#ded9cf]"
                  >
                    <FileText className="size-3.5 shrink-0 text-[#c8b48c]" />
                    <span className="truncate">{sec}</span>
                    <span className="ml-auto font-mono text-[10px] text-[#7f7a72]">0{idx + 1}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* Scene 7 — Final CTA */}
        <section
          id="cta"
          className="relative flex min-h-[85vh] flex-col items-center justify-center px-6 py-28 text-center md:px-12"
        >
          <div data-scene-copy className="mx-auto max-w-2xl">
            <p className="font-mono text-[11px] uppercase tracking-[0.22em] text-[#c8b48c]">
              {SCENES[6]!.index} · {SCENES[6]!.eyebrow}
            </p>
            <h2 className="mt-5 font-serif text-[clamp(2.35rem,4.8vw,4rem)] font-medium leading-[1.06] tracking-[-0.025em] text-[#f0ece4]">
              {SCENES[6]!.headline}
            </h2>
            <p className="mx-auto mt-5 max-w-lg text-[16px] leading-[1.7] text-[#b4aea4]">
              {SCENES[6]!.body}
            </p>
            <div className="mt-9 flex flex-wrap items-center justify-center gap-3.5">
              {isAuthenticated ? (
                <Link
                  to={ctaTo}
                  className="inline-flex items-center gap-2 rounded-[6px] bg-[#f0ece4] px-6 py-3.5 text-[13px] font-medium tracking-[0.01em] text-[#0b0b0e] transition-all hover:bg-white"
                >
                  Start Researching
                  <ArrowRight className="size-4" />
                </Link>
              ) : (
                <>
                  <button
                    type="button"
                    onClick={() => openAuth("login")}
                    className="inline-flex items-center gap-2 rounded-[6px] bg-[#f0ece4] px-6 py-3.5 text-[13px] font-medium tracking-[0.01em] text-[#0b0b0e] transition-all hover:bg-white"
                  >
                    Start Researching
                    <ArrowRight className="size-4" />
                  </button>
                  <button
                    type="button"
                    onClick={() => openAuth("register")}
                    className="inline-flex items-center gap-2 rounded-[6px] border border-white/15 bg-white/[0.03] px-5 py-3.5 text-[13px] font-medium text-[#e6e1d8] backdrop-blur-sm transition-colors hover:border-[#c8b48c]/50"
                  >
                    Create Account
                  </button>
                </>
              )}
            </div>
          </div>

          <footer className="mt-24 w-full max-w-7xl border-t border-white/[0.07] pt-6 text-left">
            <div className="flex flex-col items-start justify-between gap-3 text-[12px] text-[#7f7a72] sm:flex-row sm:items-center">
              <span className="font-mono text-[11px] uppercase tracking-[0.16em] text-[#a7a197]">
                Proof-Loom Studio
              </span>
              <span>Evidence-grounded multi-agent research workspace.</span>
            </div>
          </footer>
        </section>
      </main>
      </div>

      {!suppressAuthModal && (
        <AuthModal
          open={authOpen}
          mode={authMode}
          onModeChange={setAuthMode}
          onClose={() => setAuthOpen(false)}
          onAuthenticated={() => {
            setAuthOpen(false);
            navigate("/", { replace: true });
          }}
        />
      )}
    </div>
  );
}
