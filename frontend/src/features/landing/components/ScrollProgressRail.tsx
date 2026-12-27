import { SCENES } from "@/features/landing/landingData";
import { cx } from "@/lib/cx";

interface ScrollProgressRailProps {
  activeScene: number;
  onJump: (id: string) => void;
}

export function ScrollProgressRail({ activeScene, onJump }: ScrollProgressRailProps) {
  return (
    <aside
      aria-label="Scene navigation"
      className="fixed right-5 top-1/2 z-30 hidden -translate-y-1/2 flex-col items-end gap-3 lg:flex"
    >
      {SCENES.map((scene, idx) => {
        const active = idx === activeScene;
        return (
          <button
            key={scene.id}
            type="button"
            onClick={() => onJump(scene.id)}
            aria-label={`Jump to ${scene.eyebrow}`}
            aria-current={active ? "step" : undefined}
            className="group flex items-center gap-2.5 focus-visible:outline-none"
          >
            <span
              className={cx(
                "font-mono text-[10px] tracking-[0.14em] transition-all duration-300",
                active
                  ? "translate-x-0 text-[#c8b48c] opacity-100"
                  : "translate-x-1 text-[#7f7a72] opacity-0 group-hover:translate-x-0 group-hover:opacity-100",
              )}
            >
              {scene.index}
            </span>
            <span
              className={cx(
                "block rounded-full transition-all duration-300",
                active
                  ? "h-5 w-[3px] bg-[#c8b48c]"
                  : "h-1.5 w-[3px] bg-white/25 group-hover:bg-white/60",
              )}
            />
          </button>
        );
      })}
    </aside>
  );
}
