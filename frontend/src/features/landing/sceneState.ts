/**
 * Mutable animation state shared between GSAP ScrollTrigger / Lenis and the R3F render loop.
 * Updating properties here avoids triggering React re-renders on every scroll frame.
 */
export interface LandingScrollState {
  /** Overall normalized scroll progress across the full landing page [0..1]. */
  progress: number;
  /** Per-scene normalized local progress [0..1] for each of the 7 scenes. */
  s1: number;
  s2: number;
  s3: number;
  s4: number;
  s5: number;
  s6: number;
  s7: number;
  /** Normalized pointer coordinates [-1..1] for subtle hero camera parallax. */
  mouseX: number;
  mouseY: number;
  /** Index of the currently active scene (0..6). */
  activeScene: number;
}

export const scrollState: LandingScrollState = {
  progress: 0,
  s1: 0,
  s2: 0,
  s3: 0,
  s4: 0,
  s5: 0,
  s6: 0,
  s7: 0,
  mouseX: 0,
  mouseY: 0,
  activeScene: 0,
};

export function resetScrollState() {
  scrollState.progress = 0;
  scrollState.s1 = 0;
  scrollState.s2 = 0;
  scrollState.s3 = 0;
  scrollState.s4 = 0;
  scrollState.s5 = 0;
  scrollState.s6 = 0;
  scrollState.s7 = 0;
  scrollState.mouseX = 0;
  scrollState.mouseY = 0;
  scrollState.activeScene = 0;
}
