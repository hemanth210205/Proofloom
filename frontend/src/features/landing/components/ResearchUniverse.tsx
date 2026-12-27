import { Environment, Lightformer } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import { SOURCE_ITEMS } from "@/features/landing/landingData";
import { scrollState } from "@/features/landing/sceneState";
import {
  createExtractionPageTexture,
  createHeroPaperTexture,
  createKnowledgeCardTexture,
  createReportPageTexture,
  createSourceCardTexture,
} from "@/features/landing/textures";

function clamp01(v: number) {
  return Math.max(0, Math.min(1, v));
}

function easeOutCubic(t: number) {
  return 1 - Math.pow(1 - t, 3);
}

function easeInOutCubic(t: number) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

/** Smoothly fade a group in and out around its active progress window. */
function sceneEnvelope(progress: number, center: number, halfWidth: number) {
  const dist = Math.abs(progress - center);
  return easeOutCubic(clamp01(1 - Math.max(0, dist - halfWidth * 0.48) / (halfWidth * 0.58)));
}

function setGroupOpacity(group: THREE.Object3D | null, opacity: number) {
  if (!group) return;
  group.visible = opacity > 0.01;
  if (!group.visible) return;
  group.traverse((child) => {
    const mesh = child as THREE.Mesh;
    if (!mesh.material) return;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const mat of mats) {
      if ("opacity" in mat) {
        const base = typeof mat.userData.baseOpacity === "number" ? mat.userData.baseOpacity : 1;
        mat.transparent = true;
        mat.opacity = base * opacity;
        mat.depthWrite = mat.opacity > 0.85;
      }
    }
  });
}

function markBaseOpacity<T extends THREE.Material>(mat: T, value: number): T {
  mat.userData.baseOpacity = value;
  mat.opacity = value;
  mat.transparent = value < 1;
  return mat;
}

/** Ambient laboratory dust and distant citation points. */
function AmbientField({ count }: { count: number }) {
  const ref = useRef<THREE.Points>(null);

  const { geometry, material } = useMemo(() => {
    const positions = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) {
      const seed = (i * 9301 + 49297) % 233280;
      const r1 = seed / 233280;
      const r2 = ((i * 4211 + 17317) % 233280) / 233280;
      const r3 = ((i * 7919 + 8191) % 233280) / 233280;
      positions[i * 3] = (r1 - 0.5) * 18;
      positions[i * 3 + 1] = (r2 - 0.5) * 11;
      positions[i * 3 + 2] = -1.5 - r3 * 12;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    const mat = new THREE.PointsMaterial({
      color: "#c8b48c",
      size: 0.032,
      transparent: true,
      opacity: 0.36,
      sizeAttenuation: true,
      depthWrite: false,
    });
    return { geometry: geo, material: mat };
  }, [count]);

  useEffect(() => {
    return () => {
      geometry.dispose();
      material.dispose();
    };
  }, [geometry, material]);

  useFrame((state, delta) => {
    if (!ref.current) return;
    ref.current.rotation.y += delta * 0.012;
    ref.current.position.y = Math.sin(state.clock.elapsedTime * 0.18) * 0.14;
  });

  return <points ref={ref} geometry={geometry} material={material} />;
}

/** Scene 1: Floating layered research dossier with citation fragments. */
function HeroDossier({ compact }: { compact: boolean }) {
  const groupRef = useRef<THREE.Group>(null);
  const layersRef = useRef<THREE.Group>(null);
  const fragmentsRef = useRef<THREE.Group>(null);

  const assets = useMemo(() => {
    const heroTex = createHeroPaperTexture();
    const pageGeo = new THREE.BoxGeometry(2.15, 2.86, 0.024);
    const edgeMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#2d2a25", roughness: 0.55, metalness: 0.3 }), 1);
    const faceMat = markBaseOpacity(new THREE.MeshStandardMaterial({ map: heroTex, roughness: 0.72, metalness: 0.04 }), 1);
    const backPageMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#1d1b18", roughness: 0.65, metalness: 0.2 }), 0.92);
    const spineGeo = new THREE.BoxGeometry(0.055, 2.9, 0.22);
    const spineMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#c8b48c", roughness: 0.3, metalness: 0.85 }), 1);
    const shardGeo = new THREE.BoxGeometry(0.42, 0.14, 0.016);
    const shardMatA = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#c8b48c", roughness: 0.35, metalness: 0.75 }), 0.82);
    const shardMatB = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#26262b", roughness: 0.5, metalness: 0.45 }), 0.86);
    const ringGeo = new THREE.TorusGeometry(2.18, 0.008, 12, 96);
    const ringMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#c8b48c", roughness: 0.3, metalness: 0.9 }), 0.35);
    return { heroTex, pageGeo, edgeMat, faceMat, backPageMat, spineGeo, spineMat, shardGeo, shardMatA, shardMatB, ringGeo, ringMat };
  }, []);

  useEffect(() => {
    return () => {
      assets.heroTex.dispose();
      assets.pageGeo.dispose();
      assets.edgeMat.dispose();
      assets.faceMat.dispose();
      assets.backPageMat.dispose();
      assets.spineGeo.dispose();
      assets.spineMat.dispose();
      assets.shardGeo.dispose();
      assets.shardMatA.dispose();
      assets.shardMatB.dispose();
      assets.ringGeo.dispose();
      assets.ringMat.dispose();
    };
  }, [assets]);

  const shards = useMemo(
    () => [
      { pos: [-1.85, 1.15, 0.35] as [number, number, number], rot: [0.1, 0.3, -0.06] as [number, number, number], gold: true },
      { pos: [1.9, 0.65, 0.18] as [number, number, number], rot: [-0.08, -0.35, 0.05] as [number, number, number], gold: false },
      { pos: [-1.72, -0.95, 0.25] as [number, number, number], rot: [0.06, 0.25, 0.04] as [number, number, number], gold: false },
      { pos: [1.62, -1.18, 0.42] as [number, number, number], rot: [-0.1, -0.22, -0.05] as [number, number, number], gold: true },
    ],
    [],
  );

  useFrame((state) => {
    const p = scrollState.progress;
    const vis = clamp01(1 - (p - 0.08) / 0.14);
    setGroupOpacity(groupRef.current, vis);
    if (!groupRef.current || !groupRef.current.visible) return;

    const leave = easeInOutCubic(clamp01(p / 0.2));
    const t = state.clock.elapsedTime;
    const baseX = compact ? 0 : 1.75;
    groupRef.current.position.x = baseX - leave * 1.1 + scrollState.mouseX * 0.22 * (1 - leave);
    groupRef.current.position.y = Math.sin(t * 0.65) * 0.06 + leave * 0.25 + scrollState.mouseY * 0.14 * (1 - leave);
    groupRef.current.position.z = leave * 2.1;
    groupRef.current.rotation.y = -0.3 + leave * 0.65 + scrollState.mouseX * 0.12 * (1 - leave);
    groupRef.current.rotation.x = 0.08 - leave * 0.18 - scrollState.mouseY * 0.08 * (1 - leave);

    if (layersRef.current) {
      layersRef.current.children.forEach((child, i) => {
        child.position.z = -i * (0.09 + leave * 0.16);
        child.rotation.z = -i * (0.02 + leave * 0.04);
      });
    }
    if (fragmentsRef.current) {
      fragmentsRef.current.rotation.z = t * 0.04 + leave * 0.2;
      fragmentsRef.current.scale.setScalar(1 + leave * 0.25);
    }
  });

  return (
    <group ref={groupRef}>
      <group ref={layersRef}>
        <mesh geometry={assets.pageGeo} material={[assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.faceMat, assets.backPageMat]} castShadow receiveShadow />
        <mesh geometry={assets.pageGeo} material={assets.backPageMat} position={[-0.08, -0.04, -0.1]} />
        <mesh geometry={assets.pageGeo} material={assets.backPageMat} position={[-0.16, -0.08, -0.2]} />
      </group>
      <mesh geometry={assets.spineGeo} material={assets.spineMat} position={[-1.09, 0, -0.08]} />
      <mesh geometry={assets.ringGeo} material={assets.ringMat} rotation={[0.45, -0.3, 0]} />
      <group ref={fragmentsRef}>
        {shards.map((s, idx) => (
          <mesh
            key={idx}
            geometry={assets.shardGeo}
            material={s.gold ? assets.shardMatA : assets.shardMatB}
            position={s.pos}
            rotation={s.rot}
          />
        ))}
      </group>
    </group>
  );
}

/** Scene 2: Seven distinct sources converging into one orbital research workspace. */
function SourcesConvergence({ compact }: { compact: boolean }) {
  const groupRef = useRef<THREE.Group>(null);
  const cardsRef = useRef<Array<THREE.Mesh | null>>([]);
  const ringRef = useRef<THREE.Mesh>(null);

  const assets = useMemo(() => {
    const geo = new THREE.BoxGeometry(1.18, 1.48, 0.022);
    const edgeMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#2b2b31", roughness: 0.5, metalness: 0.5 }), 1);
    const ringGeo = new THREE.TorusGeometry(2.55, 0.012, 16, 120);
    const ringMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#c8b48c", roughness: 0.25, metalness: 0.9 }), 0.52);
    const items = SOURCE_ITEMS.map((src) => {
      const tex = createSourceCardTexture(src.kind, src.title, src.meta, src.accent);
      const faceMat = markBaseOpacity(new THREE.MeshStandardMaterial({ map: tex, roughness: 0.52, metalness: 0.14 }), 1);
      return { tex, faceMat };
    });
    return { geo, edgeMat, ringGeo, ringMat, items };
  }, []);

  useEffect(() => {
    return () => {
      assets.geo.dispose();
      assets.edgeMat.dispose();
      assets.ringGeo.dispose();
      assets.ringMat.dispose();
      assets.items.forEach((it) => {
        it.tex.dispose();
        it.faceMat.dispose();
      });
    };
  }, [assets]);

  useFrame((state) => {
    const p = scrollState.progress;
    const vis = sceneEnvelope(p, 0.22, 0.17);
    setGroupOpacity(groupRef.current, vis);
    if (!groupRef.current || !groupRef.current.visible) return;

    const local = easeInOutCubic(clamp01((p - 0.1) / 0.18));
    groupRef.current.position.x = compact ? 0 : -1.25;
    groupRef.current.rotation.y = (1 - local) * 0.2 + Math.sin(state.clock.elapsedTime * 0.25) * 0.04;

    if (ringRef.current) {
      ringRef.current.scale.setScalar(0.55 + local * 0.45);
      ringRef.current.rotation.z = state.clock.elapsedTime * 0.05;
    }

    SOURCE_ITEMS.forEach((src, i) => {
      const mesh = cardsRef.current[i];
      if (!mesh) return;
      mesh.position.set(
        THREE.MathUtils.lerp(src.startPos[0], src.endPos[0] * (compact ? 0.72 : 1), local),
        THREE.MathUtils.lerp(src.startPos[1], src.endPos[1] * (compact ? 0.78 : 1), local) + Math.sin(state.clock.elapsedTime * 0.7 + i) * 0.04,
        THREE.MathUtils.lerp(src.startPos[2], src.endPos[2], local),
      );
      mesh.rotation.set(
        THREE.MathUtils.lerp(src.startRot[0], src.endRot[0], local),
        THREE.MathUtils.lerp(src.startRot[1], src.endRot[1], local),
        THREE.MathUtils.lerp(src.startRot[2], src.endRot[2], local),
      );
    });
  });

  return (
    <group ref={groupRef}>
      <mesh ref={ringRef} geometry={assets.ringGeo} material={assets.ringMat} rotation={[1.25, 0.1, 0]} />
      {SOURCE_ITEMS.map((src, i) => (
        <mesh
          key={src.id}
          ref={(el) => {
            cardsRef.current[i] = el;
          }}
          geometry={assets.geo}
          material={[assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.items[i]!.faceMat, assets.edgeMat]}
        />
      ))}
    </group>
  );
}

/** Scene 3: Document splits into layered pages, highlights sweep, knowledge cards extract. */
function ExtractionStage({ compact }: { compact: boolean }) {
  const groupRef = useRef<THREE.Group>(null);
  const pageARef = useRef<THREE.Mesh>(null);
  const pageBRef = useRef<THREE.Mesh>(null);
  const pageCRef = useRef<THREE.Mesh>(null);
  const scanRef = useRef<THREE.Mesh>(null);
  const cardsRef = useRef<THREE.Group>(null);

  const assets = useMemo(() => {
    const texA = createExtractionPageTexture("source");
    const texB = createExtractionPageTexture("highlighted");
    const texC = createExtractionPageTexture("citations");
    const geo = new THREE.BoxGeometry(1.75, 2.35, 0.018);
    const edgeMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#332f28", roughness: 0.55, metalness: 0.25 }), 1);
    const matA = markBaseOpacity(new THREE.MeshStandardMaterial({ map: texA, roughness: 0.72 }), 1);
    const matB = markBaseOpacity(new THREE.MeshStandardMaterial({ map: texB, roughness: 0.68 }), 1);
    const matC = markBaseOpacity(new THREE.MeshStandardMaterial({ map: texC, roughness: 0.7 }), 1);

    const scanGeo = new THREE.PlaneGeometry(1.82, 0.045);
    const scanMat = markBaseOpacity(new THREE.MeshBasicMaterial({ color: "#c8b48c" }), 0.75);

    const cardGeo = new THREE.BoxGeometry(1.42, 0.64, 0.018);
    const kTex1 = createKnowledgeCardTexture("PASSAGE · [1]", "Efficiency reached 33.9% under certified test conditions.", "SOURCE: NATURE ENERGY · P. 14", "#4fb286");
    const kTex2 = createKnowledgeCardTexture("VARIANCE · [2]", "Official figure (1,240) diverges from survey (980).", "FLAGGED FOR CRITIC REVIEW", "#d9a441");
    const kTex3 = createKnowledgeCardTexture("PROVENANCE", "All extracted spans bound by immutable SHA-256 hash.", "EVIDENCE LEDGER READY", "#c8b48c");
    const kMat1 = markBaseOpacity(new THREE.MeshStandardMaterial({ map: kTex1, roughness: 0.45, metalness: 0.15 }), 1);
    const kMat2 = markBaseOpacity(new THREE.MeshStandardMaterial({ map: kTex2, roughness: 0.45, metalness: 0.15 }), 1);
    const kMat3 = markBaseOpacity(new THREE.MeshStandardMaterial({ map: kTex3, roughness: 0.45, metalness: 0.15 }), 1);

    return { texA, texB, texC, geo, edgeMat, matA, matB, matC, scanGeo, scanMat, cardGeo, kTex1, kTex2, kTex3, kMat1, kMat2, kMat3 };
  }, []);

  useEffect(() => {
    return () => {
      assets.texA.dispose();
      assets.texB.dispose();
      assets.texC.dispose();
      assets.kTex1.dispose();
      assets.kTex2.dispose();
      assets.kTex3.dispose();
      assets.geo.dispose();
      assets.edgeMat.dispose();
      assets.matA.dispose();
      assets.matB.dispose();
      assets.matC.dispose();
      assets.scanGeo.dispose();
      assets.scanMat.dispose();
      assets.cardGeo.dispose();
      assets.kMat1.dispose();
      assets.kMat2.dispose();
      assets.kMat3.dispose();
    };
  }, [assets]);

  useFrame((state) => {
    const p = scrollState.progress;
    const vis = sceneEnvelope(p, 0.39, 0.16);
    setGroupOpacity(groupRef.current, vis);
    if (!groupRef.current || !groupRef.current.visible) return;

    const local = easeInOutCubic(clamp01((p - 0.27) / 0.18));
    groupRef.current.position.x = compact ? 0 : 1.55;
    groupRef.current.rotation.y = -0.24 + local * 0.16;

    if (pageARef.current && pageBRef.current && pageCRef.current) {
      pageARef.current.position.set(-local * 0.9, 0, -local * 0.45);
      pageARef.current.rotation.y = local * 0.22;

      pageBRef.current.position.set(0, local * 0.08, 0.04);
      pageBRef.current.rotation.y = 0;

      pageCRef.current.position.set(local * 0.92, -local * 0.04, -local * 0.32);
      pageCRef.current.rotation.y = -local * 0.22;
    }

    if (scanRef.current) {
      scanRef.current.position.y = Math.sin(state.clock.elapsedTime * 1.4) * 0.95;
      scanRef.current.position.z = 0.07;
    }

    if (cardsRef.current) {
      const pull = easeOutCubic(clamp01((local - 0.25) / 0.75));
      cardsRef.current.children.forEach((child, i) => {
        child.position.set(
          compact ? 0.3 + i * 0.15 : 1.45 * pull,
          0.76 - i * 0.76,
          0.35 + pull * 0.28,
        );
        child.scale.setScalar(0.65 + pull * 0.35);
      });
    }
  });

  return (
    <group ref={groupRef}>
      <mesh ref={pageARef} geometry={assets.geo} material={[assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.matA, assets.edgeMat]} />
      <mesh ref={pageBRef} geometry={assets.geo} material={[assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.matB, assets.edgeMat]} />
      <mesh ref={pageCRef} geometry={assets.geo} material={[assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.matC, assets.edgeMat]} />
      <mesh ref={scanRef} geometry={assets.scanGeo} material={assets.scanMat} />
      <group ref={cardsRef}>
        <mesh geometry={assets.cardGeo} material={[assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.kMat1, assets.edgeMat]} />
        <mesh geometry={assets.cardGeo} material={[assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.kMat2, assets.edgeMat]} />
        <mesh geometry={assets.cardGeo} material={[assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.kMat3, assets.edgeMat]} />
      </group>
    </group>
  );
}

/** Scene 4: Interconnected architectural multi-agent pipeline nodes with flowing data pulses. */
function MultiAgentPipeline({ compact }: { compact: boolean }) {
  const groupRef = useRef<THREE.Group>(null);
  const pulseRefs = useRef<Array<THREE.Mesh | null>>([]);
  const nodeRefs = useRef<Array<THREE.Group | null>>([]);

  const { points, curve, assets } = useMemo(() => {
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i < 7; i++) {
      const t = i / 6;
      const angle = (t - 0.5) * Math.PI * 1.15;
      pts.push(new THREE.Vector3(Math.sin(angle) * 2.15, (0.5 - t) * 2.95, Math.cos(angle) * 0.85 - 0.5));
    }
    const crv = new THREE.CatmullRomCurve3(pts);
    const tubeGeo = new THREE.TubeGeometry(crv, 96, 0.018, 12, false);
    const tubeMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#c8b48c", roughness: 0.25, metalness: 0.9, emissive: "#c8b48c", emissiveIntensity: 0.25 }), 0.72);
    const coreGeo = new THREE.OctahedronGeometry(0.18, 0);
    const coreMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#e6dfd2", roughness: 0.22, metalness: 0.85 }), 1);
    const coreAccentMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#4fb286", roughness: 0.22, metalness: 0.75, emissive: "#4fb286", emissiveIntensity: 0.3 }), 1);
    const ringGeo = new THREE.TorusGeometry(0.32, 0.018, 14, 48);
    const ringMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#a4adb8", roughness: 0.32, metalness: 0.9 }), 0.85);
    const pulseGeo = new THREE.SphereGeometry(0.055, 12, 12);
    const pulseMat = markBaseOpacity(new THREE.MeshBasicMaterial({ color: "#f0ece4" }), 0.95);
    return {
      points: pts,
      curve: crv,
      assets: { tubeGeo, tubeMat, coreGeo, coreMat, coreAccentMat, ringGeo, ringMat, pulseGeo, pulseMat },
    };
  }, []);

  useEffect(() => {
    return () => {
      assets.tubeGeo.dispose();
      assets.tubeMat.dispose();
      assets.coreGeo.dispose();
      assets.coreMat.dispose();
      assets.coreAccentMat.dispose();
      assets.ringGeo.dispose();
      assets.ringMat.dispose();
      assets.pulseGeo.dispose();
      assets.pulseMat.dispose();
    };
  }, [assets]);

  const pulseCount = 14;
  const tmp = useMemo(() => new THREE.Vector3(), []);

  useFrame((state) => {
    const p = scrollState.progress;
    const vis = sceneEnvelope(p, 0.56, 0.16);
    setGroupOpacity(groupRef.current, vis);
    if (!groupRef.current || !groupRef.current.visible) return;

    const local = easeInOutCubic(clamp01((p - 0.44) / 0.18));
    const t = state.clock.elapsedTime;
    groupRef.current.position.x = compact ? 0 : -1.45;
    groupRef.current.rotation.y = (local - 0.5) * 0.42 + Math.sin(t * 0.25) * 0.05;

    nodeRefs.current.forEach((node, i) => {
      if (!node) return;
      node.rotation.y = t * (0.28 + i * 0.03);
      node.rotation.x = Math.sin(t * 0.5 + i) * 0.18;
    });

    for (let i = 0; i < pulseCount; i++) {
      const m = pulseRefs.current[i];
      if (!m) continue;
      const u = (t * 0.16 + i / pulseCount) % 1;
      curve.getPointAt(u, tmp);
      m.position.copy(tmp);
    }
  });

  return (
    <group ref={groupRef}>
      <mesh geometry={assets.tubeGeo} material={assets.tubeMat} />
      {points.map((pt, i) => (
        <group
          key={i}
          position={pt}
          ref={(el) => {
            nodeRefs.current[i] = el;
          }}
        >
          <mesh geometry={assets.coreGeo} material={i === 5 ? assets.coreAccentMat : assets.coreMat} />
          <mesh geometry={assets.ringGeo} material={assets.ringMat} rotation={[Math.PI * 0.35, i * 0.4, 0]} />
        </group>
      ))}
      {Array.from({ length: pulseCount }).map((_, i) => (
        <mesh
          key={i}
          ref={(el) => {
            pulseRefs.current[i] = el;
          }}
          geometry={assets.pulseGeo}
          material={assets.pulseMat}
        />
      ))}
    </group>
  );
}

/** Scene 5: Central report linked to claims and sources with emerald verified arcs and amber conflict arc. */
function EvidenceVerification({ compact }: { compact: boolean }) {
  const groupRef = useRef<THREE.Group>(null);

  const assets = useMemo(() => {
    const reportTex = createReportPageTexture("05 / 06", "Verification Ledger", [
      "Claim 01 — Supported [1][3]",
      "Claim 02 — Conflict disclosed [2][4]",
      "Claim 03 — Snapshot hash valid [5]",
    ], "#4fb286");
    const cTex1 = createKnowledgeCardTexture("CLAIM 01 · VERIFIED", "Tandem efficiency reached 33.9% in certified tests.", "2 INDEPENDENT SOURCES AGREE", "#4fb286");
    const cTex2 = createKnowledgeCardTexture("CLAIM 02 · CONFLICT", "Official 1,240 units vs industry survey 980 units.", "DISCLOSED — NOT SMOOTHED OVER", "#d9a441");
    const cTex3 = createKnowledgeCardTexture("CLAIM 03 · VERIFIED", "Approval bound to exact plan and passage hashes.", "INTEGRITY VERIFIED", "#4fb286");

    const repGeo = new THREE.BoxGeometry(1.52, 2.02, 0.025);
    const cardGeo = new THREE.BoxGeometry(1.36, 0.62, 0.018);
    const edgeMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#2c2a26", roughness: 0.5, metalness: 0.4 }), 1);
    const repMat = markBaseOpacity(new THREE.MeshStandardMaterial({ map: reportTex, roughness: 0.68 }), 1);
    const cMat1 = markBaseOpacity(new THREE.MeshStandardMaterial({ map: cTex1, roughness: 0.46 }), 1);
    const cMat2 = markBaseOpacity(new THREE.MeshStandardMaterial({ map: cTex2, roughness: 0.46 }), 1);
    const cMat3 = markBaseOpacity(new THREE.MeshStandardMaterial({ map: cTex3, roughness: 0.46 }), 1);

    const makeArc = (a: THREE.Vector3, b: THREE.Vector3, lift: number, color: string) => {
      const mid = a.clone().lerp(b, 0.5);
      mid.z += lift;
      const geo = new THREE.TubeGeometry(new THREE.QuadraticBezierCurve3(a, mid, b), 32, 0.014, 8, false);
      const mat = markBaseOpacity(new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.45, roughness: 0.3 }), 0.88);
      return { geo, mat };
    };

    const arcs = [
      makeArc(new THREE.Vector3(-0.76, 0.55, 0.04), new THREE.Vector3(-1.55, 0.82, 0.2), 0.45, "#4fb286"),
      makeArc(new THREE.Vector3(0.76, 0.0, 0.04), new THREE.Vector3(1.58, 0.0, 0.22), 0.55, "#d9a441"),
      makeArc(new THREE.Vector3(-0.76, -0.58, 0.04), new THREE.Vector3(-1.55, -0.82, 0.2), 0.45, "#4fb286"),
      makeArc(new THREE.Vector3(1.58, 0.24, 0.22), new THREE.Vector3(1.92, 1.05, -0.35), 0.35, "#d9a441"),
    ];

    const anchorGeo = new THREE.CylinderGeometry(0.1, 0.1, 0.04, 24);
    const anchorOkMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#4fb286", metalness: 0.6, roughness: 0.3 }), 0.9);
    const anchorWarnMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#d9a441", metalness: 0.6, roughness: 0.3 }), 0.9);

    return { reportTex, cTex1, cTex2, cTex3, repGeo, cardGeo, edgeMat, repMat, cMat1, cMat2, cMat3, arcs, anchorGeo, anchorOkMat, anchorWarnMat };
  }, []);

  useEffect(() => {
    return () => {
      assets.reportTex.dispose();
      assets.cTex1.dispose();
      assets.cTex2.dispose();
      assets.cTex3.dispose();
      assets.repGeo.dispose();
      assets.cardGeo.dispose();
      assets.edgeMat.dispose();
      assets.repMat.dispose();
      assets.cMat1.dispose();
      assets.cMat2.dispose();
      assets.cMat3.dispose();
      assets.arcs.forEach((a) => {
        a.geo.dispose();
        a.mat.dispose();
      });
      assets.anchorGeo.dispose();
      assets.anchorOkMat.dispose();
      assets.anchorWarnMat.dispose();
    };
  }, [assets]);

  useFrame((state) => {
    const p = scrollState.progress;
    const vis = sceneEnvelope(p, 0.72, 0.15);
    setGroupOpacity(groupRef.current, vis);
    if (!groupRef.current || !groupRef.current.visible) return;
    groupRef.current.position.x = compact ? 0 : 1.55;
    groupRef.current.rotation.y = Math.sin(state.clock.elapsedTime * 0.28) * 0.08 - 0.1;
  });

  return (
    <group ref={groupRef}>
      <mesh geometry={assets.repGeo} material={[assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.repMat, assets.edgeMat]} />
      <mesh geometry={assets.cardGeo} material={[assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.cMat1, assets.edgeMat]} position={[-1.95, 0.85, 0.22]} rotation={[0, 0.2, 0]} />
      <mesh geometry={assets.cardGeo} material={[assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.cMat2, assets.edgeMat]} position={[1.95, 0, 0.22]} rotation={[0, -0.22, 0]} />
      <mesh geometry={assets.cardGeo} material={[assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.cMat3, assets.edgeMat]} position={[-1.95, -0.85, 0.22]} rotation={[0, 0.2, 0]} />
      <mesh geometry={assets.anchorGeo} material={assets.anchorWarnMat} position={[1.92, 1.05, -0.35]} rotation={[Math.PI / 2, 0, 0]} />
      <mesh geometry={assets.anchorGeo} material={assets.anchorOkMat} position={[-1.55, 0.82, 0.2]} rotation={[Math.PI / 2, 0, 0]} />
      {assets.arcs.map((a, i) => (
        <mesh key={i} geometry={a.geo} material={a.mat} />
      ))}
    </group>
  );
}

/** Scene 6 & 7: Assembling final research report dossier that settles calmly for CTA. */
function FinalReportAssembly({ compact }: { compact: boolean }) {
  const groupRef = useRef<THREE.Group>(null);
  const pageRefs = useRef<Array<THREE.Mesh | null>>([]);

  const assets = useMemo(() => {
    const geo = new THREE.BoxGeometry(1.9, 2.52, 0.02);
    const edgeMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#2c2924", roughness: 0.48, metalness: 0.35 }), 1);
    const pages = [
      createReportPageTexture("01 / 04", "Executive Summary", ["Objective & Scope", "Primary Consensus", "Disclosed Variances", "Overall Confidence"], "#c8b48c"),
      createReportPageTexture("02 / 04", "Research Findings", ["Key Quantitative Insights", "Cross-Source Comparisons", "Regional Benchmarks", "Verified Claims Ledger"], "#4fb286"),
      createReportPageTexture("03 / 04", "Supporting Evidence", ["Inline Citations [1]–[7]", "Frozen Source Snapshots", "Passage Integrity Hashes", "Critic Review Summary"], "#a4adb8"),
      createReportPageTexture("04 / 04", "Conclusions", ["Defensible Takeaways", "Open Questions", "Limitations Disclosed", "Approval Binding Record"], "#c8b48c"),
    ];
    const mats = pages.map((tex) => markBaseOpacity(new THREE.MeshStandardMaterial({ map: tex, roughness: 0.65 }), 1));
    const spineGeo = new THREE.BoxGeometry(0.055, 2.56, 0.2);
    const spineMat = markBaseOpacity(new THREE.MeshStandardMaterial({ color: "#c8b48c", roughness: 0.28, metalness: 0.88 }), 1);
    return { geo, edgeMat, pages, mats, spineGeo, spineMat };
  }, []);

  useEffect(() => {
    return () => {
      assets.geo.dispose();
      assets.edgeMat.dispose();
      assets.pages.forEach((t) => t.dispose());
      assets.mats.forEach((m) => m.dispose());
      assets.spineGeo.dispose();
      assets.spineMat.dispose();
    };
  }, [assets]);

  useFrame((state) => {
    const p = scrollState.progress;
    const vis = easeOutCubic(clamp01((p - 0.78) / 0.1));
    setGroupOpacity(groupRef.current, vis * (p > 0.92 ? 0.42 + (1 - (p - 0.92) / 0.08) * 0.58 : 1));
    if (!groupRef.current || !groupRef.current.visible) return;

    const assemble = easeInOutCubic(clamp01((p - 0.78) / 0.14));
    const recede = easeInOutCubic(clamp01((p - 0.9) / 0.1));
    groupRef.current.position.x = THREE.MathUtils.lerp(compact ? 0 : -1.45, 0, recede);
    groupRef.current.position.z = -recede * 2.2;
    groupRef.current.rotation.y = THREE.MathUtils.lerp(0.28, 0, recede) + Math.sin(state.clock.elapsedTime * 0.25) * 0.04;

    pageRefs.current.forEach((mesh, i) => {
      if (!mesh) return;
      const spread = (1 - assemble) * 1.15;
      mesh.position.set(i * spread * (i % 2 === 0 ? -0.8 : 0.8), (i - 1.5) * spread * 0.22, -i * 0.045);
      mesh.rotation.z = (i - 1.5) * spread * 0.06;
    });
  });

  return (
    <group ref={groupRef}>
      {assets.mats.map((mat, i) => (
        <mesh
          key={i}
          ref={(el) => {
            pageRefs.current[i] = el;
          }}
          geometry={assets.geo}
          material={[assets.edgeMat, assets.edgeMat, assets.edgeMat, assets.edgeMat, mat, assets.edgeMat]}
        />
      ))}
      <mesh geometry={assets.spineGeo} material={assets.spineMat} position={[-0.96, 0, -0.07]} />
    </group>
  );
}

/** Smooth studio camera driver linked to scroll progress. */
function CameraRig() {
  const { camera } = useThree();
  const targetPos = useMemo(() => new THREE.Vector3(0, 0, 6.2), []);

  useFrame((_, delta) => {
    const p = scrollState.progress;
    const z = 6.2 + Math.sin(p * Math.PI * 2) * 0.45 + (p > 0.88 ? (p - 0.88) * 12 : 0);
    targetPos.set(scrollState.mouseX * 0.14 * (1 - clamp01(p * 4)), scrollState.mouseY * 0.1 * (1 - clamp01(p * 4)), z);
    camera.position.lerp(targetPos, 1 - Math.exp(-delta * 4.5));
    camera.lookAt(0, 0, 0);
  });

  return null;
}

export function ResearchUniverse({ compact }: { compact: boolean }) {
  return (
    <Canvas
      dpr={compact ? [1, 1.35] : [1, 1.85]}
      camera={{ position: [0, 0, 6.2], fov: compact ? 50 : 40, near: 0.1, far: 60 }}
      gl={{ antialias: true, alpha: true, powerPreference: "high-performance" }}
      style={{ width: "100%", height: "100%", pointerEvents: "none" }}
      aria-hidden
    >
      <color attach="background" args={["#08080a"]} />
      <fog attach="fog" args={["#08080a", 8.5, 22]} />

      <ambientLight intensity={0.42} color="#f0ece4" />
      <directionalLight position={[5, 6, 6]} intensity={2.1} color="#fff4e0" />
      <directionalLight position={[-6, -2, 3]} intensity={0.85} color="#b7c4d6" />
      <pointLight position={[0, 2, -2]} intensity={0.8} color="#c8b48c" />

      <Environment resolution={128} frames={1}>
        <Lightformer form="rect" intensity={2} position={[4, 4, 4]} scale={[6, 4, 1]} color="#fff3dc" />
        <Lightformer form="rect" intensity={1.1} position={[-5, 2, 2]} scale={[5, 3, 1]} color="#a4adb8" />
        <Lightformer form="ring" intensity={0.7} position={[0, -4, 1]} scale={6} color="#c8b48c" />
      </Environment>

      <CameraRig />
      <AmbientField count={compact ? 110 : 260} />
      <HeroDossier compact={compact} />
      <SourcesConvergence compact={compact} />
      <ExtractionStage compact={compact} />
      <MultiAgentPipeline compact={compact} />
      <EvidenceVerification compact={compact} />
      <FinalReportAssembly compact={compact} />
    </Canvas>
  );
}

export default ResearchUniverse;
