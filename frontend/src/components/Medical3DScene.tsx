import { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';

function hasWebGLSupport(): boolean {
  try {
    const c = document.createElement('canvas');
    return Boolean(c.getContext('webgl2') || c.getContext('webgl') || c.getContext('experimental-webgl'));
  } catch {
    return false;
  }
}

function createParticleTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 32;
  canvas.height = 32;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    const grad = ctx.createRadialGradient(16, 16, 1, 16, 16, 16);
    grad.addColorStop(0, 'rgba(207, 250, 254, 1)');
    grad.addColorStop(0.4, 'rgba(56, 189, 248, 0.75)');
    grad.addColorStop(1, 'rgba(56, 189, 248, 0)');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 32, 32);
  }
  const tex = new THREE.CanvasTexture(canvas);
  tex.needsUpdate = true;
  return tex;
}

function buildHexMolecule(colorHex: number): THREE.Group {
  const group = new THREE.Group();
  const atomGeo = new THREE.SphereGeometry(0.078, 12, 12);
  const atomMat = new THREE.MeshStandardMaterial({
    color: colorHex,
    emissive: colorHex,
    emissiveIntensity: 0.55,
    roughness: 0.22,
    metalness: 0.35,
  });
  const bondMat = new THREE.MeshStandardMaterial({
    color: 0xbae6fd,
    emissive: 0x0284c7,
    emissiveIntensity: 0.2,
    transparent: true,
    opacity: 0.7,
    roughness: 0.35,
  });
  const bondGeo = new THREE.CylinderGeometry(0.015, 0.015, 0.26, 6);

  const radius = 0.25;
  const pts: THREE.Vector3[] = [];
  for (let i = 0; i < 6; i += 1) {
    const angle = (i / 6) * Math.PI * 2;
    const p = new THREE.Vector3(Math.cos(angle) * radius, Math.sin(angle) * radius, 0);
    pts.push(p);
    const atom = new THREE.Mesh(atomGeo, atomMat);
    atom.position.copy(p);
    group.add(atom);
  }
  for (let i = 0; i < 6; i += 1) {
    const a = pts[i];
    const b = pts[(i + 1) % 6];
    const mid = new THREE.Vector3().addVectors(a, b).multiplyScalar(0.5);
    const bond = new THREE.Mesh(bondGeo, bondMat);
    bond.position.copy(mid);
    bond.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), new THREE.Vector3().subVectors(b, a).normalize());
    group.add(bond);
  }

  // Subtle central electron ring
  const orbit = new THREE.Mesh(
    new THREE.TorusGeometry(0.14, 0.006, 6, 28),
    new THREE.MeshBasicMaterial({ color: colorHex, transparent: true, opacity: 0.45 }),
  );
  orbit.rotation.x = Math.PI / 3;
  group.add(orbit);

  return group;
}

function buildHumanSilhouette(): { group: THREE.Group; core: THREE.Mesh; coreHalo: THREE.Mesh; coreLight: THREE.PointLight } {
  const group = new THREE.Group();

  const bodyMat = new THREE.MeshPhysicalMaterial({
    color: 0x0ea5e9,
    emissive: 0x075985,
    emissiveIntensity: 0.5,
    transparent: true,
    opacity: 0.24,
    roughness: 0.18,
    metalness: 0.12,
    transmission: 0.35,
    depthWrite: false,
  });
  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x38bdf8,
    wireframe: true,
    transparent: true,
    opacity: 0.26,
  });

  const addPart = (
    geo: THREE.BufferGeometry,
    pos: [number, number, number],
    rot?: [number, number, number],
    scale?: [number, number, number],
  ) => {
    const solid = new THREE.Mesh(geo, bodyMat);
    solid.position.set(...pos);
    if (rot) solid.rotation.set(...rot);
    if (scale) solid.scale.set(...scale);
    group.add(solid);

    const wire = new THREE.Mesh(geo, wireMat);
    wire.position.set(...pos);
    if (rot) wire.rotation.set(...rot);
    if (scale) {
      wire.scale.set(scale[0] * 1.012, scale[1] * 1.012, scale[2] * 1.012);
    } else {
      wire.scale.setScalar(1.012);
    }
    group.add(wire);
  };

  // Head & Neck
  addPart(new THREE.SphereGeometry(0.22, 18, 14), [0, 1.54, 0], undefined, [0.88, 1.08, 0.94]);
  addPart(new THREE.CylinderGeometry(0.075, 0.095, 0.22, 12), [0, 1.24, 0]);

  // Sculpted anatomical torso (shoulders -> ribcage -> tapered waist -> pelvis)
  const torsoProfile = [
    new THREE.Vector2(0.01, -0.44),
    new THREE.Vector2(0.21, -0.40),
    new THREE.Vector2(0.34, -0.26),
    new THREE.Vector2(0.26, -0.02),
    new THREE.Vector2(0.36, 0.26),
    new THREE.Vector2(0.41, 0.48),
    new THREE.Vector2(0.24, 0.58),
    new THREE.Vector2(0.10, 0.61),
  ];
  addPart(new THREE.LatheGeometry(torsoProfile, 18), [0, 0.54, 0], undefined, [1.0, 1.0, 0.64]);

  // Subtle ribcage & cranial scan rings for anatomical clarity
  const scanRingMat = new THREE.MeshBasicMaterial({ color: 0x67e8f9, transparent: true, opacity: 0.24 });
  [
    { y: 0.92, rx: 0.36, rz: 0.23 },
    { y: 0.76, rx: 0.34, rz: 0.22 },
    { y: 0.60, rx: 0.29, rz: 0.19 },
  ].forEach((r) => {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(r.rx, 0.006, 6, 36), scanRingMat);
    ring.position.set(0, r.y, 0);
    ring.rotation.x = Math.PI / 2;
    ring.scale.set(1, r.rz / r.rx, 1);
    group.add(ring);
  });

  // Subtle spinal column nodes
  const spineGeo = new THREE.SphereGeometry(0.028, 8, 8);
  const spineMat = new THREE.MeshStandardMaterial({
    color: 0x7dd3fc,
    emissive: 0x0ea5e9,
    emissiveIntensity: 0.6,
    transparent: true,
    opacity: 0.65,
  });
  for (let i = 0; i < 7; i += 1) {
    const node = new THREE.Mesh(spineGeo, spineMat);
    node.position.set(0, 0.26 + i * 0.13, -0.05);
    group.add(node);
  }

  // Shoulders, upper arms, elbows, forearms & hands
  const jointGeo = new THREE.SphereGeometry(0.088, 10, 10);
  const upperArmGeo = new THREE.CapsuleGeometry(0.075, 0.35, 4, 10);
  const forearmGeo = new THREE.CapsuleGeometry(0.062, 0.35, 4, 10);
  const handGeo = new THREE.SphereGeometry(0.058, 8, 8);
  ([-1, 1] as const).forEach((side) => {
    addPart(jointGeo, [side * 0.42, 1.02, 0]);
    addPart(upperArmGeo, [side * 0.48, 0.76, 0], [0, 0, side * 0.14]);
    addPart(new THREE.SphereGeometry(0.068, 8, 8), [side * 0.53, 0.52, 0.02]);
    addPart(forearmGeo, [side * 0.56, 0.26, 0.07], [-0.14, 0, side * 0.07]);
    addPart(handGeo, [side * 0.58, 0.0, 0.11], undefined, [0.72, 1.25, 0.48]);
  });

  // Hips, thighs, knees, calves & feet
  const hipGeo = new THREE.SphereGeometry(0.098, 10, 10);
  const thighGeo = new THREE.CapsuleGeometry(0.104, 0.44, 4, 10);
  const calfGeo = new THREE.CapsuleGeometry(0.08, 0.46, 4, 10);
  const footGeo = new THREE.CapsuleGeometry(0.058, 0.13, 4, 8);
  ([-1, 1] as const).forEach((side) => {
    addPart(hipGeo, [side * 0.18, 0.10, 0]);
    addPart(thighGeo, [side * 0.19, -0.22, 0], [0, 0, -side * 0.03]);
    addPart(new THREE.SphereGeometry(0.08, 8, 8), [side * 0.18, -0.54, 0.02]);
    addPart(calfGeo, [side * 0.18, -0.88, -0.01]);
    addPart(footGeo, [side * 0.18, -1.20, 0.06], [Math.PI / 2, 0, 0]);
  });

  // Glowing metabolic / pancreatic highlight
  const coreGeo = new THREE.SphereGeometry(0.125, 16, 16);
  const coreMat = new THREE.MeshStandardMaterial({
    color: 0x2dd4bf,
    emissive: 0x14b8a6,
    emissiveIntensity: 1.7,
    roughness: 0.15,
  });
  const core = new THREE.Mesh(coreGeo, coreMat);
  core.position.set(0.07, 0.46, 0.08);
  group.add(core);

  const coreHalo = new THREE.Mesh(
    new THREE.SphereGeometry(0.21, 16, 16),
    new THREE.MeshBasicMaterial({ color: 0x2dd4bf, transparent: true, opacity: 0.22, depthWrite: false }),
  );
  coreHalo.position.copy(core.position);
  group.add(coreHalo);

  const coreLight = new THREE.PointLight(0x2dd4bf, 2.2, 3.8);
  coreLight.position.copy(core.position);
  group.add(coreLight);

  group.position.y = -0.1;
  group.scale.setScalar(0.95);

  return { group, core, coreHalo, coreLight };
}

export function Medical3DScene() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [webglOk, setWebglOk] = useState<boolean>(() => hasWebGLSupport());

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !webglOk) return;

    const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ?? false;
    let renderer: THREE.WebGLRenderer | null = null;
    let frameId = 0;

    try {
      const width = Math.max(el.clientWidth, 280);
      const height = Math.max(el.clientHeight, 260);

      const scene = new THREE.Scene();
      scene.fog = new THREE.FogExp2(0x020617, 0.045);

      const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 50);
      camera.position.set(0, 0.12, 5.1);

      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
      renderer.setSize(width, height);
      renderer.toneMapping = THREE.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1.1;
      el.innerHTML = '';
      el.appendChild(renderer.domElement);

      const onContextLost = (e: Event) => {
        e.preventDefault();
        setWebglOk(false);
      };
      renderer.domElement.addEventListener('webglcontextlost', onContextLost);

      scene.add(new THREE.AmbientLight(0xcffafe, 0.65));
      scene.add(new THREE.HemisphereLight(0x7dd3fc, 0x082f49, 0.65));

      const keyLight = new THREE.DirectionalLight(0x38bdf8, 1.45);
      keyLight.position.set(3, 4, 4);
      scene.add(keyLight);

      const rimLight = new THREE.DirectionalLight(0x2dd4bf, 1.1);
      rimLight.position.set(-3.5, -1, -2.5);
      scene.add(rimLight);

      const root = new THREE.Group();
      scene.add(root);

      const { group: human, core, coreHalo, coreLight } = buildHumanSilhouette();
      root.add(human);

      // Orbital data rings
      const ringGeo = new THREE.TorusGeometry(1.48, 0.011, 8, 64);
      const ringMat = new THREE.MeshBasicMaterial({ color: 0x2dd4bf, transparent: true, opacity: 0.34 });
      const ring1 = new THREE.Mesh(ringGeo, ringMat);
      ring1.rotation.set(Math.PI / 2.6, 0.25, 0);
      root.add(ring1);

      const ring2 = new THREE.Mesh(
        new THREE.TorusGeometry(1.78, 0.009, 8, 64),
        new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.22 }),
      );
      ring2.rotation.set(-Math.PI / 3.2, -0.35, 0.2);
      root.add(ring2);

      // Floating glucose-like hexagonal molecules
      const molecules = [
        { mesh: buildHexMolecule(0x2dd4bf), base: new THREE.Vector3(-1.45, 0.85, 0.4), speed: 0.85 },
        { mesh: buildHexMolecule(0x38bdf8), base: new THREE.Vector3(1.5, -0.35, 0.3), speed: 1.05 },
        { mesh: buildHexMolecule(0x67e8f9), base: new THREE.Vector3(1.25, 1.05, -0.4), speed: 0.7 },
      ];
      molecules.forEach((m) => {
        m.mesh.position.copy(m.base);
        m.mesh.scale.setScalar(0.8);
        root.add(m.mesh);
      });

      // Floating glucose / biomarker particles with soft radial glow
      const particleTex = createParticleTexture();
      const count = 90;
      const positions = new Float32Array(count * 3);
      const baseYs = new Float32Array(count);
      for (let i = 0; i < count; i += 1) {
        positions[i * 3] = (Math.random() - 0.5) * 4.8;
        const y = (Math.random() - 0.5) * 3.8;
        positions[i * 3 + 1] = y;
        baseYs[i] = y;
        positions[i * 3 + 2] = (Math.random() - 0.5) * 2.4;
      }
      const partGeo = new THREE.BufferGeometry();
      partGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      const particles = new THREE.Points(
        partGeo,
        new THREE.PointsMaterial({
          color: 0x67e8f9,
          map: particleTex,
          size: 0.11,
          transparent: true,
          opacity: 0.78,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
        }),
      );
      root.add(particles);

      let targetX = 0;
      let targetY = 0;
      const onPointerMove = (e: PointerEvent) => {
        const rect = el.getBoundingClientRect();
        const nx = ((e.clientX - rect.left) / Math.max(rect.width, 1)) * 2 - 1;
        const ny = ((e.clientY - rect.top) / Math.max(rect.height, 1)) * 2 - 1;
        targetX = nx * 0.35;
        targetY = -ny * 0.18;
      };
      el.addEventListener('pointermove', onPointerMove);

      const ro = new ResizeObserver(() => {
        if (!renderer || !el) return;
        const w = Math.max(el.clientWidth, 240);
        const h = Math.max(el.clientHeight, 220);
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      });
      ro.observe(el);

      const clock = new THREE.Clock();
      let paused = document.hidden;
      const onVisibilityChange = () => {
        paused = document.hidden;
        if (!paused && !reducedMotion) {
          clock.getDelta();
          frameId = window.requestAnimationFrame(renderFrame);
        }
      };
      document.addEventListener('visibilitychange', onVisibilityChange);

      const renderFrame = () => {
        if (paused) return;
        const t = clock.getElapsedTime();
        if (!reducedMotion) {
          const desiredY = t * 0.16 + targetX;
          human.rotation.y += (desiredY - human.rotation.y) * 0.05;
          human.rotation.x += (targetY - human.rotation.x) * 0.05;
          human.position.y = -0.1 + Math.sin(t * 1.1) * 0.045;

          const pulse = 1 + Math.sin(t * 2.3) * 0.09;
          core.scale.setScalar(pulse);
          coreHalo.scale.setScalar(1 + Math.sin(t * 2.3) * 0.16);
          coreLight.intensity = 1.9 + Math.sin(t * 2.3) * 0.55;

          ring1.rotation.z = t * 0.22;
          ring2.rotation.z = -t * 0.16;
          particles.rotation.y = t * 0.05;

          const posAttr = partGeo.getAttribute('position') as THREE.BufferAttribute;
          for (let i = 0; i < count; i += 1) {
            posAttr.setY(i, baseYs[i] + Math.sin(t * 0.7 + i * 0.35) * 0.08);
          }
          posAttr.needsUpdate = true;

          molecules.forEach((m, idx) => {
            m.mesh.position.y = m.base.y + Math.sin(t * m.speed + idx) * 0.13;
            m.mesh.position.x = m.base.x + Math.cos(t * 0.5 + idx) * 0.06;
            m.mesh.rotation.x = t * 0.3 + idx;
            m.mesh.rotation.y = t * 0.4;
          });
        }
        renderer?.render(scene, camera);
        if (!reducedMotion) {
          frameId = window.requestAnimationFrame(renderFrame);
        }
      };
      renderFrame();

      return () => {
        window.cancelAnimationFrame(frameId);
        document.removeEventListener('visibilitychange', onVisibilityChange);
        el.removeEventListener('pointermove', onPointerMove);
        renderer?.domElement.removeEventListener('webglcontextlost', onContextLost);
        ro.disconnect();
        particleTex.dispose();
        scene.traverse((obj) => {
          if (obj instanceof THREE.Mesh || obj instanceof THREE.Points) {
            obj.geometry?.dispose();
            const mat = obj.material;
            if (Array.isArray(mat)) mat.forEach((m) => m.dispose());
            else mat?.dispose();
          }
        });
        renderer?.dispose();
      };
    } catch {
      setWebglOk(false);
    }
  }, [webglOk]);

  if (!webglOk) {
    return (
      <div className="flex h-full min-h-[260px] flex-col items-center justify-center rounded-2xl border border-cyan-500/20 bg-slate-900/60 p-6 text-center">
        <svg viewBox="0 0 120 190" className="h-44 w-28 text-cyan-400" fill="none" stroke="currentColor" strokeWidth="1.4">
          <ellipse cx="60" cy="26" rx="11" ry="13" className="fill-cyan-400/15" />
          <line x1="60" y1="39" x2="60" y2="46" />
          <path d="M37 52 C37 45, 83 45, 83 52 L75 84 L79 106 L41 106 L45 84 Z" className="fill-cyan-400/10" />
          <path d="M37 52 L27 80 L24 106" />
          <path d="M83 52 L93 80 L96 106" />
          <circle cx="64" cy="79" r="7" className="fill-teal-400/60 stroke-teal-300" />
          <line x1="48" y1="106" x2="46" y2="174" />
          <line x1="72" y1="106" x2="74" y2="174" />
        </svg>
        <p className="mt-2 text-[11px] text-cyan-200/80">Anatomical medical visualization (WebGL fallback)</p>
      </div>
    );
  }

  return <div ref={containerRef} className="h-full min-h-[280px] w-full cursor-grab active:cursor-grabbing" />;
}
