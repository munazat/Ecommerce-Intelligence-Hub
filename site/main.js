// Hero animation: a "customer constellation".
// Five behavioural segments orbit as clusters. Some customers drift outward and turn red
// (lapsing); some of those are pulled back and turn teal (won back by a campaign).
// three.js (MIT) is loaded from a CDN via the import map in index.html.

import * as THREE from "three";

// Replace with a booking or email link for the contact button, e.g. "mailto:hello@example.com".
const CONTACT_URL = "";

const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function initReveal() {
  const targets = document.querySelectorAll(".section h2, .steps li, .card, .tier, .shot, .stat");
  targets.forEach((el) => el.classList.add("reveal"));
  if (!("IntersectionObserver" in window)) {
    targets.forEach((el) => el.classList.add("in"));
    return;
  }
  const io = new IntersectionObserver(
    (entries) => entries.forEach((e) => e.isIntersecting && (e.target.classList.add("in"), io.unobserve(e.target))),
    { threshold: 0.12 }
  );
  targets.forEach((el) => io.observe(el));
}

function dotTexture() {
  const size = 64;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d");
  const g = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  g.addColorStop(0, "rgba(255,255,255,1)");
  g.addColorStop(0.35, "rgba(255,255,255,0.85)");
  g.addColorStop(1, "rgba(255,255,255,0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  return new THREE.CanvasTexture(canvas);
}

function initConstellation() {
  const canvas = document.getElementById("constellation");
  if (!canvas) return;
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  } catch {
    return; // no WebGL: the gradient background stands on its own
  }
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 200);
  camera.position.set(0, 0, 34);

  const small = window.innerWidth < 700;
  const N = small ? 1100 : 2600;
  const centers = [
    [9, 3.5, 0], [15, -4, -4], [5, -6, 3], [18, 6, -6], [11, 0, 7],
  ].map(([x, y, z]) => new THREE.Vector3(small ? x - 7 : x + 5, y, z));
  const sizes = [0.18, 0.33, 0.08, 0.28, 0.13]; // share of customers per segment

  const base = new Float32Array(N * 3); // home position inside its cluster
  const pos = new Float32Array(N * 3);
  const col = new Float32Array(N * 3);
  const state = new Float32Array(N); // 0 home, >0 drifting out, <0 returning
  const phase = new Float32Array(N);
  const seg = new Uint8Array(N);
  const drift = [];

  const blue = new THREE.Color("#6aa8ff");
  const red = new THREE.Color("#e5484d");
  const teal = new THREE.Color("#4fd1b5");
  const tmp = new THREE.Color();

  let k = 0;
  for (let s = 0; s < centers.length; s++) {
    const count = s === centers.length - 1 ? N - k : Math.round(N * sizes[s]);
    const spread = 1.6 + sizes[s] * 6;
    for (let i = 0; i < count; i++, k++) {
      // gaussian-ish cloud
      const r = spread * Math.cbrt(Math.random()) * (0.6 + 0.4 * Math.random());
      const th = Math.random() * Math.PI * 2;
      const ph = Math.acos(2 * Math.random() - 1);
      base[k * 3] = centers[s].x + r * Math.sin(ph) * Math.cos(th);
      base[k * 3 + 1] = centers[s].y + r * Math.sin(ph) * Math.sin(th);
      base[k * 3 + 2] = centers[s].z + r * Math.cos(ph);
      pos.set(base.subarray(k * 3, k * 3 + 3), k * 3);
      seg[k] = s;
      phase[k] = Math.random() * Math.PI * 2;
      blue.toArray(col, k * 3);
      const away = new THREE.Vector3(base[k * 3], base[k * 3 + 1], base[k * 3 + 2]).sub(centers[s]).normalize();
      drift.push(away.lengthSq() > 0 ? away : new THREE.Vector3(1, 0, 0));
    }
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(col, 3));
  const material = new THREE.PointsMaterial({
    size: small ? 0.34 : 0.28,
    map: dotTexture(),
    vertexColors: true,
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    opacity: 0.95,
  });
  const points = new THREE.Points(geometry, material);
  scene.add(points);

  // faint links between nearby cluster centres
  const linkGeo = new THREE.BufferGeometry().setFromPoints(
    [[0, 1], [1, 3], [0, 4], [2, 4], [1, 4]].flatMap(([a, b]) => [centers[a], centers[b]])
  );
  scene.add(new THREE.LineSegments(linkGeo, new THREE.LineBasicMaterial({ color: 0x2a9d8f, transparent: true, opacity: 0.18 })));

  function resize() {
    const { clientWidth: w, clientHeight: h } = canvas;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  resize();
  window.addEventListener("resize", resize);

  const mouse = { x: 0, y: 0 };
  window.addEventListener("pointermove", (e) => {
    mouse.x = e.clientX / window.innerWidth - 0.5;
    mouse.y = e.clientY / window.innerHeight - 0.5;
  });

  let visible = true;
  new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(canvas);

  const clock = new THREE.Clock();
  function step(dt, t) {
    // start a few customers drifting each frame; some drifting ones get won back
    const starts = Math.max(1, Math.round(N * 0.0016));
    for (let i = 0; i < starts; i++) {
      const j = (Math.random() * N) | 0;
      if (state[j] === 0) state[j] = 0.0001;
    }
    for (let i = 0; i < N; i++) {
      const i3 = i * 3;
      const wobble = 0.12 * Math.sin(t * 0.8 + phase[i]);
      let out = 0;
      if (state[i] > 0) {
        state[i] += dt * 0.22;
        if (state[i] > 0.45 && Math.random() < 0.004) state[i] = -state[i]; // won back
        if (state[i] > 1.6) state[i] = 0; // lapsed: reappears as a new customer
        out = state[i];
        tmp.copy(blue).lerp(red, Math.min(1, state[i] * 1.6));
      } else if (state[i] < 0) {
        state[i] += dt * 0.35;
        if (state[i] >= 0) state[i] = 0;
        out = -state[i];
        tmp.copy(blue).lerp(teal, Math.min(1, out * 2.5));
      } else {
        tmp.copy(blue);
      }
      const d = drift[i];
      const dist = out * out * 9;
      pos[i3] = base[i3] + d.x * dist + wobble;
      pos[i3 + 1] = base[i3 + 1] + d.y * dist + wobble * 0.6;
      pos[i3 + 2] = base[i3 + 2] + d.z * dist;
      tmp.toArray(col, i3);
    }
    geometry.attributes.position.needsUpdate = true;
    geometry.attributes.color.needsUpdate = true;
  }

  function frame() {
    requestAnimationFrame(frame);
    if (!visible) return;
    const dt = Math.min(clock.getDelta(), 0.05);
    const t = clock.elapsedTime;
    step(dt, t);
    points.rotation.y = 0.12 * Math.sin(t * 0.07) + mouse.x * 0.25;
    points.rotation.x = mouse.y * 0.12;
    renderer.render(scene, camera);
  }

  if (reduceMotion) {
    // one still frame with a handful of drifting and recovered customers
    for (let i = 0; i < N; i += 23) state[i] = 0.4 + Math.random() * 0.8;
    for (let i = 7; i < N; i += 61) state[i] = -0.3;
    step(0, 0);
    renderer.render(scene, camera);
  } else {
    frame();
  }
}

if (CONTACT_URL) {
  const link = document.getElementById("contact-link");
  if (link) link.href = CONTACT_URL;
}
initReveal();
initConstellation();
