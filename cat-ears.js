/* ═══════════════════════════════════════════════════════════════════
   CAT EARS v2.0 — Face-Tracked Plush Ears
   MediaPipe FaceLandmarker · One-Euro · Spring physics · Particles
   Drop-in replacement. Auto-boots on DOM ready.
   ═══════════════════════════════════════════════════════════════════ */
'use strict';

/* ───────────── 0 · CONFIG ───────────── */
const CE_CONFIG = {
  model: {
    base: 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14',
    wasm: '/wasm',
    asset: 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
    numFaces: 1,
    blendshapes: true,
  },
  track: {
    holdMs: 350,
    snapMs: 350,
    maxLeadMs: 16,
    landmarkIds: [234, 454, 10, 152, 4, 206, 426], // sides, forehead, chin, nose, whisker pads
    filterXY: { minCutoff: 1.2, beta: 9 },
    filterZ:  { minCutoff: 0.7, beta: 5 },
  },
  physics: {
    stiffness: 240,   // in head-width units
    damping: 17,
    substeps: 4,
    maxLag: 0.16,
  },
  render: {
    beauty: 'brightness(1.15) contrast(0.92) saturate(1.15)',
    skinAlpha: 0.55,
    skinBlur: 4,
    showFace: false,   // whiskers / nose / blush
  },
  expression: {
    smoothRate: 10,
    heartRate: 0.9,   // hearts / second at full smile
    heartMax: 28,
  },
  twitch: { minMs: 2400, maxMs: 6800, durMs: 260 },
};

/* ───────────── 1 · MATH / UTILS ───────────── */
const TAU = Math.PI * 2;
const clamp = (v, lo, hi) => v < lo ? lo : v > hi ? hi : v;
const clamp01 = v => v < 0 ? 0 : v > 1 ? 1 : v;
const lerp = (a, b, t) => a + (b - a) * t;
const rnd = (a, b) => a + Math.random() * (b - a);
const damp = (cur, tgt, rate, dt) => lerp(cur, tgt, 1 - Math.exp(-rate * dt));

const V3 = {
  add: (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]],
  norm: a => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0]/l, a[1]/l, a[2]/l]; },
};

/* ───────────── 2 · ONE-EURO FILTER ───────────── */
class OneEuroFilter {
  constructor(minCutoff = 1.0, beta = 0.0) {
    this.minCutoff = minCutoff;
    this.beta = beta;
    this.x = null;
    this.v = 0;
  }
  _alpha(cutoff, dt) { return 1 / (1 + 1 / (TAU * cutoff * dt)); }
  step(x, dt) {
    if (this.x === null) { this.x = x; return x; }
    const instV = (x - this.x) / dt;
    this.v += (instV - this.v) * this._alpha(1, dt);
    const cutoff = this.minCutoff + this.beta * Math.abs(this.v);
    this.x += (x - this.x) * this._alpha(cutoff, dt);
    return this.x;
  }
  reset() { this.x = null; this.v = 0; }
}

/* ───────────── 3 · PUBLIC STATE ───────────── */
let catEarsOn = false;
let mode = 0;                       // 0 off · 1 cat · 2 bunny
let latestFace = null;              // { pose, lags, alpha, time, expression, mode }
let faceDetector = null;
let faceDetectorReady = false;
let lastLm = null;
let lastVideoTime = -1;
let lastDetectAt = 0, lastSeenAt = 0, lastFrameAt = 0, lastDetectTs = -1;
let fade = 0;
let twitch = { next: 0, start: 0, side: 1 };
const BEAUTY = CE_CONFIG.render.beauty;
let loopActive = false, rafId = 0;

const expression = { perk: 0, grump: 0, smile: 0, surprise: 0, blink: 0, mouthOpen: 0 };
let lastShapes = {};

/* ───────────── 4 · FILTERS & SPRINGS ───────────── */
let filters = null, springs = null;

function resetFilters() {
  const { filterXY, filterZ } = CE_CONFIG.track;
  filters = CE_CONFIG.track.landmarkIds.map(() => [
    new OneEuroFilter(filterXY.minCutoff, filterXY.beta),
    new OneEuroFilter(filterXY.minCutoff, filterXY.beta),
    new OneEuroFilter(filterZ.minCutoff, filterZ.beta),
  ]);
  springs = null;
}
resetFilters();

/* ───────────── 5 · SPRITE FACTORY ───────────── */
function createEarSprite(style) {
  const SS = 2;
  const SW = 300, PAD = 42;
  const H = Math.round(SW * style.aspect);
  const drawW = SW + PAD * 2, drawH = H + PAD * 2;
  const cv = document.createElement('canvas');
  cv.width = drawW * SS; cv.height = drawH * SS;
  const g = cv.getContext('2d');
  g.scale(SS, SS);
  g.lineCap = 'round';
  g.lineJoin = 'round';

  const cx = SW / 2 + PAD, baseY = PAD + H;

  // cubic-bezier half profile
  const CP = [
    [-style.foot, 0],
    [-style.belly, -0.5],
    [-style.belly * 0.62, -1.02],
    [0, -1],
  ];
  const bez = t => {
    const u = 1 - t;
    return [
      u*u*u*CP[0][0] + 3*u*u*t*CP[1][0] + 3*u*t*t*CP[2][0] + t*t*t*CP[3][0],
      u*u*u*CP[0][1] + 3*u*u*t*CP[1][1] + 3*u*t*t*CP[2][1] + t*t*t*CP[3][1],
    ];
  };
  const edge = (side, t, k = 1) => {
    const [bx, by] = bez(t);
    return [cx + side * k * SW * bx, baseY - H * ((1 - k) * 0.42 - k * by)];
  };
  const traceShape = k => {
    g.beginPath();
    const N = 36;
    for (let i = 0; i <= N; i++) {
      const [x, y] = edge(1, i / N, k);
      i === 0 ? g.moveTo(x, y) : g.lineTo(x, y);
    }
    for (let i = N; i >= 0; i--) {
      const [x, y] = edge(-1, i / N, k);
      g.lineTo(x, y);
    }
    g.closePath();
  };
  const furAngle = (x, y) => Math.atan2(y - (baseY - H * 0.45), x - cx);
  const furHair = (x, y, ang, len, color, width = 1.4, alpha = 1) => {
    g.strokeStyle = color; g.lineWidth = width; g.globalAlpha = alpha;
    g.beginPath(); g.moveTo(x, y);
    const bend = rnd(-0.45, 0.45);
    g.quadraticCurveTo(
      x + Math.cos(ang + bend) * len * 0.5, y + Math.sin(ang + bend) * len * 0.5,
      x + Math.cos(ang) * len, y + Math.sin(ang) * len);
    g.stroke();
    g.globalAlpha = 1;
  };

  // 1 · silhouette + soft shadow
  traceShape(1);
  g.fillStyle = style.fur; g.shadowColor = style.fur; g.shadowBlur = 18;
  g.fill(); g.shadowBlur = 0;

  // 2 · clipped interior
  g.save();
  traceShape(1); g.clip();

  const grad = g.createLinearGradient(cx, baseY - H, cx, baseY);
  grad.addColorStop(0, style.tipLight);
  grad.addColorStop(0.5, 'transparent');
  grad.addColorStop(1, style.baseShade);
  g.fillStyle = grad; g.fillRect(0, 0, drawW, drawH);

  // layered fur
  const layers = [
    { n: 900, len: [10, 22], colors: [style.shade, '#ffffff18'], w: 1.6 },
    { n: 700, len: [6, 16],  colors: [style.fur, '#ffffff10'],   w: 1.4 },
    { n: 400, len: [4, 10],  colors: ['#ffffff12'],             w: 1.2 },
  ];
  for (const L of layers) for (let i = 0; i < L.n; i++) {
    const x = rnd(0, drawW), y = rnd(0, drawH);
    furHair(x, y, -Math.PI/2 + rnd(-0.8, 0.8), rnd(...L.len),
            L.colors[(Math.random() * L.colors.length) | 0], L.w);
  }

  // base AO
  const ao = g.createRadialGradient(cx, baseY, 0, cx, baseY, SW * 0.7);
  ao.addColorStop(0, 'rgba(0,0,0,0.28)');
  ao.addColorStop(1, 'rgba(0,0,0,0)');
  g.fillStyle = ao; g.fillRect(0, 0, drawW, drawH);

  // rim light
  g.strokeStyle = 'rgba(255,255,255,0.22)'; g.lineWidth = SW * 0.02;
  g.beginPath();
  for (let i = 0; i <= 30; i++) {
    const [x, y] = edge(1, i / 30, 0.98);
    i === 0 ? g.moveTo(x, y) : g.lineTo(x, y);
  }
  g.stroke();
  g.restore();

  // 3 · inner ear
  traceShape(0.58);
  g.fillStyle = style.inner; g.shadowColor = style.inner; g.shadowBlur = 16;
  g.fill(); g.shadowBlur = 0;

  g.save();
  traceShape(0.58); g.clip();
  const inGrad = g.createLinearGradient(cx, baseY - H * 0.8, cx, baseY - H * 0.2);
  inGrad.addColorStop(0, 'rgba(255,255,255,0.15)');
  inGrad.addColorStop(0.6, 'rgba(0,0,0,0.05)');
  inGrad.addColorStop(1, 'rgba(0,0,0,0.18)');
  g.fillStyle = inGrad; g.fillRect(0, 0, drawW, drawH);

  if (style.glitter) {
    for (let i = 0; i < 800; i++) {
      g.fillStyle = `hsla(${rnd(315,350)},${rnd(70,100)}%,${rnd(45,95)}%,${rnd(0.5,1)})`;
      g.beginPath(); g.arc(rnd(0, drawW), rnd(0, drawH), rnd(1.2, 4.5), 0, TAU); g.fill();
    }
    for (let i = 0; i < 60; i++) {
      g.fillStyle = 'rgba(255,255,255,0.9)';
      g.beginPath(); g.arc(rnd(0, drawW), rnd(0, drawH), rnd(0.5, 1.5), 0, TAU); g.fill();
    }
  }
  g.restore();

  // 4 · inner fuzz
  for (let i = 0; i < 300; i++) {
    const side = i % 2 ? 1 : -1;
    const [x, y] = edge(side, rnd(0.05, 0.95), 0.58);
    furHair(x, y, furAngle(x, y) + rnd(-0.5, 0.5), rnd(6, 14), style.fur, 1.2, 0.9);
  }

  // 5 · outer fuzz
  for (const [k, n, len, alpha] of [[1, 900, 20, 0.95], [0.62, 280, 16, 0.85]]) {
    for (let i = 0; i < n; i++) {
      const side = i % 2 ? 1 : -1;
      const [x, y] = edge(side, Math.random(), k);
      const ang = furAngle(x, y) + rnd(-0.7, 0.7);
      furHair(x - Math.cos(ang) * 4, y - Math.sin(ang) * 4, ang, rnd(len * 0.4, len), style.fur, 1.3, alpha);
    }
  }

  // 6 · subtle outline
  traceShape(1); g.strokeStyle = 'rgba(0,0,0,0.08)'; g.lineWidth = 1.5; g.stroke();

  return { img: cv, logicalW: SW, logicalH: H, drawW, drawH, centerX: cx, baseY };
}

const STYLES = {
  1: { // cat
    a: 0.40, b: 0.10, w: 0.50, tilt: 0.38,
    aspect: 1.05, foot: 0.46, belly: 0.62,
    fur: '#f9b4cd', shade: '#ee8fb4aa', inner: '#e0508c',
    tipLight: 'rgba(255,255,255,0.35)', baseShade: 'rgba(120,40,80,0.15)',
    glitter: true,
  },
  2: { // bunny
    a: 0.23, b: 0.12, w: 0.40, tilt: 0.20,
    aspect: 2.5, foot: 0.30, belly: 0.66,
    fur: '#fbf8f4', shade: '#ddd3ccaa', inner: '#e884dc',
    tipLight: 'rgba(255,255,255,0.45)', baseShade: 'rgba(120,100,100,0.12)',
    glitter: false,
  },
};
for (const k of Object.keys(STYLES)) STYLES[k].sprite = createEarSprite(STYLES[k]);

/* ───────────── 6 · PARTICLE SYSTEM ───────────── */
class HeartParticles {
  constructor(max = CE_CONFIG.expression.heartMax) {
    this.max = max; this.parts = []; this.accum = 0;
  }
  spawn(x, y, o = {}) {
    if (this.parts.length >= this.max) return;
    this.parts.push({
      x, y,
      vx: o.vx ?? rnd(-0.015, 0.015),
      vy: o.vy ?? rnd(-0.11, -0.06),
      size: o.size ?? rnd(0.010, 0.022),
      rot: o.rot ?? rnd(-0.3, 0.3),
      rotV: o.rotV ?? rnd(-0.5, 0.5),
      life: 0, maxLife: o.maxLife ?? rnd(5, 9),
      alpha: o.alpha ?? rnd(0.45, 0.8),
      sway: o.sway ?? rnd(0.3, 1.2),
      phase: Math.random() * TAU,
    });
  }
  update(dt) {
    for (let i = this.parts.length - 1; i >= 0; i--) {
      const p = this.parts[i];
      p.life += dt; p.phase += dt * p.sway;
      p.x += (p.vx + Math.sin(p.phase) * 0.012) * dt;
      p.y += p.vy * dt; p.rot += p.rotV * dt;
      if (p.life >= p.maxLife || p.y < -0.08) this.parts.splice(i, 1);
    }
  }
  draw(c, vw, vh) {
    c.save();
    for (const p of this.parts) {
      const a = p.alpha * Math.min(1, p.life / 0.35) * Math.min(1, (p.maxLife - p.life) / 1.2);
      if (a <= 0.005) continue;
      const x = p.x * vw, y = p.y * vh, r = p.size * vh;
      c.save(); c.translate(x, y); c.rotate(p.rot); c.globalAlpha = a;
      c.fillStyle = '#ff9fbe'; c.shadowColor = '#fff'; c.shadowBlur = 10;
      c.beginPath();
      c.moveTo(0, r * 0.85);
      c.bezierCurveTo(-r * 1.9, -r * 0.35, -r * 0.55, -r * 1.55, 0, -r * 0.5);
      c.bezierCurveTo(r * 0.55, -r * 1.55, r * 1.9, -r * 0.35, 0, r * 0.85);
      c.fill(); c.restore();
    }
    c.restore();
  }
}
const hearts = new HeartParticles();

/* ───────────── 7 · STATUS EVENTS ───────────── */
const statusListeners = new Set();
function onStatus(fn) { statusListeners.add(fn); return () => statusListeners.delete(fn); }
function emitStatus(state, detail) {
  for (const fn of statusListeners) try { fn(state, detail); } catch {}
}
function setStatusText(msg, color) {
  if (typeof catEarsStatus !== 'undefined' && catEarsStatus) {
    catEarsStatus.textContent = msg;
    if (color) catEarsStatus.style.color = color;
  }
}

/* ───────────── 8 · FACE TRACKER ───────────── */
async function initFaceDetector() {
  if (initFaceDetector._started) return;
  initFaceDetector._started = true;
  try {
    setStatusText('Face tracker: loading…', '#999');
    const base = CE_CONFIG.model.base;
    const vision = await import(base);
    const files = await vision.FilesetResolver.forVisionTasks(base + CE_CONFIG.model.wasm);
    const create = delegate => vision.FaceLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: CE_CONFIG.model.asset, delegate },
      runningMode: 'VIDEO',
      numFaces: CE_CONFIG.model.numFaces,
      outputFaceBlendshapes: CE_CONFIG.model.blendshapes,
    });
    try { faceDetector = await create('GPU'); }
    catch (gpuErr) {
      console.warn('[cat-ears] GPU delegate failed, falling back to CPU:', gpuErr);
      faceDetector = await create('CPU');
    }
    faceDetectorReady = true;
    setStatusText('Face tracker: ready ✓', '#27ae60');
    emitStatus('ready');
  } catch (e) {
    console.error('[cat-ears] MediaPipe init failed:', e);
    faceDetectorReady = false;
    setStatusText('Face tracker: unavailable', '#e74c3c');
    emitStatus('error', e);
  }
}

function detectFace(now) {
  if (!faceDetector || !faceDetectorReady) return;
  const safeTs = Math.max(now, lastDetectTs + 1);
  lastDetectTs = safeTs;
  const result = faceDetector.detectForVideo(video, safeTs);
  const lm = result.faceLandmarks?.[0];
  if (!lm) return;

  lastLm = lm;
  const gap = (now - lastDetectAt) / 1000;
  if (gap > CE_CONFIG.track.snapMs / 1000) resetFilters();
  const dt = clamp(gap, 0.008, 0.1);

  CE_CONFIG.track.landmarkIds.forEach((id, i) => {
    const p = lm[id], fx = filters[i];
    fx[0].step(p.x, dt); fx[1].step(p.y, dt); fx[2].step(p.z, dt);
  });
  lastDetectAt = lastSeenAt = now;

  const shapes = {};
  const cats = result.faceBlendshapes?.[0]?.categories;
  if (cats) for (const s of cats) shapes[s.categoryName] = s.score;
  lastShapes = shapes;
}

/* ───────────── 9 · POSE + SPRINGS ───────────── */
function buildPose(now, vw, vh) {
  const lead = Math.min(now - lastDetectAt, CE_CONFIG.track.maxLeadMs) / 1000;
  const pts = filters.map(f => f.map((q, j) => (q.x + q.v * lead) * (j === 1 ? vh : vw)));
  const [L, R, top, chin] = pts;

  const o = V3.add(L, V3.add(R, L, -1), 0.5);
  const side = V3.add(R, L, -1);
  const W = Math.hypot(...side);
  const r = V3.norm(side);
  const up = V3.add(top, chin, -1);
  const u = V3.norm(V3.add(up, r, -V3.dot(up, r)));
  const f = V3.cross(r, u);
  const topH = V3.dot(V3.add(top, o, -1), u) / W;
  return { o, r, u, f, W, top: topH, pts };
}

const toWorld = (p, a, b, c) =>
  V3.add(V3.add(V3.add(p.o, p.r, a * p.W), p.u, b * p.W), p.f, c * p.W);

function stepEarSprings(pose, dt) {
  const W = pose.W;
  // targets in head-width units
  const targets = [-1, 1].map(s => {
    const w = toWorld(pose, s * 0.36, pose.top + 0.5, -0.12);
    return [w[0] / W, w[1] / W, w[2] / W];
  });
  if (!springs) springs = targets.map(t => ({ p: [...t], v: [0, 0, 0] }));

  const { stiffness, damping, substeps, maxLag } = CE_CONFIG.physics;
  const h = dt / substeps;

  return springs.map((s, i) => {
    for (let n = 0; n < substeps; n++) {
      for (let j = 0; j < 3; j++) {
        const a = (targets[i][j] - s.p[j]) * stiffness - s.v[j] * damping;
        s.v[j] += a * h; s.p[j] += s.v[j] * h;
      }
    }
    const d = [0, 0, 0];
    for (let j = 0; j < 3; j++) d[j] = s.p[j] - targets[i][j];
    const lr = V3.dot(d, pose.r), lu = V3.dot(d, pose.u);
    return [clamp(lr, -maxLag, maxLag), clamp(lu, -maxLag, maxLag)];
  });
}

/* ───────────── 10 · EXPRESSION ───────────── */
function updateExpression(dt) {
  const s = lastShapes;
  const r = CE_CONFIG.expression.smoothRate;
  const tPerk = clamp01((s.browInnerUp || 0) * 0.7 + ((s.mouthSmileLeft || 0) + (s.mouthSmileRight || 0)) * 0.25);
  const tGrump = clamp01(((s.browDownLeft || 0) + (s.browDownRight || 0)) * 0.5);
  const tSmile = clamp01(((s.mouthSmileLeft || 0) + (s.mouthSmileRight || 0)) * 0.5);
  const tSurp = clamp01(Math.max(s.jawOpen || 0, ((s.eyeWideLeft || 0) + (s.eyeWideRight || 0)) * 0.45));
  const tBlink = clamp01(((s.eyeBlinkLeft || 0) + (s.eyeBlinkRight || 0)) * 0.5);
  const tMouth = clamp01(s.jawOpen || 0);

  expression.perk = damp(expression.perk, tPerk, r, dt);
  expression.grump = damp(expression.grump, tGrump, r, dt);
  expression.smile = damp(expression.smile, tSmile, r, dt);
  expression.surprise = damp(expression.surprise, tSurp, r * 1.5, dt);
  expression.blink = damp(expression.blink, tBlink, r * 2, dt);
  expression.mouthOpen = damp(expression.mouthOpen, tMouth, r, dt);
}

/* ───────────── 11 · DRAWING ───────────── */
const glow = (c, x, y, r, rgb, a) => {
  const g = c.createRadialGradient(x, y, 0, x, y, r);
  g.addColorStop(0, `rgba(${rgb},${a})`);
  g.addColorStop(0.5, `rgba(${rgb},${a * 0.7})`);
  g.addColorStop(1, `rgba(${rgb},0)`);
  c.fillStyle = g; c.fillRect(x - r, y - r, r * 2, r * 2);
};

function onHead(c, p, at, draw) {
  c.save();
  c.translate(at[0], at[1]);
  c.transform(p.r[0] * p.W, p.r[1] * p.W, -p.u[0] * p.W, -p.u[1] * p.W, 0, 0);
  draw();
  c.restore();
}

const OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,
  152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];

function smoothSkin(c) {
  if (!lastLm || !video.videoWidth) return;
  const P = i => [lastLm[i].x * video.videoWidth, lastLm[i].y * video.videoHeight];
  c.save();
  c.beginPath();
  OVAL.forEach(i => c.lineTo(...P(i)));
  c.closePath();
  for (const [i, j] of [[33, 133], [362, 263], [61, 291]]) {
    const a = P(i), b = P(j), dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
    const x = (a[0] + b[0]) / 2, y = (a[1] + b[1]) / 2, ang = Math.atan2(dy, dx);
    c.moveTo(x + Math.cos(ang) * len * 0.75, y + Math.sin(ang) * len * 0.75);
    c.ellipse(x, y, len * 0.75, len * 0.45, ang, 0, TAU);
  }
  c.clip('evenodd');
  c.globalAlpha *= CE_CONFIG.render.skinAlpha;
  c.filter = BEAUTY + ` blur(${CE_CONFIG.render.skinBlur}px)`;
  c.drawImage(video, 0, 0);
  c.restore();
}

function drawEar(c, pose, side, lag, now) {
  const st = STYLES[mode];
  const sp = st.sprite;
  const age = (now - twitch.start) / CE_CONFIG.twitch.durMs;
  const flick = twitch.side === side && age > 0 && age < 1
    ? Math.sin(age * TAU) * 0.16 : 0;

  const droop = expression.blink * 0.22;
  const perk = expression.perk * 0.10 + expression.surprise * 0.18;
  const grump = expression.grump * 0.50;

  const tilt = side * (st.tilt + grump - perk * 0.15 + droop + flick) + lag[0] * 1.4;
  const stretch = 1 + perk * 0.12 - grump * 0.10 - droop * 0.30 + lag[1] * 0.5;

  const dir = (x, y, z) => [
    pose.r[0] * x + pose.u[0] * y + pose.f[0] * z,
    pose.r[1] * x + pose.u[1] * y + pose.f[1] * z,
  ];
  const R = dir(Math.cos(tilt), -Math.sin(tilt), -side * 0.25);
  const U = dir(Math.sin(tilt) * stretch, Math.cos(tilt) * stretch, 0);
  const base = toWorld(pose, side * st.a, pose.top + st.b, -0.12);
  const k = st.w / sp.logicalW;
  const W = pose.W;

  c.save();
  c.transform(R[0] * W, R[1] * W, -U[0] * W, -U[1] * W, base[0], base[1]);
  c.shadowColor = 'rgba(0,0,0,0.22)';
  c.shadowBlur = W * 0.055;
  c.drawImage(sp.img, -sp.centerX * k, -sp.baseY * k, sp.drawW * k, sp.drawH * k);
  c.restore();
}

function drawFaceDetails(c, p, time) {
  if (!CE_CONFIG.render.showFace) return;
  const bunny = mode === 2;
  const s = expression;

  for (const [pad, side] of [[p.pts[5], -1], [p.pts[6], 1]]) {
    onHead(c, p, pad, () => {
      const blush = 0.22 + s.smile * 0.20 + s.perk * 0.08;
      glow(c, side * 0.09, -0.01, 0.17, '255,110,140', blush);
      if (bunny) return;
      c.lineCap = 'round'; c.lineWidth = 0.007;
      c.strokeStyle = 'rgba(255,255,255,0.9)';
      const wiggle = Math.sin(time * 0.004 + side) * 0.01 + s.mouthOpen * 0.02;
      for (let i = -1; i <= 1; i++) {
        const y = i * 0.055 + wiggle;
        for (const d of [0, 0.045]) {
          c.beginPath();
          c.moveTo(side * 0.07, y + d);
          c.quadraticCurveTo(side * 0.16, y + d - 0.03, side * 0.23, y + d + i * 0.05);
          c.stroke();
        }
      }
    });
  }

  onHead(c, p, p.pts[4], () => {
    if (bunny) for (const x of [-0.075, 0.075, 0]) glow(c, x, 0.07, 0.13, '255,252,250', 1);
    const wiggle = s.mouthOpen * 0.01;
    c.save(); c.translate(0, -wiggle);
    c.beginPath();
    c.moveTo(0, 0.04);
    c.bezierCurveTo(-0.08, 0, -0.055, -0.04, 0, -0.028);
    c.bezierCurveTo(0.055, -0.04, 0.08, 0, 0, 0.04);
    c.fillStyle = bunny ? '#d970d0' : '#ffb3c6';
    c.fill();
    glow(c, -0.018, -0.012, 0.022, '255,255,255', 1);
    c.restore();
  });
}

function drawOverlay(c, w, h, face) {
  if (!face || !mode || !video.videoWidth) return;
  const { pose, lags } = face;
  c.save();
  c.scale(w / video.videoWidth, h / video.videoHeight);
  c.globalAlpha = face.alpha;
  smoothSkin(c);
  drawEar(c, pose, -1, lags[0], face.time);
  drawEar(c, pose, 1, lags[1], face.time);
  drawFaceDetails(c, pose, face.time);
  if (mode === 1) hearts.draw(c, video.videoWidth, video.videoHeight);
  c.restore();
}
function drawCatEars(c, w, h, face) { drawOverlay(c, w, h, face); }

/* ───────────── 12 · RENDER LOOP ───────────── */
function renderFrame(now) {
  const dt = Math.min(0.05, Math.max(0.001, (now - lastFrameAt) / 1000));
  lastFrameAt = now;

  const cv = typeof overlayCanvas !== 'undefined' ? overlayCanvas : null;
  const c = typeof overlayCtx !== 'undefined' ? overlayCtx : null;
  if (!c || !cv) return;

  c.clearRect(0, 0, cv.width, cv.height);
  hearts.update(dt);
  updateExpression(dt);

  if (!catEarsOn || !mode || !faceDetectorReady) return;
  if (typeof video === 'undefined' || !video || video.readyState < 2 || !video.videoWidth) return;

  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    try { detectFace(performance.now()); }
    catch (e) { console.warn('[cat-ears] detect error:', e); }
  }

  const t = performance.now();
  const seen = lastSeenAt && (t - lastSeenAt) < CE_CONFIG.track.holdMs;
  fade = damp(fade, seen ? 1 : 0, 12, dt);

  if (t > twitch.next) {
    twitch.start = t;
    twitch.side = Math.random() < 0.5 ? -1 : 1;
    twitch.next = t + rnd(CE_CONFIG.twitch.minMs, CE_CONFIG.twitch.maxMs);
  }

  if (lastSeenAt && fade > 0.01) {
    const pose = buildPose(t, video.videoWidth, video.videoHeight);
    const lags = stepEarSprings(pose, dt);
    latestFace = { pose, lags, alpha: fade, time: t, expression: { ...expression }, mode };
  } else {
    latestFace = null;
  }

  // hearts: spawn from smile intensity
  if (mode === 1) {
    const rate = CE_CONFIG.expression.heartRate * (0.25 + expression.smile * 1.6);
    hearts.accum += rate * dt;
    while (hearts.accum >= 1) {
      hearts.accum -= 1;
      const side = Math.random() < 0.5;
      hearts.spawn(side ? rnd(0.02, 0.2) : rnd(0.8, 0.98), 1.02,
                   { vy: rnd(-0.11, -0.06) });
    }
  }

  try { drawOverlay(c, cv.width, cv.height, latestFace); }
  catch (e) { console.warn('[cat-ears] draw error:', e); }
}

function overlayLoop(now) {
  rafId = 0;
  if (!loopActive) return;
  if (now - lastFrameAt < 4) return;   // dedupe double-scheduled rAFs
  renderFrame(now);
  if (loopActive) rafId = requestAnimationFrame(overlayLoop);
}
function startLoop() {
  if (loopActive) return;
  loopActive = true;
  if (!rafId) rafId = requestAnimationFrame(overlayLoop);
}
function stopLoop() {
  loopActive = false;
  if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
}

/* ───────────── 13 · BUTTON ───────────── */
function attachCatEarsButton() {
  if (attachCatEarsButton._attached) return;
  attachCatEarsButton._attached = true;
  if (typeof catEarsBtn === 'undefined' || !catEarsBtn) return;

  const labels = ['🐱 Cat Ears: Off', '🐱 Cat Ears: On', '🐰 Bunny: On'];
  catEarsBtn.addEventListener('click', () => setMode((mode + 1) % 3));
  function refresh() {
    catEarsBtn.textContent = labels[mode];
    catEarsBtn.classList.toggle('btn-primary', catEarsOn);
    catEarsBtn.classList.toggle('btn-secondary', !catEarsOn);
  }
  // expose for setMode()
  attachCatEarsButton._refresh = refresh;
  refresh();
}

/* ───────────── 14 · PUBLIC API ───────────── */
function setMode(next) {
  mode = ((next % 3) + 3) % 3;
  catEarsOn = mode > 0;
  if (typeof video !== 'undefined' && video) video.style.filter = catEarsOn ? BEAUTY : '';
  resetFilters();
  latestFace = null;
  fade = 0; lastSeenAt = 0; lastVideoTime = -1;
  if (typeof overlayCtx !== 'undefined' && overlayCtx && overlayCanvas)
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
  if (catEarsOn && !faceDetectorReady) {
    setStatusText('Face tracker: loading…', '#999');
  }
  if (attachCatEarsButton._refresh) attachCatEarsButton._refresh();
  emitStatus('mode', mode);
}
function toggleCatEars() { setMode(catEarsOn ? 0 : 1); }
function resetTracking() { resetFilters(); lastDetectTs = -1; }

function captureFrame() {
  if (!latestFace) return null;
  return { face: latestFace, canvas: overlayCanvas, video };
}
function composePhoto(w, h) {
  if (typeof video === 'undefined' || !video || !video.videoWidth) return null;
  const W = w || video.videoWidth, H = h || video.videoHeight;
  const cv = document.createElement('canvas');
  cv.width = W; cv.height = H;
  const g = cv.getContext('2d');
  g.drawImage(video, 0, 0, W, H);
  if (latestFace && mode) drawOverlay(g, W, H, latestFace);
  return cv;
}

/* ───────────── 15 · BOOT ───────────── */
let _booted = false;
function bootCatEars() {
  if (_booted) return;
  _booted = true;
  initFaceDetector();
  attachCatEarsButton();
  startLoop();
}

if (document.readyState === 'loading')
  document.addEventListener('DOMContentLoaded', bootCatEars);
else
  bootCatEars();

// Public namespace
const CatEars = {
  setMode, toggle: toggleCatEars,
  get mode() { return mode; },
  get on() { return catEarsOn; },
  get ready() { return faceDetectorReady; },
  get face() { return latestFace; },
  capture: captureFrame,
  composePhoto,
  onStatus,
  start: startLoop, stop: stopLoop,
  init: initFaceDetector,
  attach: attachCatEarsButton,
  reset: resetTracking,
};
try { window.CatEars = CatEars; } catch {}
