from pathlib import Path

code = r'''/* Cat Girl Beauty Filter — complete replacement
   Required HTML:
   <video id="video" autoplay muted playsinline></video>
   <canvas id="overlayCanvas"></canvas>
   <button id="catEarsBtn">Enable Cat Filter</button>
   <span id="catEarsStatus"></span>
   Optional: <div id="catGirlControls"></div>

   Load this file with <script src="cat-girl-filter.js" defer></script>
   Serve the page on HTTPS or localhost for camera access.
*/
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const video = $("video");
  const canvas = $("overlayCanvas");
  const button = $("catEarsBtn");
  const status = $("catEarsStatus");

  if (!video || !canvas || !button || !status) {
    console.error("[Cat Girl Filter] Missing required HTML elements.");
    return;
  }

  const ctx = canvas.getContext("2d", { alpha: true });
  if (!ctx) {
    status.textContent = "Canvas is not supported by this browser.";
    return;
  }

  const MP_BASE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
  const MODEL_URL =
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

  const state = {
    enabled: false,
    ready: false,
    detector: null,
    raf: 0,
    lastVideoTime: -1,
    lastDetectAt: 0,
    lastSeenAt: 0,
    lastFrameAt: 0,
    landmarks: null,
    face: null,
    fade: 0,
    mode: "cat",
    beauty: 0.72,
    blush: 0.72,
    sparkle: 0.45,
    ears: 0.9,
    twitch: { next: 0, start: 0, side: 1 },
    springs: null,
    filters: null,
    mood: { perk: 0, grump: 0 }
  };

  const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
  const rand = (a, b) => a + Math.random() * (b - a);
  const mix = (a, b, t) => a + (b - a) * t;

  /* ---------- FACE TRACKING ---------- */

  const TRACK_IDS = [234, 454, 10, 152, 4, 206, 426];

  class OneEuro {
    constructor(minCutoff = 1.25, beta = 8) {
      this.minCutoff = minCutoff;
      this.beta = beta;
      this.x = null;
      this.dx = 0;
    }
    alpha(cutoff, dt) {
      const tau = 1 / (2 * Math.PI * cutoff);
      return 1 / (1 + tau / Math.max(dt, 0.001));
    }
    step(value, dt) {
      if (this.x === null) {
        this.x = value;
        return value;
      }
      const derivative = (value - this.x) / Math.max(dt, 0.001);
      this.dx += (derivative - this.dx) * this.alpha(1, dt);
      const cutoff = this.minCutoff + this.beta * Math.abs(this.dx);
      this.x += (value - this.x) * this.alpha(cutoff, dt);
      return this.x;
    }
  }

  function resetFilters() {
    state.filters = TRACK_IDS.map(() => [
      new OneEuro(1.25, 8),
      new OneEuro(1.25, 8),
      new OneEuro(0.7, 4)
    ]);
    state.springs = null;
  }
  resetFilters();

  async function initFaceTracker() {
    try {
      status.textContent = "Loading face tracker…";
      const vision = await import(MP_BASE);
      const fileset = await vision.FilesetResolver.forVisionTasks(`${MP_BASE}/wasm`);

      const create = (delegate) => vision.FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: MODEL_URL, delegate },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFaceBlendshapes: true
      });

      try {
        state.detector = await create("GPU");
      } catch (gpuError) {
        console.warn("[Cat Girl Filter] GPU unavailable; using CPU.", gpuError);
        state.detector = await create("CPU");
      }

      state.ready = true;
      status.textContent = "Face tracker ready";
      status.style.color = "#48b879";
    } catch (error) {
      console.error("[Cat Girl Filter] Tracker failed:", error);
      status.textContent = "Could not load face tracker";
      status.style.color = "#e36b78";
      throw error;
    }
  }

  function detectFace(now) {
    if (!state.detector || video.readyState < 2) return;

    const result = state.detector.detectForVideo(video, now);
    const landmarks = result.faceLandmarks?.[0];
    if (!landmarks) return;

    const gap = state.lastDetectAt ? (now - state.lastDetectAt) / 1000 : 1 / 30;
    if (gap > 0.45) resetFilters();

    const dt = clamp(gap, 0.008, 0.1);
    TRACK_IDS.forEach((id, i) => {
      const p = landmarks[id];
      state.filters[i][0].step(p.x, dt);
      state.filters[i][1].step(p.y, dt);
      state.filters[i][2].step(p.z, dt);
    });

    state.landmarks = landmarks;
    state.lastDetectAt = now;
    state.lastSeenAt = now;

    const blendshapes = {};
    for (const item of result.faceBlendshapes?.[0]?.categories || []) {
      blendshapes[item.categoryName] = item.score;
    }

    state.mood.perk = mix(state.mood.perk, blendshapes.browInnerUp || 0, 0.22);
    const frown = ((blendshapes.browDownLeft || 0) +
      (blendshapes.browDownRight || 0)) / 2;
    state.mood.grump = mix(state.mood.grump, frown, 0.22);
  }

  /* ---------- HEAD POSE ---------- */

  const add3 = (a, b, k = 1) => [
    a[0] + b[0] * k,
    a[1] + b[1] * k,
    a[2] + b[2] * k
  ];
  const dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const norm3 = (a) => {
    const length = Math.hypot(...a) || 1;
    return a.map(v => v / length);
  };
  const cross3 = (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0]
  ];
  const toWorld = (p, x, y, z) =>
    add3(add3(add3(p.origin, p.right, x * p.width),
      p.up, y * p.width), p.forward, z * p.width);

  function makePose(now) {
    const lead = Math.min(now - state.lastDetectAt, 16) / 1000;
    const points = state.filters.map((filters, index) =>
      filters.map((filter, axis) => {
        const value = filter.x + filter.dx * lead;
        return value * (axis === 1 ? video.videoHeight : video.videoWidth);
      })
    );

    const [left, right, forehead, chin] = points;
    const origin = add3(left, add3(right, left, -1), 0.5);
    const side = add3(right, left, -1);
    const width = Math.hypot(...side);
    const rightAxis = norm3(side);
    const upVector = add3(forehead, chin, -1);
    const upAxis = norm3(add3(upVector, rightAxis, -dot3(upVector, rightAxis)));
    const forwardAxis = cross3(rightAxis, upAxis);

    return {
      origin,
      right: rightAxis,
      up: upAxis,
      forward: forwardAxis,
      width,
      top: dot3(add3(forehead, origin, -1), upAxis) / width,
      points
    };
  }

  /* ---------- FLUFFY CAT EARS ---------- */

  const SPRITE_SIZE = 280;
  const PAD = 36;

  function cubic(a, b, c, d, t) {
    const u = 1 - t;
    return u ** 3 * a + 3 * u * u * t * b +
      3 * u * t * t * c + t ** 3 * d;
  }

  function makeEarSprite() {
    const height = SPRITE_SIZE * 1.18;
    const sprite = document.createElement("canvas");
    sprite.width = SPRITE_SIZE + PAD * 2;
    sprite.height = height + PAD * 2;
    const g = sprite.getContext("2d");
    const half = [[-0.43, 0], [-0.63, -0.5], [-0.35, -1.02], [0, -1]];

    const edge = (side, t, scale = 1) => [
      sprite.width / 2 + side * scale * SPRITE_SIZE *
        cubic(...half.map(p => p[0]), t),
      PAD + height - height *
        ((1 - scale) * 0.42 - scale * cubic(...half.map(p => p[1]), t))
    ];

    const shape = (scale) => {
      g.beginPath();
      for (let i = 0; i <= 36; i++) g.lineTo(...edge(1, i / 36, scale));
      for (let i = 36; i >= 0; i--) g.lineTo(...edge(-1, i / 36, scale));
      g.closePath();
    };

    const strokeFur = (count, color, length, scale = 1) => {
      g.strokeStyle = color;
      g.lineWidth = 1.7;
      g.lineCap = "round";
      for (let i = 0; i < count; i++) {
        const side = i % 2 ? 1 : -1;
        const [x, y] = edge(side, Math.random(), scale);
        const angle = Math.atan2(y - (PAD + height * 0.58), x - sprite.width / 2);
        const len = rand(length * 0.45, length);
        g.beginPath();
        g.moveTo(x, y);
        g.quadraticCurveTo(
          x + Math.cos(angle + 0.4) * len * 0.5,
          y + Math.sin(angle + 0.4) * len * 0.5,
          x + Math.cos(angle) * len,
          y + Math.sin(angle) * len
        );
        g.stroke();
      }
    };

    shape(1);
    g.fillStyle = "#f6a9c6";
    g.shadowColor = "rgba(90,25,55,.25)";
    g.shadowBlur = 18;
    g.fill();
    g.shadowBlur = 0;

    g.save();
    g.clip();
    for (let i = 0; i < 1500; i++) {
      g.strokeStyle = Math.random() > 0.48 ?
        "rgba(255,255,255,.42)" : "rgba(190,90,130,.22)";
      g.lineWidth = rand(0.6, 1.5);
      const x = rand(0, sprite.width);
      const y = rand(0, sprite.height);
      g.beginPath();
      g.moveTo(x, y);
      g.lineTo(x + rand(-4, 4), y - rand(5, 15));
      g.stroke();
    }
    g.restore();

    shape(0.60);
    const inner = g.createLinearGradient(0, PAD, 0, height + PAD);
    inner.addColorStop(0, "#f8a9cc");
    inner.addColorStop(1, "#d94f91");
    g.fillStyle = inner;
    g.shadowColor = "rgba(180,45,105,.25)";
    g.shadowBlur = 12;
    g.fill();
    g.shadowBlur = 0;
    strokeFur(240, "rgba(255,235,245,.75)", 13, 0.61);

    return sprite;
  }

  const earSprite = makeEarSprite();

  function springOffsets(pose, dt) {
    const targets = [-1, 1].map(side =>
      toWorld(pose, side * 0.37, pose.top + 0.48, -0.12)
    );

    if (!state.springs) {
      state.springs = targets.map(p => ({ p: [...p], v: [0, 0, 0] }));
    }

    return state.springs.map((spring, i) => {
      for (let step = 0; step < 4; step++) {
        spring.v = spring.v.map((v, axis) =>
          v + ((targets[i][axis] - spring.p[axis]) * 250 - v * 17) * dt / 4
        );
        spring.p = add3(spring.p, spring.v, dt / 4);
      }

      const delta = add3(spring.p, targets[i], -1);
      const limit = v => clamp(v / pose.width, -0.16, 0.16);
      return [limit(dot3(delta, pose.right)), limit(dot3(delta, pose.up))];
    });
  }

  function drawEar(g, pose, side, lag, now) {
    const age = (now - state.twitch.start) / 250;
    const flick = state.twitch.side === side && age >= 0 && age <= 1 ?
      Math.sin(age * Math.PI * 2) * 0.15 : 0;

    const tilt = side * (0.30 + state.mood.grump * 0.35 -
      state.mood.perk * 0.10 + flick) + lag[0] * 1.3;
    const stretch = 1 + state.mood.perk * 0.08 -
      state.mood.grump * 0.12 + lag[1] * 0.45;

    const direction = (x, y, z) => [
      pose.right[0] * x + pose.up[0] * y + pose.forward[0] * z,
      pose.right[1] * x + pose.up[1] * y + pose.forward[1] * z
    ];

    const R = direction(Math.cos(tilt), -Math.sin(tilt), -side * 0.2);
    const U = direction(Math.sin(tilt) * stretch, Math.cos(tilt) * stretch, 0);
    const base = toWorld(pose, side * 0.40, pose.top + 0.10, -0.12);
    const scale = 0.48 * state.ears;

    g.save();
    g.transform(
      R[0] * pose.width, R[1] * pose.width,
      -U[0] * pose.width, -U[1] * pose.width,
      base[0], base[1]
    );
    g.drawImage(
      earSprite,
      -earSprite.width * scale / 2,
      -(earSprite.height - PAD) * scale,
      earSprite.width * scale,
      earSprite.height * scale
    );
    g.restore();
  }

  /* ---------- MAKEUP AND BEAUTY ---------- */

  function landmark(id) {
    const p = state.landmarks?.[id];
    if (!p) return null;
    return { x: p.x * video.videoWidth, y: p.y * video.videoHeight };
  }

  function radialGlow(g, x, y, radius, color, opacity) {
    const gradient = g.createRadialGradient(x, y, 0, x, y, radius);
    gradient.addColorStop(0, `rgba(${color},${opacity})`);
    gradient.addColorStop(0.55, `rgba(${color},${opacity * 0.48})`);
    gradient.addColorStop(1, `rgba(${color},0)`);
    g.fillStyle = gradient;
    g.fillRect(x - radius, y - radius, radius * 2, radius * 2);
  }

  function drawMakeup(g) {
    if (!state.landmarks) return;
    const w = video.videoWidth;
    const h = video.videoHeight;
    const amount = state.blush;

    g.save();

    // Diffused cheek and nose blush.
    const leftCheek = landmark(117);
    const rightCheek = landmark(346);
    const nose = landmark(4);

    if (leftCheek && rightCheek) {
      radialGlow(g, leftCheek.x, leftCheek.y, w * 0.105,
        "255,105,153", 0.36 * amount);
      radialGlow(g, rightCheek.x, rightCheek.y, w * 0.105,
        "255,105,153", 0.36 * amount);
    }
    if (nose) {
      radialGlow(g, nose.x, nose.y + w * 0.018, w * 0.065,
        "255,115,150", 0.30 * amount);
    }

    // Fine freckles.
    if (leftCheek && rightCheek) {
      g.fillStyle = `rgba(165,83,93,${0.38 * amount})`;
      for (const cheek of [leftCheek, rightCheek]) {
        for (let i = 0; i < 5; i++) {
          const x = cheek.x + (i - 2) * w * 0.012;
          const y = cheek.y + (i % 2) * w * 0.009;
          g.beginPath();
          g.arc(x, y, Math.max(1, w * 0.0016), 0, Math.PI * 2);
          g.fill();
        }
      }
    }

    // Subtle upper-lash definition following the eye contour.
    const drawLiner = (ids) => {
      const points = ids.map(landmark);
      if (points.some(p => !p)) return;

      g.beginPath();
      points.forEach((p, i) => i ? g.lineTo(p.x, p.y) : g.moveTo(p.x, p.y));
      g.strokeStyle = "rgba(48,28,40,.76)";
      g.lineWidth = Math.max(1.2, w * 0.0027);
      g.lineCap = "round";
      g.lineJoin = "round";
      g.stroke();

      const a = points[points.length - 2];
      const b = points[points.length - 1];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      g.beginPath();
      g.moveTo(b.x, b.y);
      g.quadraticCurveTo(
        b.x + dx * 0.22,
        b.y + dy * 0.22 - w * 0.012,
        b.x + dx * 0.42,
        b.y + dy * 0.42 - w * 0.008
      );
      g.stroke();
    };

    drawLiner([33, 160, 158, 133]);
    drawLiner([362, 385, 387, 263]);

    // Natural eye catchlights, positioned from iris landmarks.
    for (const id of [468, 473]) {
      const eye = landmark(id);
      if (!eye) continue;
      g.save();
      g.shadowColor = "white";
      g.shadowBlur = w * 0.008;
      g.fillStyle = "rgba(255,255,255,.88)";
      g.beginPath();
      g.arc(eye.x, eye.y, Math.max(1.5, w * 0.003), 0, Math.PI * 2);
      g.fill();
      g.restore();
    }

    // Tiny lip-gloss glint. This adds shine without painting over the lips.
    const upperLip = landmark(13);
    if (upperLip) {
      g.strokeStyle = "rgba(255,255,255,.65)";
      g.lineWidth = Math.max(1, w * 0.002);
      g.lineCap = "round";
      g.beginPath();
      g.moveTo(upperLip.x - w * 0.012, upperLip.y);
      g.quadraticCurveTo(upperLip.x, upperLip.y - w * 0.006,
        upperLip.x + w * 0.012, upperLip.y);
      g.stroke();
    }

    g.restore();
  }

  function drawCatNoseAndWhiskers(g, pose) {
    const nosePoint = pose.points[4];
    const origin = [nosePoint[0], nosePoint[1]];
    const scale = pose.width;

    g.save();
    g.translate(origin[0], origin[1]);
    g.transform(
      pose.right[0] * scale, pose.right[1] * scale,
      -pose.up[0] * scale, -pose.up[1] * scale, 0, 0
    );

    // Small soft pink nose.
    g.fillStyle = "rgba(255,145,177,.9)";
    g.beginPath();
    g.moveTo(0, 0.035);
    g.bezierCurveTo(-0.075, -0.005, -0.055, -0.045, 0, -0.025);
    g.bezierCurveTo(0.055, -0.045, 0.075, -0.005, 0, 0.035);
    g.fill();

    // Fine whiskers on both sides.
    g.strokeStyle = "rgba(255,245,250,.82)";
    g.lineWidth = 0.004;
    g.lineCap = "round";
    for (const side of [-1, 1]) {
      for (let i = 0; i < 3; i++) {
        const y = 0.035 + i * 0.035;
        g.beginPath();
        g.moveTo(side * 0.045, y);
        g.quadraticCurveTo(side * 0.13, y - 0.025, side * 0.23, y + (i - 1) * 0.025);
        g.stroke();
      }
    }
    g.restore();
  }

  /* ---------- PARTICLES ---------- */

  function drawSparkles(g, now) {
    if (state.sparkle <= 0) return;
    const w = canvas.width;
    const h = canvas.height;
    g.save();
    for (let i = 0; i < 11; i++) {
      const phase = now / 1300 + i * 1.7;
      const x = ((i * 0.137 + 0.04) % 0.92 + 0.04) * w;
      const y = (0.15 + (i * 0.173) % 0.72) * h +
        Math.sin(phase) * h * 0.012;
      const radius = (2.0 + (i % 3)) * state.sparkle;
      const alpha = (0.25 + 0.35 * (0.5 + 0.5 * Math.sin(phase))) *
        state.sparkle;

      g.globalAlpha = alpha;
      g.strokeStyle = "#fff4fa";
      g.lineWidth = Math.max(1, radius * 0.35);
      g.beginPath();
      g.moveTo(x - radius, y);
      g.lineTo(x + radius, y);
      g.moveTo(x, y - radius);
      g.lineTo(x, y + radius);
      g.stroke();
    }
    g.restore();
  }

  /* ---------- COMPOSITOR ---------- */

  function drawOverlay(now, dt) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!state.enabled || !state.face || !state.landmarks) return;

    const pose = state.face.pose;
    const lags = state.face.lags;
    const scaleX = canvas.width / video.videoWidth;
    const scaleY = canvas.height / video.videoHeight;

    ctx.save();
    ctx.scale(scaleX, scaleY);
    ctx.globalAlpha = state.fade;

    drawMakeup(ctx);

    if (state.mode === "cat") {
      drawEar(ctx, pose, -1, lags[0], now);
      drawEar(ctx, pose, 1, lags[1], now);
      drawCatNoseAndWhiskers(ctx, pose);
    }

    drawSparkles(ctx, now);
    ctx.restore();
  }

  function resizeCanvas() {
    const width = video.videoWidth || video.clientWidth || 640;
    const height = video.videoHeight || video.clientHeight || 480;
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
  }

  /* ---------- BEAUTY PREVIEW ---------- */

  function applyBeauty() {
    const v = state.beauty;
    video.style.filter = state.enabled ?
      `brightness(${1 + 0.10 * v}) contrast(${1 - 0.055 * v}) saturate(${1 + 0.12 * v})` :
      "";
  }

  /* ---------- CAMERA AND RENDER LOOP ---------- */

  async function startCamera() {
    if (video.srcObject) {
      await video.play().catch(() => {});
      return;
    }

    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera access requires HTTPS or localhost.");
    }

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: "user",
        width: { ideal: 1280 },
        height: { ideal: 720 },
        frameRate: { ideal: 30, max: 60 }
      }
    });

    video.srcObject = stream;
    video.muted = true;
    video.playsInline = true;
    await video.play();
  }

  function render(now) {
    if (!state.raf) return;

    const dt = state.lastFrameAt ?
      Math.min(0.05, (now - state.lastFrameAt) / 1000) : 1 / 60;
    state.lastFrameAt = now;

    if (state.enabled && state.ready && video.readyState >= 2) {
      resizeCanvas();

      if (video.currentTime !== state.lastVideoTime) {
        state.lastVideoTime = video.currentTime;
        try {
          detectFace(now);
        } catch (error) {
          console.warn("[Cat Girl Filter] Face detection frame skipped:", error);
        }
      }

      const faceVisible = state.lastSeenAt &&
        now - state.lastSeenAt < 350;

      state.fade = mix(state.fade, faceVisible ? 1 : 0,
        Math.min(1, dt * 11));

      if (now > state.twitch.next) {
        state.twitch = {
          start: now,
          side: Math.random() < 0.5 ? -1 : 1,
          next: now + rand(2600, 6500)
        };
      }

      if (state.lastSeenAt && state.fade > 0.01) {
        const pose = makePose(now);
        state.face = {
          pose,
          lags: springOffsets(pose, dt)
        };
      } else {
        state.face = null;
      }

      drawOverlay(now, dt);
    } else {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    }

    state.raf = requestAnimationFrame(render);
  }

  /* ---------- CONTROLS ---------- */

  function setEnabled(enabled) {
    state.enabled = enabled;
    button.textContent = enabled ? "🐱 Cat Filter: ON" : "Enable Cat Filter";
    button.classList.toggle("btn-primary", enabled);
    button.classList.toggle("btn-secondary", !enabled);

    state.lastSeenAt = 0;
    state.lastVideoTime = -1;
    state.fade = 0;
    state.face = null;
    state.landmarks = null;
    resetFilters();
    applyBeauty();

    if (!enabled) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      status.textContent = "Filter off";
    } else {
      status.textContent = state.ready ? "Cat filter active" : "Loading tracker…";
    }
  }

  function addSlider(container, label, key, min, max, step) {
    const wrapper = document.createElement("label");
    wrapper.style.cssText =
      "display:grid;gap:5px;margin:10px 0;color:#f8eaf1;font:13px sans-serif";

    const title = document.createElement("span");
    title.textContent = `${label}: ${state[key].toFixed(2)}`;

    const input = document.createElement("input");
    input.type = "range";
    input.min = min;
    input.max = max;
    input.step = step;
    input.value = state[key];
    input.addEventListener("input", () => {
      state[key] = Number(input.value);
      title.textContent = `${label}: ${state[key].toFixed(2)}`;
      if (key === "beauty") applyBeauty();
    });

    wrapper.append(title, input);
    container.appendChild(wrapper);
  }

  function buildControls() {
    let container = $("catGirlControls");
    if (!container) {
      container = document.createElement("div");
      container.id = "catGirlControls";
      button.insertAdjacentElement("afterend", container);
    }

    container.style.cssText +=
      ";max-width:320px;padding:12px;border-radius:14px;background:rgba(45,20,35,.88);";

    addSlider(container, "Beauty", "beauty", 0, 1, 0.01);
    addSlider(container, "Blush", "blush", 0, 1, 0.01);
    addSlider(container, "Sparkles", "sparkle", 0, 1, 0.01);
    addSlider(container, "Ear size", "ears", 0.3, 1.4, 0.01);

    const capture = document.createElement("button");
    capture.type = "button";
    capture.textContent = "📸 Capture filtered photo";
    capture.style.cssText =
      "margin-top:8px;padding:10px 14px;border:0;border-radius:10px;background:#e77eaa;color:white;font-weight:600;cursor:pointer";
    capture.addEventListener("click", capturePhoto);
    container.appendChild(capture);
  }

  function capturePhoto() {
    if (!video.videoWidth || !video.videoHeight) {
      status.textContent = "Camera is not ready yet.";
      return;
    }

    const output = document.createElement("canvas");
    output.width = video.videoWidth;
    output.height = video.videoHeight;
    const out = output.getContext("2d");

    out.filter = state.enabled ?
      `brightness(${1 + 0.10 * state.beauty}) contrast(${1 - 0.055 * state.beauty}) saturate(${1 + 0.12 * state.beauty})` :
      "none";
    out.drawImage(video, 0, 0, output.width, output.height);
    out.filter = "none";

    if (state.enabled) {
      // Render the current overlay at the camera's native resolution.
      const overlay = document.createElement("canvas");
      overlay.width = output.width;
      overlay.height = output.height;
      const overlayContext = overlay.getContext("2d");
      drawOverlayToContext(overlayContext, output.width, output.height);
      out.drawImage(overlay, 0, 0);
    }

    output.toBlob(blob => {
      if (!blob) {
        status.textContent = "Could not create photo.";
        return;
      }
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = `cat-girl-${Date.now()}.png`;
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1500);
      status.textContent = "Photo saved!";
    }, "image/png");
  }

  function drawOverlayToContext(g, width, height) {
    if (!state.face || !state.landmarks) return;
    g.save();
    g.scale(width / video.videoWidth, height / video.videoHeight);
    g.globalAlpha = state.fade;
    drawMakeup(g);

    if (state.mode === "cat") {
      drawEar(g, state.face.pose, -1, state.face.lags[0], performance.now());
      drawEar(g, state.face.pose, 1, state.face.lags[1], performance.now());
      drawCatNoseAndWhiskers(g, state.face.pose);
    }

    drawSparkles(g, performance.now());
    g.restore();
  }

  /* ---------- STARTUP ---------- */

  async function init() {
    button.addEventListener("click", async () => {
      if (!state.ready) {
        status.textContent = "Please wait for the face tracker to load.";
        return;
      }
      setEnabled(!state.enabled);
    });

    buildControls();

    try {
      await startCamera();
      await initFaceTracker();
      applyBeauty();

      if (!state.raf) {
        state.raf = requestAnimationFrame(render);
      }

      status.textContent = "Camera ready — enable the cat filter!";
    } catch (error) {
      console.error("[Cat Girl Filter] Startup error:", error);
      status.textContent = error.message || "Could not start camera.";
      status.style.color = "#e36b78";
    }
  }

  init();

  // Optional public controls for other scripts on the page.
  window.catGirlFilter = {
    enable: () => setEnabled(true),
    disable: () => setEnabled(false),
    capture: capturePhoto,
    setBeauty: value => {
      state.beauty = clamp(Number(value));
      applyBeauty();
    },
    setBlush: value => { state.blush = clamp(Number(value)); },
    setSparkles: value => { state.sparkle = clamp(Number(value)); }
  };

  window.addEventListener("beforeunload", () => {
    if (state.raf) cancelAnimationFrame(state.raf);
    const stream = video.srcObject;
    if (stream?.getTracks) stream.getTracks().forEach(track => track.stop());
    state.detector?.close?.();
  });
})();
'''
path = Path("/mnt/data/cat-girl-filter.js")
path.write_text(code, encoding="utf-8")
print(f"Created {path} ({len(code.splitlines())} lines, {path.stat().st_size} bytes)")
