/* ---------- CAT EARS STATE ---------- */
let catEarsOn = false;
let latestFace = null;          // what drawCatEars() renders (also usable for photo capture)
let faceDetector = null;        // MediaPipe FaceLandmarker (478 points + expressions)
let faceDetectorReady = false;
let lastVideoTime = -1, lastDetectAt = 0, lastSeenAt = 0, lastFrameAt = 0;
let fade = 0, twitch = { next: 0, start: 0, side: 1 };
const HOLD_MS = 350;
const mood = { perk: 0, grump: 0 };
const light = { amb: 1, dir: 0, at: 0 };
const lightCanvas = document.createElement('canvas');
lightCanvas.width = lightCanvas.height = 8;
const lightCtx = lightCanvas.getContext('2d', { willReadFrequently: true });

/* ---------- TUNING (units = face widths) ---------- */
const CFG = { earSpread: 0.36, earLift: 0.14, earBack: -0.12, earHalfW: 0.24, earH: 0.52 };

/* ---------- TRACKER ---------- */
async function initFaceDetector() {
    try {
        catEarsStatus.textContent = 'Face tracker: loading…';
        const base = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
        const vision = await import(base);
        const files = await vision.FilesetResolver.forVisionTasks(base + "/wasm");
        const create = delegate => vision.FaceLandmarker.createFromOptions(files, {
            baseOptions: {
                modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                delegate
            },
            runningMode: "VIDEO",
            numFaces: 1,
            outputFaceBlendshapes: true
        });
        try { faceDetector = await create("GPU"); }
        catch { faceDetector = await create("CPU"); }
        faceDetectorReady = true;
        catEarsStatus.textContent = 'Face tracker: ready ✓';
        catEarsStatus.style.color = '#27ae60';
    } catch (e) {
        console.error('[cat-ears] MediaPipe failed to load:', e);
        catEarsStatus.textContent = 'Face tracker: unavailable';
        catEarsStatus.style.color = '#e74c3c';
    }
}

/* ---------- ONE EURO FILTER (steady when still, fast when moving) ---------- */
const alphaFor = (cutoff, dt) => 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));
class OneEuro {
    constructor(minCut, beta) { this.minCut = minCut; this.beta = beta; this.x = null; this.v = 0; }
    step(x, dt) {
        if (this.x === null) return (this.x = x);
        this.v += ((x - this.x) / dt - this.v) * alphaFor(1, dt);
        this.x += (x - this.x) * alphaFor(this.minCut + this.beta * Math.abs(this.v), dt);
        return this.x;
    }
}
// sides, forehead, chin, nose tip, both whisker pads
const IDS = [234, 454, 10, 152, 4, 206, 426];
let filters = null, springs = null;
function resetTracking() {
    filters = IDS.map(() => [new OneEuro(1.2, 9), new OneEuro(1.2, 9), new OneEuro(0.7, 5)]);
    springs = null;
}
resetTracking();

/* ---------- VECTOR MATH ---------- */
const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const norm = a => { const l = Math.hypot(...a) || 1; return a.map(v => v / l); };
const cross = (a, b) => [a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]];
const toWorld = (p, a, b, c) => add(add(add(p.o, p.r, a * p.W), p.u, b * p.W), p.f, c * p.W);

// build a 3D head basis, predicting slightly ahead to hide camera latency
function makePose(now, vw, vh) {
    const lead = Math.min(now - lastDetectAt, 45) / 1000;
    const pts = filters.map(f => f.map((q, i) => (q.x + q.v * lead) * (i === 1 ? vh : vw)));
    const [L, R, top, chin] = pts;
    const o = add(L, add(R, L, -1), 0.5);
    const side = add(R, L, -1);
    const W = Math.hypot(...side);
    const r = norm(side);
    const up = add(top, chin, -1);
    const u = norm(add(up, r, -dot(up, r)));
    const f = cross(r, u);                     // points out of the face
    return { o, r, u, f, W, top: dot(add(top, o, -1), u) / W, pts };
}

/* ---------- FUR (generated once, re-projected every frame) ---------- */
const rnd = (a, b) => a + Math.random() * (b - a);
const STRANDS = Array.from({ length: 1300 }, (_, i) => {
    const edge = i % 3 === 0;
    const t = 1 - Math.sqrt(Math.random());
    const s = edge ? Math.sign(Math.random() - 0.5) * rnd(0.82, 1) : rnd(-1, 1);
    const len = rnd(0.05, 0.13) * (edge ? 1.2 : 1);
    const q = Math.random();
    return { s, t, s2: s + s * len * 2, t2: t + len * 1.5, shade: q < 0.35 ? 0 : q < 0.7 ? 1 : q < 0.92 ? 2 : 3 };
});
const WISPS = Array.from({ length: 80 }, (_, i) => {
    const s = (i % 2 ? 1 : -1) * rnd(0.45, 0.72), t = rnd(0.06, 0.5);
    return { s, t, s2: s * rnd(0.1, 0.55), t2: t + rnd(0.12, 0.3) };
});

/* ---------- 3D EAR ---------- */
function makeEar(pose, side, lag, now) {
    const age = (now - twitch.start) / 260;
    const flick = twitch.side === side && age > 0 && age < 1 ? Math.sin(age * Math.PI * 2) * 0.18 : 0;
    const tilt = side * (0.28 + mood.grump * 0.7 - mood.perk * 0.12 + flick);
    const turn = side * 0.35;
    const R0 = [Math.cos(tilt), -Math.sin(tilt), 0];
    const U = [Math.sin(tilt), Math.cos(tilt), 0];
    const R = [R0[0] * Math.cos(turn), R0[1] * Math.cos(turn), -Math.sin(turn)];
    const F = [R0[0] * Math.sin(turn), R0[1] * Math.sin(turn), Math.cos(turn)];
    const base = [side * CFG.earSpread, pose.top + CFG.earLift, CFG.earBack];
    const stretch = 1 + mood.perk * 0.12 - mood.grump * 0.2;

    const at = (s, t, dz = 0) => {
        const half = CFG.earHalfW * Math.pow(Math.max(0, 1 - t), 0.75) * (1 + 0.35 * t);
        const x = s * half, y = t * CFG.earH * stretch;
        const z = 0.11 * s * s * (1 - t) - (0.06 + mood.grump * 0.12) * t * t + dz;
        const a = base[0] + R[0]*x + U[0]*y + F[0]*z + lag[0] * t * t;
        const b = base[1] + R[1]*x + U[1]*y + F[1]*z + lag[1] * t * t;
        const c = base[2] + R[2]*x + U[2]*y + F[2]*z;
        const w = toWorld(pose, a, b, c);
        return [w[0], w[1]];
    };
    const facing = add(add([0, 0, 0], pose.r, F[0]), add(pose.u, pose.f, 0), F[1]);
    const front = add(facing, pose.f, F[2])[2] < 0;
    return { at, front, side, depth: toWorld(pose, ...base)[2] };
}

function outline(c, ear, sMax, t0, t1) {
    c.beginPath();
    for (let i = 0; i <= 12; i++) c.lineTo(...ear.at(-sMax, t0 + (t1 - t0) * i / 12));
    for (let i = 12; i >= 0; i--) c.lineTo(...ear.at(sMax, t0 + (t1 - t0) * i / 12));
    c.closePath();
}

// horizontal gradient so one side catches the room light
function lit(c, ear, hue, sat, L, a = 1) {
    const g = c.createLinearGradient(...ear.at(-1, 0.3), ...ear.at(1, 0.3));
    const col = k => `hsla(${hue},${sat}%,${Math.min(92, L * light.amb * k)}%,${a})`;
    g.addColorStop(0, col(1 - light.dir * 0.4));
    g.addColorStop(1, col(1 + light.dir * 0.4));
    return g;
}

function strokes(c, ear, list, dz) {
    c.beginPath();
    for (const k of list) {
        c.moveTo(...ear.at(k.s, k.t));
        c.quadraticCurveTo(...ear.at((k.s + k.s2) / 2, k.t + (k.t2 - k.t) * 0.7, dz), ...ear.at(k.s2, k.t2, dz / 2));
    }
    c.stroke();
}
const BY_SHADE = [0, 1, 2, 3].map(n => STRANDS.filter(k => k.shade === n));

function drawEar(c, ear, W) {
    c.save();
    c.lineCap = 'round';
    c.shadowColor = 'rgba(0,0,0,0.4)';
    c.shadowBlur = W * 0.07;
    c.shadowOffsetY = W * 0.02;
    outline(c, ear, 1, 0, 1);
    c.fillStyle = lit(c, ear, 22, 18, 11);
    c.fill();
    c.shadowColor = 'transparent';

    c.lineWidth = Math.max(0.7, W * 0.0045);
    [7, 13, 21, 33].forEach((L, i) => {
        c.strokeStyle = lit(c, ear, 24, 20, L, 0.85);
        strokes(c, ear, BY_SHADE[i], 0.018);
    });

    if (ear.front) {
        outline(c, ear, 0.62, 0.05, 0.82);
        const g = c.createLinearGradient(...ear.at(0, 0.05), ...ear.at(0, 0.82));
        g.addColorStop(0, `hsl(345,38%,${30 * light.amb}%)`);
        g.addColorStop(0.45, `hsl(348,55%,${62 * light.amb}%)`);
        g.addColorStop(1, `hsl(350,45%,${48 * light.amb}%)`);
        c.fillStyle = g;
        c.shadowColor = c.strokeStyle = 'rgba(55,28,28,0.8)';
        c.shadowBlur = W * 0.035;
        c.lineWidth = W * 0.012;
        c.stroke();
        c.fill();
        c.shadowColor = 'transparent';
        c.lineWidth = Math.max(0.6, W * 0.003);
        c.strokeStyle = lit(c, ear, 30, 40, 84, 0.7);
        strokes(c, ear, WISPS, 0.06);
    }
    c.restore();
}

/* ---------- NOSE + WHISKERS ---------- */
function drawMuzzle(c, p, lag) {
    const { r, u, f, W, pts } = p;
    const nose = pts[4], k = W;
    c.save();
    c.translate(nose[0], nose[1]);
    c.transform(r[0], r[1], -u[0], -u[1], 0, 0);   // follows head perspective
    c.beginPath();
    c.moveTo(-0.065 * k, -0.02 * k);
    c.quadraticCurveTo(0, -0.05 * k, 0.065 * k, -0.02 * k);
    c.quadraticCurveTo(0.045 * k, 0.035 * k, 0, 0.05 * k);
    c.quadraticCurveTo(-0.045 * k, 0.035 * k, -0.065 * k, -0.02 * k);
    const g = c.createRadialGradient(-0.015 * k, -0.015 * k, 0, 0, 0, 0.075 * k);
    g.addColorStop(0, `hsla(350,75%,${76 * light.amb}%,0.95)`);
    g.addColorStop(1, `hsla(345,45%,${40 * light.amb}%,0.9)`);
    c.fillStyle = g;
    c.fill();
    c.restore();

    for (const [pad, side] of [[pts[5], -1], [pts[6], 1]]) {
        for (let i = 0; i < 4; i++) {
            const len = (0.56 - Math.abs(i - 1.3) * 0.06) * W;
            const lift = 0.22 - i * 0.16;
            const root = add(pad, u, (0.04 - i * 0.022) * W);
            const mid = add(add(add(root, r, side * len * 0.55), u, lift * len * 0.7), f, len * 0.22);
            const end = add(add(add(root, r, side * len), u, (lift * 0.7 + lag[1]) * len), f, len * 0.05);
            const th = W * 0.0055;
            c.beginPath();                            // tapered hair
            c.moveTo(root[0], root[1] - th);
            c.quadraticCurveTo(mid[0], mid[1] - th / 2, end[0], end[1]);
            c.quadraticCurveTo(mid[0], mid[1] + th / 2, root[0], root[1] + th);
            c.shadowColor = 'rgba(0,0,0,0.35)';
            c.shadowBlur = 2;
            c.shadowOffsetY = 1;
            c.fillStyle = `rgba(255,250,244,${0.95 - i * 0.07})`;
            c.fill();
            c.shadowColor = 'transparent';
        }
    }
}

/* ---------- COMPOSE ---------- */
function drawCatEars(c, w, h, face) {
    if (!face || !video.videoWidth) return;
    const { pose, lags } = face;
    c.save();
    c.scale(w / video.videoWidth, h / video.videoHeight);
    c.globalAlpha = face.alpha;
    [-1, 1].map((side, i) => makeEar(pose, side, lags[i], face.time))
        .sort((a, b) => b.depth - a.depth)             // far ear first
        .forEach(ear => drawEar(c, ear, pose.W));
    drawMuzzle(c, pose, lags[0]);
    c.restore();
}

/* ---------- ROOM LIGHT ---------- */
function sampleLight(p, now) {
    if (now - light.at < 300) return;
    light.at = now;
    const s = p.W;
    lightCtx.drawImage(video, p.o[0] - s / 2, p.o[1] - s / 2, s, s, 0, 0, 8, 8);
    const d = lightCtx.getImageData(0, 0, 8, 8).data;
    let left = 0, right = 0;
    for (let i = 0; i < d.length; i += 4) {
        const y = 0.21 * d[i] + 0.72 * d[i + 1] + 0.07 * d[i + 2];
        if ((i / 4) % 8 < 4) left += y / 32; else right += y / 32;
    }
    const amb = Math.min(1.35, Math.max(0.55, (left + right) / 260));
    const dir = Math.min(1, Math.max(-1, (right - left) / 70));
    light.amb += (amb - light.amb) * 0.25;
    light.dir += (dir - light.dir) * 0.25;
}

/* ---------- TRACK ---------- */
function detect(now) {
    const result = faceDetector.detectForVideo(video, now);
    const lm = result.faceLandmarks?.[0];
    if (!lm) return;
    const gap = (now - lastDetectAt) / 1000;
    if (gap > HOLD_MS / 1000) resetTracking();          // snap after a dropout
    const dt = Math.min(0.1, Math.max(0.008, gap));
    IDS.forEach((id, i) => [lm[id].x, lm[id].y, lm[id].z].forEach((v, j) => filters[i][j].step(v, dt)));
    lastDetectAt = lastSeenAt = now;

    const shapes = {};
    for (const s of result.faceBlendshapes?.[0]?.categories || []) shapes[s.categoryName] = s.score;
    mood.perk += ((shapes.browInnerUp || 0) - mood.perk) * 0.25;
    mood.grump += (((shapes.browDownLeft || 0) + (shapes.browDownRight || 0)) / 2 - mood.grump) * 0.25;
}

// ear tips are springs, so they lag and wobble when the head moves
function stepSprings(pose, dt) {
    const targets = [-1, 1].map(s => toWorld(pose, s * CFG.earSpread, pose.top + 0.5, CFG.earBack));
    springs = springs || targets.map(t => ({ p: [...t], v: [0, 0, 0] }));
    return springs.map((s, i) => {
        for (let n = 0; n < 4; n++) {
            s.v = s.v.map((v, j) => v + ((targets[i][j] - s.p[j]) * 260 - v * 17) * dt / 4);
            s.p = add(s.p, s.v, dt / 4);
        }
        const d = add(s.p, targets[i], -1);
        const clamp = v => Math.max(-0.16, Math.min(0.16, v / pose.W));
        return [clamp(dot(d, pose.r)), clamp(dot(d, pose.u))];
    });
}

/* ---------- RENDER LOOP ---------- */
function overlayLoop(now) {
    const dt = Math.min(0.05, (now - lastFrameAt) / 1000);
    lastFrameAt = now;
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    if (catEarsOn && video.videoWidth && faceDetectorReady) {
        try {
            if (video.currentTime !== lastVideoTime) {   // only new camera frames
                lastVideoTime = video.currentTime;
                detect(performance.now());
            }
            const t = performance.now();
            const seen = lastSeenAt && t - lastSeenAt < HOLD_MS;
            fade += ((seen ? 1 : 0) - fade) * Math.min(1, dt * 12);

            if (t > twitch.next) {
                twitch = { start: t, side: Math.random() < 0.5 ? -1 : 1, next: t + rnd(2500, 7000) };
            }
            if (lastSeenAt && fade > 0.01) {
                const pose = makePose(t, video.videoWidth, video.videoHeight);
                sampleLight(pose, t);
                latestFace = { pose, lags: stepSprings(pose, dt), alpha: fade, time: t };
            } else latestFace = null;

            drawCatEars(overlayCtx, overlayCanvas.width, overlayCanvas.height, latestFace);
        } catch (e) {
            console.warn('[cat-ears] frame skipped:', e);
        }
    }
    requestAnimationFrame(overlayLoop);
}

/* ---------- CAT EARS BUTTON ---------- */
function attachCatEarsButton() {
    catEarsBtn.addEventListener('click', () => {
        catEarsOn = !catEarsOn;
        catEarsBtn.textContent = catEarsOn ? '🐱 Cat Ears: On' : '🐱 Cat Ears: Off';
        catEarsBtn.classList.toggle('btn-primary', catEarsOn);
        catEarsBtn.classList.toggle('btn-secondary', !catEarsOn);

        resetTracking();
        latestFace = null;
        fade = lastSeenAt = 0;
        lastVideoTime = -1;
        overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
        if (catEarsOn && !faceDetectorReady) {
            catEarsStatus.textContent = 'Face tracker: loading…';
            catEarsStatus.style.color = '#999';
        }
    });
}
