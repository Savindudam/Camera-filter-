/* ---------- CAT EARS STATE ---------- */
let catEarsOn = false;
let latestFace = null;
let faceDetector = null;
let faceDetectorReady = false;
let lastVideoTime = -1, lastDetectAt = 0, lastSeenAt = 0, lastFrameAt = 0;
let fade = 0, twitch = { next: 0, start: 0, side: 1 };
const HOLD_MS = 350;
const mood = { perk: 0, grump: 0 };
const light = { amb: 1, dir: 0, at: 0 };
const BEAUTY = 'brightness(1.12) contrast(0.94) saturate(1.18) hue-rotate(-5deg)';
let mode = 0, lastLm = null;                // 0 off, 1 cat, 2 bunny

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

/* ---------- ONE EURO FILTER ---------- */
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

function makePose(now, vw, vh) {
    const lead = Math.min(now - lastDetectAt, 16) / 1000;
    const pts = filters.map(f => f.map((q, i) => (q.x + q.v * lead) * (i === 1 ? vh : vw)));
    const [L, R, top, chin] = pts;
    const o = add(L, add(R, L, -1), 0.5);
    const side = add(R, L, -1);
    const W = Math.hypot(...side);
    const r = norm(side);
    const up = add(top, chin, -1);
    const u = norm(add(up, r, -dot(up, r)));
    const f = cross(r, u);
    return { o, r, u, f, W, top: dot(add(top, o, -1), u) / W, pts };
}

const rnd = (a, b) => a + Math.random() * (b - a);
const SHOW_FACE = true;
let hair = [38, 28, 24];

/* ---------- PLUSH SPRITES ---------- */
const PAD = 40, SW = 300;
const bez = (a, b, c, d, t) => (1-t)**3*a + 3*(1-t)**2*t*b + 3*(1-t)*t*t*c + t**3*d;

function makeSprite({ aspect, foot, belly, fur, shade, inner, glitter }) {
    const h = SW * aspect, cv = document.createElement('canvas'), g = cv.getContext('2d');
    cv.width = SW + PAD * 2; cv.height = h + PAD * 2;
    const half = [[-foot, 0], [-belly, -0.5], [-belly * 0.62, -1.02], [0, -1]];
    const edge = (side, t, k = 1) => [
        cv.width / 2 + side * k * SW * bez(...half.map(p => p[0]), t),
        PAD + h - h * ((1 - k) * 0.42 - k * bez(...half.map(p => p[1]), t))];
    const shape = k => {
        g.beginPath();
        for (let i = 0; i <= 30; i++) g.lineTo(...edge(1, i / 30, k));
        for (let i = 30; i >= 0; i--) g.lineTo(...edge(-1, i / 30, k));
        g.closePath();
    };
    const hair = (x, y, ang, len, color) => {
        g.strokeStyle = color;
        g.beginPath();
        g.moveTo(x, y);
        g.quadraticCurveTo(x + Math.cos(ang + 0.5) * len / 2, y + Math.sin(ang + 0.5) * len / 2,
                           x + Math.cos(ang) * len, y + Math.sin(ang) * len);
        g.stroke();
    };
    const fuzz = (k, color, n, len) => {
        for (let i = 0; i < n; i++) {
            const [x, y] = edge(i % 2 ? 1 : -1, Math.random(), k);
            const out = Math.atan2(y - (PAD + h * 0.58), x - cv.width / 2);
            hair(x - Math.cos(out) * 6, y - Math.sin(out) * 6, out + rnd(-0.8, 0.8), rnd(len / 2, len), color);
        }
    };
    g.lineCap = 'round';
    g.lineWidth = 2;
    shape(1);
    g.fillStyle = g.shadowColor = fur;
    g.shadowBlur = 16;
    g.fill();
    g.shadowBlur = 0;
    g.save();
    g.clip();
    for (let i = 0; i < 2200; i++)
        hair(rnd(0, cv.width), rnd(0, cv.height), -Math.PI / 2 + rnd(-0.7, 0.7), rnd(8, 20), Math.random() < 0.5 ? shade : '#fff8');
    g.restore();
    fuzz(1, fur, 1100, 22);

    shape(0.6);
    g.fillStyle = g.shadowColor = inner;
    g.shadowBlur = 14;
    g.fill();
    g.shadowBlur = 0;
    if (glitter) {
        g.save();
        g.clip();
        for (let i = 0; i < 700; i++) {
            g.fillStyle = `hsl(${rnd(315, 350)},${rnd(70, 100)}%,${rnd(45, 95)}%)`;
            g.beginPath();
            g.arc(rnd(0, cv.width), rnd(0, cv.height), rnd(1.5, 5), 0, 7);
            g.fill();
        }
        g.restore();
    }
    fuzz(0.62, fur, 350, 18);
    return cv;
}

const STYLES = {
    1: { a: 0.40, b: 0.10, w: 0.50, tilt: 0.38,
         aspect: 1.05, foot: 0.46, belly: 0.62, fur: '#f9b4cd', shade: '#ee8fb4aa', inner: '#e0508c', glitter: true },
    2: { a: 0.23, b: 0.12, w: 0.40, tilt: 0.20,
         aspect: 2.5, foot: 0.30, belly: 0.66, fur: '#fbf8f4', shade: '#ddd3ccaa', inner: '#e884dc', glitter: false }
};
for (const k in STYLES) STYLES[k].img = makeSprite(STYLES[k]);

/* ---------- EARS (with lighting) ---------- */
function drawEar(c, pose, side, lag, now) {
    const st = STYLES[mode], age = (now - twitch.start) / 260;
    const flick = twitch.side === side && age > 0 && age < 1 ? Math.sin(age * Math.PI * 2) * 0.16 : 0;
    const tilt = side * (st.tilt + mood.grump * 0.55 - mood.perk * 0.18 + flick) + lag[0] * 1.6;
    const stretch = 1 + mood.perk * 0.14 - mood.grump * 0.12 + lag[1] * 0.45;
    const dir = (x, y, z) => [0, 1].map(i => pose.r[i] * x + pose.u[i] * y + pose.f[i] * z);
    const R = dir(Math.cos(tilt), -Math.sin(tilt), -side * 0.22);
    const U = dir(Math.sin(tilt) * stretch, Math.cos(tilt) * stretch, 0);
    const base = toWorld(pose, side * st.a, pose.top + st.b, -0.10);
    const k = st.w / SW, W = pose.W;

    const lightDir = norm([-0.4, -0.7, 0.6]);
    const N = norm(cross(R, U));
    const lit = Math.max(0.35, Math.min(1, 0.55 + dot(N, lightDir) * 0.55));

    c.save();
    c.transform(R[0] * W, R[1] * W, -U[0] * W, -U[1] * W, base[0], base[1]);
    c.globalAlpha *= lit;
    c.shadowColor = 'rgba(255,180,200,0.35)';
    c.shadowBlur = W * 0.08;
    c.drawImage(st.img, -st.img.width / 2 * k, -(st.img.height - PAD) * k, st.img.width * k, st.img.height * k);
    c.restore();
}

/* ---------- SOFT SKIN ---------- */
const OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109];
function smoothSkin(c) {
    if (!lastLm) return;
    const P = i => [lastLm[i].x * video.videoWidth, lastLm[i].y * video.videoHeight];
    c.save();
    c.beginPath();
    OVAL.forEach(i => c.lineTo(...P(i)));
    c.closePath();
    for (const [i, j] of [[33, 133], [362, 263], [61, 291]]) {
        const a = P(i), b = P(j), dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
        const x = (a[0] + b[0]) / 2, y = (a[1] + b[1]) / 2, ang = Math.atan2(dy, dx);
        c.moveTo(x + Math.cos(ang) * len * 0.75, y + Math.sin(ang) * len * 0.75);
        c.ellipse(x, y, len * 0.75, len * 0.45, ang, 0, Math.PI * 2);
    }
    c.clip('evenodd');
    c.globalAlpha *= 0.55;
    c.filter = BEAUTY + ' blur(4px)';
    c.drawImage(video, 0, 0);
    c.restore();
}

/* ---------- FACE DETAILS ---------- */
function onHead(c, p, at, draw) {
    c.save();
    c.translate(at[0], at[1]);
    c.transform(p.r[0] * p.W, p.r[1] * p.W, -p.u[0] * p.W, -p.u[1] * p.W, 0, 0);
    draw();
    c.restore();
}
const glow = (c, x, y, r, rgb, a) => {
    const g = c.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0, `rgba(${rgb},${a})`);
    g.addColorStop(0.5, `rgba(${rgb},${a * 0.7})`);
    g.addColorStop(1, `rgba(${rgb},0)`);
    c.fillStyle = g;
    c.fillRect(x - r, y - r, r * 2, r * 2);
};

function drawFace(c, p) {
    const bunny = mode === 2;

    for (const [pad, side] of [[p.pts[5], -1], [p.pts[6], 1]]) {
        onHead(c, p, pad, () => {
            glow(c, side * 0.11, 0.02, 0.22, '255,120,150', 0.42);
            glow(c, side * 0.08, 0.01, 0.14, '255,180,200', 0.35);
        });
    }

    for (const [pad, side] of [[p.pts[5], -1], [p.pts[6], 1]]) {
        onHead(c, p, pad, () => {
            c.lineCap = 'round';
            c.lineWidth = bunny ? 0.009 : 0.0075;
            c.strokeStyle = bunny ? 'rgba(40,25,25,0.8)' : 'rgba(255,255,255,0.92)';
            for (let i = -2; i <= 2; i++) {
                if (i === 0) continue;
                const y = i * 0.055;
                const x0 = bunny ? 0.03 : 0.06;
                c.beginPath();
                c.moveTo(side * x0, y);
                c.quadraticCurveTo(side * (x0 + 0.13), y - 0.04, side * (bunny ? 0.42 : 0.28), y + i * 0.03);
                c.stroke();
            }
        });
    }

    onHead(c, p, p.pts[4], () => {
        if (bunny) {
            for (const x of [-0.08, 0.08, 0]) glow(c, x, 0.06, 0.11, '255,250,248', 0.9);
        }
        c.beginPath();
        c.moveTo(0, 0.045);
        c.bezierCurveTo(-0.085, 0.005, -0.06, -0.045, 0, -0.032);
        c.bezierCurveTo(0.06, -0.045, 0.085, 0.005, 0, 0.045);
        c.fillStyle = bunny ? '#e080e0' : '#ffb6c8';
        c.fill();
        glow(c, -0.02, -0.014, 0.028, '255,255,255', 0.85);
    });
}

function drawHearts(c, time) {
    const vw = video.videoWidth, vh = video.videoHeight;
    c.save();
    c.fillStyle = '#ff9fbe';
    c.shadowColor = '#fff';
    c.shadowBlur = 12;
    for (let i = 0; i < 9; i++) {
        const side = i % 2 ? 0.04 : 0.78;
        const x = (side + (i * 0.061) % 0.18) * vw, y = (1 - (time / 9000 + i * 0.37) % 1) * vh;
        const r = vh * (0.012 + (i % 3) * 0.006);
        c.globalAlpha = 0.55;
        c.beginPath();
        c.moveTo(x, y + r);
        c.bezierCurveTo(x - r * 2, y - r * 0.4, x - r * 0.6, y - r * 1.6, x, y - r * 0.5);
        c.bezierCurveTo(x + r * 0.6, y - r * 1.6, x + r * 2, y - r * 0.4, x, y + r);
        c.fill();
    }
    c.restore();
}

function drawSparkles(c, time, pose) {
    const vw = video.videoWidth, vh = video.videoHeight;
    c.save();
    c.globalCompositeOperation = 'lighter';
    for (let i = 0; i < 18; i++) {
        const t = (time / 1200 + i * 0.37) % 1;
        const angle = i * 1.7 + time / 800;
        const dist = 0.18 + Math.sin(time / 400 + i) * 0.06;
        const x = pose.o[0] + Math.cos(angle) * dist * pose.W;
        const y = pose.o[1] + Math.sin(angle) * dist * pose.W * 0.7 - t * vh * 0.4;
        const r = (2.5 + Math.sin(time / 300 + i) * 1.5) * (pose.W / 180);
        const alpha = (1 - t) * 0.7;
        glow(c, x, y, r * 3.5, '255,200,220', alpha * 0.6);
        c.fillStyle = `rgba(255,255,255,${alpha})`;
        c.beginPath();
        c.arc(x, y, r, 0, Math.PI * 2);
        c.fill();
    }
    c.restore();
}

/* ---------- COMPOSE ---------- */
function drawCatEars(c, w, h, face) {
    if (!face || !mode || !video.videoWidth) return;
    const { pose, lags } = face;
    c.save();
    c.scale(w / video.videoWidth, h / video.videoHeight);
    c.globalAlpha = face.alpha;
    smoothSkin(c);
    drawEar(c, pose, -1, lags[0], face.time);
    drawEar(c, pose, 1, lags[1], face.time);
    if (SHOW_FACE) drawFace(c, pose);
    if (mode === 1) {
        drawHearts(c, face.time);
        drawSparkles(c, face.time, pose);
    }
    c.restore();
}

/* ---------- TRACK ---------- */
function detect(now) {
    const result = faceDetector.detectForVideo(video, now);
    const lm = result.faceLandmarks?.[0];
    if (!lm) return;
    lastLm = lm;
    const gap = (now - lastDetectAt) / 1000;
    if (gap > HOLD_MS / 1000) resetTracking();
    const dt = Math.min(0.1, Math.max(0.008, gap));
    IDS.forEach((id, i) => [lm[id].x, lm[id].y, lm[id].z].forEach((v, j) => filters[i][j].step(v, dt)));
    lastDetectAt = lastSeenAt = now;

    const shapes = {};
    for (const s of result.faceBlendshapes?.[0]?.categories || []) shapes[s.categoryName] = s.score;
    mood.perk += ((shapes.browInnerUp || 0) - mood.perk) * 0.25;
    mood.grump += (((shapes.browDownLeft || 0) + (shapes.browDownRight || 0)) / 2 - mood.grump) * 0.25;
}

function stepSprings(pose, dt) {
    const targets = [-1, 1].map(s => toWorld(pose, s * 0.36, pose.top + 0.5, -0.12));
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
            if (video.currentTime !== lastVideoTime) {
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
        mode = (mode + 1) % 3;
        catEarsOn = mode > 0;
        catEarsBtn.textContent = ['🐱 Cat Ears: Off', '🐱 Cat Ears: On', '🐰 Bunny: On'][mode];
        catEarsBtn.classList.toggle('btn-primary', catEarsOn);
        catEarsBtn.classList.toggle('btn-secondary', !catEarsOn);

        video.style.filter = catEarsOn ? BEAUTY : '';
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

// Call these once your video + canvases exist
// initFaceDetector();
// attachCatEarsButton();
// overlayLoop(performance.now());
