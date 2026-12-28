/* ---------- CAT EARS STATE ---------- */
let catEarsOn = false;
let latestFace = null;            // smoothed { x, y, width, height, roll } in video px
let faceDetector = null;          // MediaPipe FaceDetector instance
let faceDetectorReady = false;
let lastDetectTime = 0;           // throttle detection
let lastFaceSeenTime = 0;         // keep last position briefly if detection drops
const FACE_HOLD_MS = 700;         // ms to hold the last known face before falling back
const faceSmooth = { cx: 0, cy: 0, w: 0, h: 0, roll: 0, ready: false };

/* ---------- MEDIAPIPE FACE DETECTOR ---------- */

async function initFaceDetector() {
    try {
        catEarsStatus.textContent = 'Face tracker: loading…';
        console.log('[cat-ears] loading MediaPipe tasks-vision…');

        const vision = await import("https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14");
        const filesetResolver = await vision.FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
        );

        faceDetector = await vision.FaceDetector.createFromOptions(filesetResolver, {
            baseOptions: {
                modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
                delegate: "CPU"
            },
            runningMode: "VIDEO",
            minDetectionConfidence: 0.5
        });

        faceDetectorReady = true;
        catEarsStatus.textContent = 'Face tracker: ready ✓';
        catEarsStatus.style.color = '#27ae60';
        console.log('[cat-ears] MediaPipe FaceDetector ready');
    } catch (e) {
        console.error('[cat-ears] MediaPipe failed to load:', e);
        catEarsStatus.textContent = 'Face tracker: unavailable';
        catEarsStatus.style.color = '#e74c3c';
    }
}

/* ---------- FACE GEOMETRY ---------- */

// tasks-vision returns keypoints normalised to 0..1; guard against raw pixel coords
function keypointToPixels(kp, vw, vh) {
    if (!kp || !isFinite(kp.x) || !isFinite(kp.y)) return null;
    let x = kp.x, y = kp.y;
    if (Math.abs(x) <= 1.5 && Math.abs(y) <= 1.5) { x *= vw; y *= vh; }
    return { x, y };
}

// raw MediaPipe detection -> { cx, cy, w, h, roll, score }
function buildFace(detection, vw, vh) {
    const bb = detection.boundingBox;
    const kp = detection.keypoints || [];

    // BlazeFace keypoints: 0 = right eye, 1 = left eye, 2 = nose, 3 = mouth, 4/5 = ears
    const eyeA = keypointToPixels(kp[0], vw, vh);
    const eyeB = keypointToPixels(kp[1], vw, vh);

    let roll = 0;
    if (eyeA && eyeB) {
        roll = Math.atan2(eyeB.y - eyeA.y, eyeB.x - eyeA.x);
        // keep the eye-line reference roughly horizontal
        if (roll >  Math.PI / 2) roll -= Math.PI;
        if (roll < -Math.PI / 2) roll += Math.PI;
    }

    return {
        cx: bb.originX + bb.width / 2,
        cy: bb.originY + bb.height / 2,
        w: bb.width,
        h: bb.height,
        roll,
        score: detection.categories?.[0]?.score ?? 1
    };
}

// frame-rate independent EMA, ~70ms settle
function smoothFace(raw, dt) {
    if (!faceSmooth.ready) {
        faceSmooth.cx = raw.cx;
        faceSmooth.cy = raw.cy;
        faceSmooth.w  = raw.w;
        faceSmooth.h  = raw.h;
        faceSmooth.roll = raw.roll;
        faceSmooth.ready = true;
        return;
    }
    const k = Math.min(1, Math.max(0.05, 1 - Math.exp(-dt / 70)));

    faceSmooth.cx += (raw.cx - faceSmooth.cx) * k;
    faceSmooth.cy += (raw.cy - faceSmooth.cy) * k;
    faceSmooth.w  += (raw.w  - faceSmooth.w)  * k;
    faceSmooth.h  += (raw.h  - faceSmooth.h)  * k;

    let dRoll = raw.roll - faceSmooth.roll;
    while (dRoll >  Math.PI) dRoll -= Math.PI * 2;
    while (dRoll < -Math.PI) dRoll += Math.PI * 2;
    faceSmooth.roll += dRoll * k;
}

/* ---------- EAR DRAWING ---------- */

const FUR_DARK = '#2a221e';
const FUR_MID  = '#3b312b';
const FUR_DEEP = '#17120f';

// draws one ear whose BASE CENTRE is at the current origin, growing toward -y
function drawEar(c, w, h) {

    // --- outer silhouette + soft drop shadow ---
    c.save();
    c.shadowColor = 'rgba(0, 0, 0, 0.45)';
    c.shadowBlur = w * 0.35;
    c.shadowOffsetY = w * 0.05;

    c.beginPath();
    c.moveTo(-w * 0.50, 0);
    c.bezierCurveTo(-w * 0.56, -h * 0.34, -w * 0.34, -h * 0.86, 0, -h);
    c.bezierCurveTo( w * 0.34, -h * 0.86,  w * 0.56, -h * 0.34, w * 0.50, 0);
    c.quadraticCurveTo(0, h * 0.13, -w * 0.50, 0);
    c.closePath();

    const furGrad = c.createLinearGradient(0, 0, 0, -h);
    furGrad.addColorStop(0,    FUR_MID);
    furGrad.addColorStop(0.45, FUR_DARK);
    furGrad.addColorStop(1,    FUR_DEEP);
    c.fillStyle = furGrad;
    c.fill();
    c.restore();

    // --- rim light along the outer edge ---
    c.save();
    c.strokeStyle = 'rgba(255, 226, 200, 0.5)';
    c.lineWidth = Math.max(1, w * 0.022);
    c.lineCap = 'round';
    c.beginPath();
    c.moveTo(-w * 0.47, -h * 0.07);
    c.bezierCurveTo(-w * 0.52, -h * 0.37, -w * 0.30, -h * 0.86, 0, -h * 0.985);
    c.stroke();
    c.restore();

    // --- inner ear ---
    c.beginPath();
    c.moveTo(-w * 0.30, -h * 0.07);
    c.bezierCurveTo(-w * 0.33, -h * 0.36, -w * 0.17, -h * 0.68, 0, -h * 0.82);
    c.bezierCurveTo( w * 0.17, -h * 0.68,  w * 0.33, -h * 0.36, w * 0.30, -h * 0.07);
    c.quadraticCurveTo(0, -h * 0.005, -w * 0.30, -h * 0.07);
    c.closePath();

    const innerGrad = c.createLinearGradient(0, -h * 0.05, 0, -h * 0.85);
    innerGrad.addColorStop(0,   'rgba(255, 148, 176, 0.96)');
    innerGrad.addColorStop(0.6, 'rgba(255, 120, 156, 0.96)');
    innerGrad.addColorStop(1,   'rgba(255, 200, 218, 0.92)');
    c.fillStyle = innerGrad;
    c.fill();

    // depth shading inside the inner ear
    c.save();
    c.clip();                                   // fill() leaves the path active
    const depth = c.createRadialGradient(0, -h * 0.16, w * 0.04, 0, -h * 0.16, w * 0.78);
    depth.addColorStop(0, 'rgba(150, 42, 74, 0.50)');
    depth.addColorStop(1, 'rgba(150, 42, 74, 0)');
    c.fillStyle = depth;
    c.fillRect(-w, -h, w * 2, h * 1.2);
    c.restore();

    // --- inner fur strokes ---
    c.save();
    c.lineCap = 'round';
    c.strokeStyle = 'rgba(255, 240, 245, 0.7)';
    for (let i = 0; i < 5; i++) {
        const t  = i / 4;
        const bx = (t - 0.5) * w * 0.40;
        const by = -h * (0.10 + Math.abs(t - 0.5) * 0.28);
        c.lineWidth = Math.max(1, w * 0.020);
        c.beginPath();
        c.moveTo(bx, by);
        c.quadraticCurveTo(
            bx + (t - 0.5) * w * 0.07, by - h * 0.13,
            bx + (t - 0.5) * w * 0.12, by - h * 0.28
        );
        c.stroke();
    }
    c.restore();

    // --- tufts at the tip ---
    c.save();
    c.strokeStyle = 'rgba(42, 34, 30, 0.95)';
    c.lineCap = 'round';
    for (let i = -1; i <= 1; i++) {
        c.lineWidth = Math.max(1, w * 0.035);
        c.beginPath();
        c.moveTo(0, -h * 0.97);
        c.quadraticCurveTo(i * w * 0.10, -h * 1.05, i * w * 0.16, -h * 1.14);
        c.stroke();
    }
    c.restore();

    // --- fur tufts at the base so the ear melts into the hair ---
    c.save();
    c.fillStyle = 'rgba(42, 34, 30, 0.9)';
    for (let i = 0; i < 5; i++) {
        const px = -w * 0.42 + (i / 4) * w * 0.84;
        const tw = w * 0.11;
        const th = h * (0.10 + (i % 2) * 0.05);
        c.beginPath();
        c.moveTo(px - tw / 2, 0);
        c.quadraticCurveTo(px, th * 1.3, px + tw / 2, 0);
        c.closePath();
        c.fill();
    }
    c.restore();
}

/* ---------- FACE FUR ---------- */

function drawWhiskers(c, hw, hh) {
    c.save();
    c.lineCap = 'round';
    for (const side of [-1, 1]) {
        for (let i = 0; i < 3; i++) {
            const spreadAng = (i - 1) * 0.30;
            const baseX = side * hw * 0.235;
            const baseY = hh * (0.02 + i * 0.085);
            const len   = hw * (0.50 - i * 0.05);
            const endX  = baseX + side * len * Math.cos(spreadAng);
            const endY  = baseY + len * Math.sin(spreadAng) * 0.8;
            const ctrlX = baseX + side * len * 0.55;
            const ctrlY = baseY + len * Math.sin(spreadAng) * 0.18 - len * 0.06;

            // soft shadow so the whisker still reads on pale skin
            c.beginPath();
            c.lineWidth = Math.max(1, hw * 0.016);
            c.strokeStyle = 'rgba(0, 0, 0, 0.16)';
            c.moveTo(baseX, baseY + hw * 0.014);
            c.quadraticCurveTo(ctrlX, ctrlY + hw * 0.014, endX, endY + hw * 0.014);
            c.stroke();

            c.beginPath();
            c.lineWidth = Math.max(1, hw * 0.011);
            c.strokeStyle = 'rgba(255, 255, 255, 0.9)';
            c.moveTo(baseX, baseY);
            c.quadraticCurveTo(ctrlX, ctrlY, endX, endY);
            c.stroke();
        }
    }
    c.restore();
}

function drawCheekFur(c, hw, hh) {
    c.save();
    c.lineCap = 'round';
    c.strokeStyle = 'rgba(42, 34, 30, 0.8)';
    for (const side of [-1, 1]) {
        for (let i = 0; i < 4; i++) {
            const bx = side * hw * (0.29 + i * 0.012);
            const by = hh * (-0.12 + i * 0.105);
            const len = hw * (0.17 - i * 0.022);
            c.lineWidth = Math.max(1, hw * 0.015);
            c.beginPath();
            c.moveTo(bx, by);
            c.quadraticCurveTo(
                bx + side * len * 0.55, by + len * 0.18,
                bx + side * len,        by + len * 0.60
            );
            c.stroke();
        }
    }
    c.restore();
}

/* ---------- COMPOSE ---------- */

function drawCatEars(c, w, h, face) {
    let cx, cy, headW, headH, roll;

    if (face) {
        cx    = face.x + face.width / 2;
        cy    = face.y + face.height / 2;
        headW = face.width  * 1.08;
        headH = face.height * 1.05;
        roll  = face.roll || 0;
    } else {
        // fallback: assume a centred head
        headW = w * 0.28;
        headH = w * 0.34;
        cx    = w * 0.5;
        cy    = h * 0.52;
        roll  = 0;
    }

    c.save();
    c.translate(cx, cy);
    c.rotate(roll);

    // face fur first, ears on top
    if (face) {
        drawCheekFur(c, headW, headH);
        drawWhiskers(c, headW, headH);
    }

    // ear geometry in head-local space
    const earW   = headW * 0.44;
    const earH   = headW * 0.54;
    const spread = headW * 0.27;
    const baseY  = -headH * 0.48;
    const tilt   = 0.22;

    c.save();
    c.translate(-spread, baseY);
    c.rotate(-tilt);
    drawEar(c, earW, earH);
    c.restore();

    c.save();
    c.translate(spread, baseY);
    c.rotate(tilt);
    drawEar(c, earW, earH);
    c.restore();

    c.restore();
}

/* ---------- RENDER LOOP (overlay) ---------- */

function overlayLoop(now) {
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    if (catEarsOn && video.videoWidth && faceDetectorReady) {
        const elapsed = now - lastDetectTime;

        // detect at ~30fps
        if (elapsed > 33) {
            lastDetectTime = now;
            try {
                const result = faceDetector.detectForVideo(video, performance.now());

                let best = null;
                if (result && result.detections) {
                    for (const d of result.detections) {
                        const bb = d.boundingBox;
                        const score = (d.categories?.[0]?.score ?? 1) * bb.width * bb.height;
                        if (!best || score > best.score) best = { d, score };
                    }
                }

                if (best) {
                    const raw = buildFace(best.d, video.videoWidth, video.videoHeight);
                    smoothFace(raw, elapsed);
                    lastFaceSeenTime = now;

                    latestFace = {
                        x: faceSmooth.cx - faceSmooth.w / 2,
                        y: faceSmooth.cy - faceSmooth.h / 2,
                        width: faceSmooth.w,
                        height: faceSmooth.h,
                        roll: faceSmooth.roll
                    };
                } else if (now - lastFaceSeenTime > FACE_HOLD_MS) {
                    latestFace = null;
                    faceSmooth.ready = false;   // re-snap next time a face appears
                }
            } catch (e) {
                // detection failure: keep the last known position until the next tick
            }
        }

        drawCatEars(overlayCtx, overlayCanvas.width, overlayCanvas.height, latestFace);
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

        if (!catEarsOn) {
            latestFace = null;
            faceSmooth.ready = false;
            lastFaceSeenTime = 0;
            overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
        } else {
            faceSmooth.ready = false;                       // snap to the first detection
            lastFaceSeenTime = performance.now();
            if (!faceDetectorReady) {
                catEarsStatus.textContent = 'Face tracker: loading…';
                catEarsStatus.style.color = '#999';
            }
        }
    });
}
