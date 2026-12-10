// Facial expression recognition + XAI, fully in the browser.
// Pipeline = thesis configuration B (see src/app/fer_engine.py):
//   EXIF rotation -> equalise (long side <= 1448, INTER_AREA, JPEG q90) -> MediaPipe Face Landmarker (5 points)
//   -> similarity fit onto the ArcFace template (LMedS + least squares, as cv2.estimateAffinePartial2D)
//   -> 256x256 crop (pre-shrink INTER_AREA, warp INTER_LINEAR, BORDER_REPLICATE) -> JPEG q95
//   -> 224 INTER_AREA -> CLAHE (Lab L, clip 2, 8x8) -> 3 DenseNet121 models (ONNX), mean softmax.
// XAI: Grad-CAM / Grad-CAM++ on features.norm5, computed exactly from the activations and the
// linear classifier (gradient of a logit w.r.t. norm5 = classifier weight / 49), averaged over seeds.
// No photo ever leaves the device: there is no upload code in this file.
import * as ort from './lib/ort.wasm.min.mjs';
import { FilesetResolver, FaceLandmarker } from './lib/vision_bundle.mjs';

const SIZE = 256, MARGIN = 0.85, B = 224, EQ_LONG = 1448;
const TPL112 = [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]];
const MP_EYE_A = 468, MP_EYE_B = 473, MP_NOSE = 1, MP_MOUTH_A = 61, MP_MOUTH_B = 291;
const LOW_CONF = 0.5, CLOSE_CALL = 0.15, SMALL_FACE_IOD = 40, TURNED_YAW = 0.35;
const REGION_CELLS = {
  forehead: [[1, 1], [1, 2], [1, 3], [1, 4], [1, 5], [1, 6]], brows: [[2, 1], [2, 2], [2, 3], [2, 4], [2, 5], [2, 6]],
  eyes: [[3, 2], [3, 3], [3, 4], [3, 5]], nose: [[4, 3], [4, 4], [5, 3], [5, 4]],
  cheeks: [[4, 1], [4, 2], [4, 5], [4, 6], [5, 1], [5, 2], [5, 5], [5, 6], [6, 1], [6, 6]],
  mouth: [[6, 2], [6, 3], [6, 4], [6, 5]], chin: [[7, 2], [7, 3], [7, 4], [7, 5]],
};
const REGION_LABELS = { forehead: 'Forehead', brows: 'Eyebrows', eyes: 'Eyes', nose: 'Nose', cheeks: 'Cheeks', mouth: 'Mouth', chin: 'Chin', other: 'Other areas' };

let cv, landmarker, sessions = [], classifiers = [], META;
const state = { photo: null, faces: [], face: 0, cls: null, method: 'gcpp', alpha: 0.45, run: 0, busy: false };
const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------ loading
async function fetchWithProgress(url, onBytes) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not load ${url} (${r.status})`);
  const total = +r.headers.get('content-length') || 0;
  const reader = r.body.getReader(); const parts = []; let got = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); got += value.length; onBytes(value.length, total); }
  const out = new Uint8Array(got); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

async function init() {
  const bar = $('loadbar'), msg = $('loadmsg');
  try {
    META = await (await fetch('models/meta.json')).json();
    const files = META.seeds.map((s) => `models/b_seed${s}.onnx`);
    const expected = META.model_bytes || 45e6; let loaded = 0;
    const step = (id, cls) => { $(id).className = cls; };
    const tick = (n) => { loaded += n; const p = Math.min(99, 100 * loaded / expected); bar.style.width = `${(40 + 0.6 * p).toFixed(0)}%`; $('lspct').textContent = `${p.toFixed(0)}%`; };
    step('ls1', 'now');
    cv = window.cv; if (cv instanceof Promise) cv = await cv; else if (!cv.Mat) await new Promise((r) => { cv.onRuntimeInitialized = r; });
    step('ls1', 'done'); step('ls2', 'now'); bar.style.width = '15%';
    const vision = await FilesetResolver.forVisionTasks('lib/wasm');
    landmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: 'models/face_landmarker.task', delegate: 'CPU' }, runningMode: 'IMAGE', numFaces: 6,
    });
    step('ls2', 'done'); step('ls3', 'now'); bar.style.width = '40%';
    ort.env.wasm.wasmPaths = new URL('lib/', location.href).href;
    // Phones (especially iPhone Safari) allow far less memory per tab: use one thread, no worker and lean session options there
    const ua = navigator.userAgent;
    const lowMem = /iPhone|iPad|iPod|Android/.test(ua) || (/Macintosh/.test(ua) && navigator.maxTouchPoints > 1) || (navigator.deviceMemory && navigator.deviceMemory <= 4) || /[?&]lowmem=1/.test(location.search);
    ort.env.wasm.numThreads = !lowMem && self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    ort.env.wasm.proxy = !lowMem;            // on a computer the models run in a worker so the page stays responsive
    const opts = { executionProviders: ['wasm'], graphOptimizationLevel: lowMem ? 'basic' : 'all', enableCpuMemArena: !lowMem, enableMemPattern: !lowMem };
    const seeds = [];
    for (let i = 0; i < files.length; i++) {
      try {
        let bytes = await fetchWithProgress(files[i], tick);
        sessions.push(await ort.InferenceSession.create(bytes, opts)); bytes = null; seeds.push(META.seeds[i]);
      } catch (e) {
        console.error(e);
        if (!sessions.length) throw e;       // keep going with the models that did load
        break;
      }
    }
    for (const s of seeds) classifiers.push(new Float32Array(await (await fetch(`models/b_seed${s}_classifier.f32`)).arrayBuffer()));
    if (sessions.length < files.length) { const n = $('devnote'); n.textContent = `This device had memory for ${sessions.length} of ${files.length} models, so results use ${sessions.length === 1 ? 'one model' : `${sessions.length} models`} and may differ slightly. A computer runs all three.`; n.hidden = false; }
    step('ls3', 'done'); $('lspct').textContent = ''; bar.style.width = '100%'; $('loading').hidden = true; $('ready').hidden = false;
    fillAbout();
  } catch (e) { msg.textContent = `The page could not start (${e.message}). Open it in an up-to-date Chrome, Edge, Firefox or Safari and reload.`; console.error(e); }
}

// ------------------------------------------------------------------ small image helpers
const roundHalfEven = (x) => { const r = Math.round(x); return (Math.abs(x % 1) === 0.5 && r % 2 !== 0) ? r - 1 : r; };
function matFromImageData(id) { const m = cv.matFromImageData(id); const rgb = new cv.Mat(); cv.cvtColor(m, rgb, cv.COLOR_RGBA2RGB); m.delete(); return rgb; }
function imageDataFromRGB(rgb) { const rgba = new cv.Mat(); cv.cvtColor(rgb, rgba, cv.COLOR_RGB2RGBA); const id = new ImageData(new Uint8ClampedArray(rgba.data), rgba.cols, rgba.rows); rgba.delete(); return id; }
function canvasFrom(id) { const c = document.createElement('canvas'); c.width = id.width; c.height = id.height; c.getContext('2d').putImageData(id, 0, 0); return c; }
async function jpegRoundtrip(rgb, quality) {             // = cv2.imencode('.jpg', q) + imdecode
  const c = canvasFrom(imageDataFromRGB(rgb));
  const blob = await new Promise((r) => c.toBlob(r, 'image/jpeg', quality / 100));
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const c2 = document.createElement('canvas'); c2.width = bmp.width; c2.height = bmp.height;
  const ctx = c2.getContext('2d', { willReadFrequently: true }); ctx.drawImage(bmp, 0, 0);
  return matFromImageData(ctx.getImageData(0, 0, bmp.width, bmp.height));
}
async function loadPhoto(file) {                       // EXIF rotation applied, ICC ignored (as cv2.imread)
  let bmp;
  try { bmp = await createImageBitmap(file, { imageOrientation: 'from-image', colorSpaceConversion: 'none', premultiplyAlpha: 'none' }); }
  catch (e) { throw new Error('UNREADABLE'); }
  const c = document.createElement('canvas'); c.width = bmp.width; c.height = bmp.height;
  const ctx = c.getContext('2d', { willReadFrequently: true }); ctx.drawImage(bmp, 0, 0);
  return matFromImageData(ctx.getImageData(0, 0, bmp.width, bmp.height));
}
async function equalise(rgb) {
  const s = Math.min(1, EQ_LONG / Math.max(rgb.rows, rgb.cols)); let src = rgb;
  if (s < 1) { src = new cv.Mat(); cv.resize(rgb, src, new cv.Size(roundHalfEven(rgb.cols * s), roundHalfEven(rgb.rows * s)), 0, 0, cv.INTER_AREA); }
  const out = await jpegRoundtrip(src, 90); if (src !== rgb) src.delete(); return out;
}

// ------------------------------------------------------------------ alignment (= make_crops_retina_mp)
function makeTemplate() {
  const tpl = TPL112.map(([x, y]) => [Math.fround((Math.fround(x * (SIZE / 112)) - SIZE / 2) * MARGIN + SIZE / 2), Math.fround((Math.fround(y * (SIZE / 112)) - SIZE / 2) * MARGIN + SIZE / 2)]);
  return { tpl, iod: Math.hypot(tpl[1][0] - tpl[0][0], tpl[1][1] - tpl[0][1]) };
}
const TEMPLATE = makeTemplate();
function fitLS(P, Q) {                                   // x' = a x - b y + tx, y' = b x + a y + ty
  let n = P.length, sx = 0, sy = 0, su = 0, sv = 0, sxx = 0, sxu = 0, syv = 0, sxv = 0, syu = 0;
  for (let i = 0; i < n; i++) { const [x, y] = P[i], [u, v] = Q[i]; sx += x; sy += y; su += u; sv += v; sxx += x * x + y * y; sxu += x * u; syv += y * v; sxv += x * v; syu += y * u; }
  // normal equations of the 4-parameter model
  const A = [[sxx, 0, sx, sy], [0, sxx, -sy, sx], [sx, -sy, n, 0], [sy, sx, 0, n]];
  const bvec = [sxu + syv, sxv - syu, su, sv];
  const p = solve4(A, bvec); const [a, b, tx, ty] = p;
  return [[a, -b, tx], [b, a, ty]];
}
function solve4(A, b) {
  const M = A.map((r, i) => [...r, b[i]]); const n = 4;
  for (let c = 0; c < n; c++) {
    let piv = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[piv][c])) piv = r;
    [M[c], M[piv]] = [M[piv], M[c]];
    for (let r = 0; r < n; r++) if (r !== c) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  return M.map((r, i) => r[n] / r[i]);
}
const err2 = (M, P, Q) => P.map(([x, y], i) => { const u = M[0][0] * x + M[0][1] * y + M[0][2] - Q[i][0], v = M[1][0] * x + M[1][1] * y + M[1][2] - Q[i][1]; return u * u + v * v; });
const median = (a) => { const s = [...a].sort((x, y) => x - y); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
function estimateAffinePartialLMedS(P, Q) {
  let best = null;
  for (let i = 0; i < P.length; i++) for (let j = i + 1; j < P.length; j++) {
    const M = fitLS([P[i], P[j]], [Q[i], Q[j]]); const med = median(err2(M, P, Q));
    if (!best || med < best.med) best = { med, M };
  }
  const sigma = Math.max(2.5 * 1.4826 * (1 + 5 / (P.length - 2)) * Math.sqrt(best.med), 0.001);
  const e = err2(best.M, P, Q); const idx = e.map((v, i) => (v <= sigma * sigma ? i : -1)).filter((i) => i >= 0);
  return fitLS(idx.map((i) => P[i]), idx.map((i) => Q[i]));
}
function invertAffine(M) {
  const [[a, b, c], [d, e, f]] = M; const det = a * e - b * d;
  const ia = e / det, ib = -b / det, id = -d / det, ie = a / det;
  return [[ia, ib, -(ia * c + ib * f)], [id, ie, -(id * c + ie * f)]];
}
function pts5From(lm) {
  const P = (i) => lm[i];
  let eA = P(MP_EYE_A), eB = P(MP_EYE_B), mA = P(MP_MOUTH_A), mB = P(MP_MOUTH_B);
  const [e0, e1] = eA[0] <= eB[0] ? [eA, eB] : [eB, eA]; const [m0, m1] = mA[0] <= mB[0] ? [mA, mB] : [mB, mA];
  return [e0, e1, P(MP_NOSE), m0, m1].map(([x, y]) => [Math.fround(x), Math.fround(y)]);
}

// ------------------------------------------------------------------ model input + inference
function clahe224(crop256) {
  const small = new cv.Mat(); cv.resize(crop256, small, new cv.Size(B, B), 0, 0, cv.INTER_AREA);
  const lab = new cv.Mat(); cv.cvtColor(small, lab, cv.COLOR_RGB2Lab);
  const ch = new cv.MatVector(); cv.split(lab, ch);
  const L = ch.get(0), L2 = new cv.Mat(); const cl = new cv.CLAHE(2.0, new cv.Size(8, 8)); cl.apply(L, L2);
  ch.set(0, L2); cv.merge(ch, lab); const rgb = new cv.Mat(); cv.cvtColor(lab, rgb, cv.COLOR_Lab2RGB);
  [small, lab, L, L2].forEach((m) => m.delete()); ch.delete(); cl.delete();
  return rgb;
}
function toTensor(rgbData) {                       // Uint8 RGB HxWx3 -> normalised NCHW float32
  const n = B * B, out = new Float32Array(3 * n), { mean, std } = META;
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) out[c * n + i] = (Math.fround(rgbData[i * 3 + c] / 255) - mean[c]) / std[c];
  return new ort.Tensor('float32', out, [1, 3, B, B]);
}
const softmax = (z) => { const m = Math.max(...z); const e = z.map((v) => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };
async function runModels(tensor) {
  const res = [];
  for (const s of sessions) {                       // a fresh copy per model: the worker takes ownership of the buffer
    const o = await s.run({ input: new ort.Tensor('float32', tensor.data.slice(), tensor.dims) });
    res.push({ probs: softmax(Array.from(o.logits.data)), feats: o.feats.data });
  }
  return res;
}

// ------------------------------------------------------------------ CAMs (= pytorch-grad-cam on features.norm5)
const minmax = (a) => { let mn = Infinity, mx = -Infinity; for (const v of a) { if (v < mn) mn = v; } const b = a.map((v) => v - mn); for (const v of b) if (v > mx) mx = v; return b.map((v) => v / (1e-7 + mx)); };
function camLow(feats, W, cls, method) {
  const K = 1024, HW = 49, cam = new Float64Array(HW);
  for (let k = 0; k < K; k++) {
    const g = W[cls * K + k] / HW; let wk;
    if (method === 'gc') wk = g;
    else {
      let sA = 0; for (let j = 0; j < HW; j++) sA += feats[k * HW + j];
      const g2 = g * g, g3 = g2 * g; const aij = g !== 0 ? g2 / (2 * g2 + sA * g3 + 1e-6) : 0;
      wk = HW * Math.max(g, 0) * aij;
    }
    if (wk !== 0) for (let j = 0; j < HW; j++) cam[j] += wk * feats[k * HW + j];
  }
  return minmax(minmax(Array.from(cam, (v) => Math.max(v, 0))));
}
function upsample(low, size) {                     // = cam_xai.upsample
  const m = cv.matFromArray(7, 7, cv.CV_32F, minmax(low)); const u = new cv.Mat();
  cv.resize(m, u, new cv.Size(size, size), 0, 0, cv.INTER_LINEAR);
  const out = minmax(Array.from(u.data32F)); m.delete(); u.delete(); return Float32Array.from(out);
}
function explain(face, cls, method) {
  const key = `${cls}|${method}`; if (face.cams[key]) return face.cams[key];
  const lows = face.runs.map((r, i) => camLow(r.feats, classifiers[i], cls, method));
  const low = lows[0].map((_, j) => lows.reduce((s, l) => s + l[j], 0) / lows.length);
  const up = upsample(low, B);
  const tot = up.reduce((a, b) => a + b, 0); const regions = {}; const cell = B / 8;
  const regionOf = Array.from({ length: 8 }, () => Array(8).fill('other'));
  for (const [r, cells] of Object.entries(REGION_CELLS)) for (const [i, j] of cells) regionOf[i][j] = r;
  for (const r of [...Object.keys(REGION_CELLS), 'other']) regions[r] = 0;
  for (let y = 0; y < B; y++) for (let x = 0; x < B; x++) regions[regionOf[Math.floor(y / cell)][Math.floor(x / cell)]] += up[y * B + x] / tot;
  let faceMass = null, faceArea = null;
  if (face.mask) { let s = 0, a = 0; for (let i = 0; i < B * B; i++) if (face.mask[i]) { s += up[i]; a++; } faceMass = s / tot; faceArea = a / (B * B); }
  let spread = 0; for (let j = 0; j < 49; j++) { const m = lows.reduce((s, l) => s + l[j], 0) / lows.length; spread += Math.sqrt(lows.reduce((s, l) => s + (l[j] - m) ** 2, 0) / lows.length); }
  return (face.cams[key] = { low, up, regions, faceMass, faceArea, spread: spread / 49, n: lows.length });
}

// ------------------------------------------------------------------ analyse one photo
const tick = () => new Promise((r) => setTimeout(r, 0));
async function analyse(file) {
  setStatus('Opening the photo', true); await tick();
  const t0 = performance.now();
  const raw = await loadPhoto(file);
  state.run++; disposePhoto(); const eq = await equalise(raw); raw.delete();
  const eqId = imageDataFromRGB(eq); const W = eq.cols, H = eq.rows;
  setStatus('Finding faces', true); await tick();
  const det = landmarker.detect(eqId);
  const faces = [];
  for (const nl of det.faceLandmarks || []) {
    const lm = nl.map((p) => [p.x * W, p.y * H]);
    const xs = lm.map((p) => p[0]), ys = lm.map((p) => p[1]);
    const box = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
    const pts5 = pts5From(lm);
    const iod = Math.hypot(pts5[1][0] - pts5[0][0], pts5[1][1] - pts5[0][1]); if (iod <= 1e-3) continue;
    const roll = Math.atan2(pts5[1][1] - pts5[0][1], pts5[1][0] - pts5[0][0]) * 180 / Math.PI;
    const pre = Math.min(1, 2 * TEMPLATE.iod / iod);
    const M = estimateAffinePartialLMedS(pts5.map(([x, y]) => [Math.fround(x * pre), Math.fround(y * pre)]), TEMPLATE.tpl);
    let im2 = eq; if (pre < 1) { im2 = new cv.Mat(); cv.resize(eq, im2, new cv.Size(0, 0), pre, pre, cv.INTER_AREA); }
    const warped = new cv.Mat(); cv.warpAffine(im2, warped, cv.matFromArray(2, 3, cv.CV_64F, M.flat()), new cv.Size(SIZE, SIZE), cv.INTER_LINEAR, cv.BORDER_REPLICATE);
    if (im2 !== eq) im2.delete();
    const crop = await jpegRoundtrip(warped, 95); warped.delete();
    const rgb = clahe224(crop);
    const rgbData = new Uint8Array(rgb.data); rgb.delete();
    setStatus(det.faceLandmarks.length > 1 ? `Reading face ${faces.length + 1} of ${det.faceLandmarks.length}` : 'Reading the expression', true);
    const runs = await runModels(toTensor(rgbData));
    const probs = runs[0].probs.map((_, c) => runs.reduce((s, r) => s + r.probs[c], 0) / runs.length);
    // landmarks in model-input pixels -> face hull mask
    const k = B / SIZE; const ptsCrop = lm.map(([x, y]) => [(M[0][0] * x * pre + M[0][1] * y * pre + M[0][2]) * k, (M[1][0] * x * pre + M[1][1] * y * pre + M[1][2]) * k]);
    const ptMat = cv.matFromArray(ptsCrop.length, 1, cv.CV_32SC2, ptsCrop.flatMap(([x, y]) => [roundHalfEven(x), roundHalfEven(y)]));
    const hull = new cv.Mat(); cv.convexHull(ptMat, hull, false, true);
    const maskM = cv.Mat.zeros(B, B, cv.CV_8U); cv.fillConvexPoly(maskM, hull, new cv.Scalar(1));
    const mask = new Uint8Array(maskM.data); [ptMat, hull, maskM].forEach((m) => m.delete());
    const nose = pts5[2][0] - (pts5[0][0] + pts5[1][0]) / 2;
    const Minv = invertAffine(M); const c2p = Minv.map((r) => r.map((v) => v / pre));
    faces.push({ box, pts5, iod, roll, yaw: nose / iod, crop, rgbData, runs, probs, mask, c2p, cams: {} });
  }
  faces.sort((a, b) => (b.box[2] - b.box[0]) * (b.box[3] - b.box[1]) - (a.box[2] - a.box[0]) * (a.box[3] - a.box[1]));
  state.photo = { eq, eqId, W, H }; state.faces = faces; state.face = 0; state.cls = null;
  window.__fer = { faces, photo: state.photo };           // for the automatic test only
  if (!faces.length) { setStatus('No face found. Try a clear, front-facing photo where the face fills more of the picture.'); drawFaces(); $('results').hidden = true; $('details').hidden = true; $('empty').hidden = false; return; }
  const secs = ((performance.now() - t0) / 1000).toFixed(1);
  setStatus(faces.length === 1 ? `One face found. Analysed in ${secs} seconds.` : `${faces.length} faces found. Analysed in ${secs} seconds. Choose a face below the photo.`);
  $('empty').hidden = true; $('results').hidden = false; $('details').hidden = false;
  $('clearbtn').hidden = false; $('drop').classList.add('compact'); $('drop').querySelector('.drop-action').textContent = 'Choose another photo'; $('drop').querySelector('.drop-hint').textContent = 'or drag one here';
  renderAll();
}
function disposePhoto() { if (state.photo) state.photo.eq.delete(); for (const f of state.faces) f.crop.delete(); state.photo = null; state.faces = []; }

// ------------------------------------------------------------------ drawing
function jet(v) { // = cv2.COLORMAP_JET on np.uint8(255 * v)
  const m = cv.matFromArray(1, v.length, cv.CV_8U, Array.from(v, (x) => Math.floor(255 * Math.min(1, Math.max(0, x)))));
  const c = new cv.Mat(); cv.applyColorMap(m, c, cv.COLORMAP_JET); const out = new Uint8Array(c.data); m.delete(); c.delete(); return out; // BGR
}
function overlayRGB(rgb, cam, alpha, cover) {
  const n = cam.length, heat = jet(cam), out = new Uint8ClampedArray(n * 4);
  for (let i = 0; i < n; i++) {
    const inside = !cover || cover[i];
    for (let c = 0; c < 3; c++) { const base = rgb[i * 3 + c], h = heat[i * 3 + (2 - c)]; out[i * 4 + c] = inside ? (1 - alpha) * base + alpha * h : base * 0.55; }
    out[i * 4 + 3] = 255;
  }
  return out;
}
function putRGBA(canvas, data, w, h) { canvas.width = w; canvas.height = h; canvas.getContext('2d').putImageData(new ImageData(data, w, h), 0, 0); }
function rgbToRGBA(rgb, n) { const o = new Uint8ClampedArray(n * 4); for (let i = 0; i < n; i++) { o[i * 4] = rgb[i * 3]; o[i * 4 + 1] = rgb[i * 3 + 1]; o[i * 4 + 2] = rgb[i * 3 + 2]; o[i * 4 + 3] = 255; } return o; }

function drawFaces() {
  $('photocard').hidden = false;
  const c = $('photo'), { eqId, W, H } = state.photo; c.width = W; c.height = H;
  const ctx = c.getContext('2d'); ctx.putImageData(eqId, 0, 0);
  const t = Math.max(2, Math.round(Math.max(W, H) / 450)), fs = Math.max(16, Math.round(Math.max(W, H) / 48));
  ctx.font = `600 ${fs}px "Plex Sans", system-ui, sans-serif`; ctx.textBaseline = 'alphabetic';
  state.faces.forEach((f, i) => {
    const p = argmax(f.probs), sel = i === state.face, col = sel ? '#006A4E' : '#E8EFEC';
    const [x1, y1, x2, y2] = f.box; ctx.lineWidth = t * (sel ? 2 : 1); ctx.strokeStyle = col; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = state.faces.length > 1 ? `${i + 1}. ${META.classes[p]}` : META.classes[p];
    const tw = ctx.measureText(label).width, pad = fs * 0.35, yy = Math.max(fs + 2 * pad, y1 - t);
    ctx.fillStyle = col; ctx.fillRect(x1 - t / 2, yy - fs - 2 * pad, tw + 2 * pad, fs + 2 * pad);
    ctx.fillStyle = sel ? '#fff' : '#1A2421'; ctx.fillText(label, x1 - t / 2 + pad, yy - pad * 1.2);
  });
}
const argmax = (a) => a.reduce((b, v, i) => (v > a[b] ? i : b), 0);
const pct = (v) => `${(100 * v).toFixed(0)}%`;

function renderAll() {
  drawFaces();
  const sel = $('facesel'); sel.innerHTML = '';
  state.faces.forEach((f, i) => { const b = document.createElement('button'); b.type = 'button'; b.textContent = `Face ${i + 1}: ${META.classes[argmax(f.probs)]}`; b.setAttribute('aria-pressed', String(i === state.face)); b.onclick = () => { state.face = i; state.cls = null; $('explaincls').value = 'pred'; renderAll(); }; sel.appendChild(b); });
  sel.hidden = state.faces.length < 2;
  renderPrediction(); renderXAI(); renderPipeline(); resetFaith();
}
function clearResults() { disposePhoto(); state.run++; window.__fer = null; $('results').hidden = true; $('details').hidden = true; $('photocard').hidden = true; $('facesel').hidden = true; $('empty').hidden = false; }
function resetFaith() { $('faithout').innerHTML = ''; $('faithplot').hidden = true; $('faithprog').hidden = true; $('faithbtn').disabled = false; $('faithbtn').textContent = 'Run the check'; if (window.__fer) window.__fer.faith = null; }
function warnings(f) {
  const w = [], p = [...f.probs].sort((a, b) => b - a), order = f.probs.map((v, i) => i).sort((a, b) => f.probs[b] - f.probs[a]), C = META.classes;
  if (p[0] < LOW_CONF) w.push(`No expression is clearly ahead (the top one has ${pct(p[0])}). The photo may show a mixed or unclear expression.`);
  if (p[0] >= LOW_CONF && p[0] - p[1] < CLOSE_CALL) w.push(`${C[order[0]]} and ${C[order[1]]} are close. Treat both as possible.`);
  if (f.iod < SMALL_FACE_IOD) w.push('The face is small in the photo. A closer photo will give a more reliable result.');
  if (Math.abs(f.yaw) > TURNED_YAW) w.push('The face is turned to the side. The models learned from front-facing photos.');
  if (Math.abs(f.roll) > 25) w.push(`The head is tilted by about ${Math.abs(f.roll).toFixed(0)} degrees.`);
  return w;
}
function agreement(f) {
  const C = META.classes, tops = f.runs.map((r) => C[argmax(r.probs)]), n = tops.length;
  if (n === 1) return `The model chose ${tops[0]}.`;
  if (new Set(tops).size === 1) return `All ${n} models chose ${tops[0]}.`;
  const main = C[argmax(f.probs)], k = tops.filter((t) => t === main).length;
  return `${k} of ${n} models chose ${main}. The others chose ${tops.filter((t) => t !== main).join(' and ')}.`;
}
function renderPrediction() {
  const f = state.faces[state.face], C = META.classes, order = C.map((_, i) => i).sort((a, b) => f.probs[b] - f.probs[a]), top = order[0];
  const second = order[1], unsure = f.probs[top] < LOW_CONF || f.probs[top] - f.probs[second] < CLOSE_CALL;
  $('verdict').innerHTML = `<p class="label">${unsure ? 'Uncertain result' : 'Most likely expression'}${state.faces.length > 1 ? ` for face ${state.face + 1}` : ''}</p>
    <p class="expr${unsure ? ' unsure' : ''}">${C[top]}</p>
    <p class="conf">${pct(f.probs[top])} confidence${unsure ? `. Also possible: ${C[second]} (${pct(f.probs[second])})` : ''}</p>
    <p class="agree">${agreement(f)}</p>`;
  $('bars').innerHTML = order.map((i, r) => `<div class="bar${i === top ? ' top' : ''}" style="--i:${r}"><span class="lab">${C[i]}</span><span class="track"><span class="fill" style="width:${(100 * f.probs[i]).toFixed(1)}%"></span></span><span class="val">${pct(f.probs[i])}</span></div>`).join('');
  const w = warnings(f);
  $('notes').innerHTML = w.length ? `<div class="notes"><h3>Read this result with care</h3><ul>${w.map((x) => `<li>${x}</li>`).join('')}</ul></div>`
    : '<p class="clear">Clear result: one expression stands out and the face is well placed.</p>';
}
function currentCls() { const f = state.faces[state.face]; return state.cls === null ? argmax(f.probs) : state.cls; }
function renderXAI() {
  const f = state.faces[state.face], cls = currentCls(), C = META.classes, mname = state.method === 'gcpp' ? 'Grad-CAM++' : 'Grad-CAM';
  const ex = explain(f, cls, state.method), n = B * B;
  putRGBA($('cin'), rgbToRGBA(f.rgbData, n), B, B);
  putRGBA($('cov'), overlayRGB(f.rgbData, ex.up, state.alpha), B, B);
  putRGBA($('chm'), overlayRGB(new Uint8Array(n * 3), ex.up, 1.0), B, B);
  putRGBA($('cmpbase'), rgbToRGBA(f.rgbData, n), B, B);
  putRGBA($('cmpheat'), overlayRGB(f.rgbData, ex.up, Math.max(0.5, state.alpha)), B, B);
  $('cmpcap').textContent = `Heatmap for ${C[cls]}`;
  // heatmap on the whole photo
  const cam256 = new cv.Mat(); const upM = cv.matFromArray(B, B, cv.CV_32F, Array.from(ex.up)); cv.resize(upM, cam256, new cv.Size(SIZE, SIZE), 0, 0, cv.INTER_LINEAR);
  const { W, H, eqId } = state.photo; const Mc = cv.matFromArray(2, 3, cv.CV_64F, f.c2p.flat());
  const pm = new cv.Mat(), cov = new cv.Mat(), ones = new cv.Mat(SIZE, SIZE, cv.CV_32F, new cv.Scalar(1));
  cv.warpAffine(cam256, pm, Mc, new cv.Size(W, H), cv.INTER_LINEAR, cv.BORDER_CONSTANT, new cv.Scalar(0));
  cv.warpAffine(ones, cov, Mc, new cv.Size(W, H), cv.INTER_NEAREST, cv.BORDER_CONSTANT, new cv.Scalar(0));
  const rgb = new Uint8Array(W * H * 3); for (let i = 0; i < W * H; i++) { rgb[i * 3] = eqId.data[i * 4]; rgb[i * 3 + 1] = eqId.data[i * 4 + 1]; rgb[i * 3 + 2] = eqId.data[i * 4 + 2]; }
  const cover = Uint8Array.from(cov.data32F, (v) => (v > 0.5 ? 1 : 0));
  putRGBA($('cphoto'), overlayRGB(rgb, pm.data32F, state.alpha, cover), W, H);
  [cam256, upM, Mc, pm, cov, ones].forEach((m) => m.delete());
  const regs = Object.entries(ex.regions).sort((a, b) => b[1] - a[1]);
  $('regions').innerHTML = regs.map(([k, v], r) => `<div class="bar" style="--i:${r}"><span class="lab">${REGION_LABELS[k]}</span><span class="track"><span class="fill" style="width:${(100 * v / regs[0][1]).toFixed(1)}%"></span></span><span class="val">${pct(v)}</span></div>`).join('');
  const top3 = regs.filter(([k]) => k !== 'other').slice(0, 3);
  const isPred = cls === argmax(f.probs);
  $('xaitext').innerHTML = `<p>${isPred ? '' : `You are viewing ${C[cls]}, which is not the predicted expression. `}Red and yellow mark the areas that raised the score for <strong>${C[cls]}</strong> the most. Blue areas had little effect.</p>
    <p>The strongest areas were the ${top3.map(([k]) => REGION_LABELS[k].toLowerCase()).join(', ').replace(/, ([^,]*)$/, ' and $1')}.${ex.faceMass !== null ? ` ${pct(ex.faceMass)} of the heatmap falls on the face itself.` : ''}</p>
    <p class="hint">${mname}, averaged over ${ex.n} models.</p>`;
}
function renderPipeline() {
  const f = state.faces[state.face], { eqId, W, H } = state.photo;
  const [x1, y1, x2, y2] = f.box, pad = 0.35 * (x2 - x1);
  const zx = Math.max(0, x1 - pad), zy = Math.max(0, y1 - pad), zw = Math.min(W, x2 + pad) - zx, zh = Math.min(H, y2 + pad) - zy;
  const c1 = $('p1'); c1.width = Math.round(zw); c1.height = Math.round(zh); const ctx = c1.getContext('2d');
  ctx.putImageData(eqId, -zx, -zy); ctx.strokeStyle = '#E8EFEC'; ctx.lineWidth = Math.max(2, zw / 150); ctx.strokeRect(x1 - zx, y1 - zy, x2 - x1, y2 - y1);
  for (const [x, y] of f.pts5) { const r = Math.max(3, zw / 80); ctx.beginPath(); ctx.arc(x - zx, y - zy, r, 0, 2 * Math.PI); ctx.fillStyle = '#006A4E'; ctx.fill(); ctx.lineWidth = Math.max(1.5, r / 2.5); ctx.strokeStyle = '#fff'; ctx.stroke(); }
  putRGBA($('p2'), new Uint8ClampedArray(imageDataFromRGB(f.crop).data), SIZE, SIZE);
  const s = new cv.Mat(); cv.resize(f.crop, s, new cv.Size(B, B), 0, 0, cv.INTER_AREA); putRGBA($('p3'), new Uint8ClampedArray(imageDataFromRGB(s).data), B, B); s.delete();
  putRGBA($('p4'), rgbToRGBA(f.rgbData, B * B), B, B);
}

// ------------------------------------------------------------------ faithfulness (= cam_xai.del_ins, 16 px patches, 20 steps)
function mulberry32(a) { return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
async function delIns(f, cls, up, onStep) {
  const PATCH = 16, N = 20, ph = B / PATCH, np_ = ph * ph;
  const img = cv.matFromArray(B, B, cv.CV_32FC3, Array.from(f.rgbData)); const blur = new cv.Mat();
  cv.GaussianBlur(img, blur, new cv.Size(0, 0), 10, 10, cv.BORDER_REFLECT);
  const base = blur.data32F, orig = img.data32F;
  const score = new Float64Array(np_); for (let y = 0; y < B; y++) for (let x = 0; x < B; x++) score[Math.floor(y / PATCH) * ph + Math.floor(x / PATCH)] += up[y * B + x];
  const order = [...score.keys()].sort((a, b) => score[b] - score[a] || a - b);
  const counts = Array.from({ length: N + 1 }, (_, k) => Math.floor(k * np_ / N + 0.5));
  const curves = { del: [], ins: [] };
  for (const mode of ['del', 'ins']) for (let k = 0; k <= N; k++) {
    const on = new Uint8Array(np_); for (let i = 0; i < counts[k]; i++) on[order[i]] = 1;
    const t = new Float32Array(3 * B * B), { mean, std } = META;
    for (let y = 0; y < B; y++) for (let x = 0; x < B; x++) {
      const m = on[Math.floor(y / PATCH) * ph + Math.floor(x / PATCH)], useBase = mode === 'del' ? m : !m, i = y * B + x;
      for (let c = 0; c < 3; c++) t[c * B * B + i] = ((useBase ? base : orig)[i * 3 + c] / 255 - mean[c]) / std[c];
    }
    const runs = await runModels(new ort.Tensor('float32', t, [1, 3, B, B]));
    curves[mode].push(runs.reduce((s, r) => s + r.probs[cls], 0) / runs.length);
    onStep(); await new Promise((r) => setTimeout(r, 0));
  }
  img.delete(); blur.delete(); return curves;
}
const auc = (c) => { let s = 0; for (let i = 1; i < c.length; i++) s += (c[i] + c[i - 1]) / 2 / (c.length - 1); return s; };
async function runFaith() {
  const run = state.run, face = state.face, f = state.faces[face], cls = currentCls(), ex = explain(f, cls, state.method);
  const rnd = mulberry32(0), r = new Float32Array(B * B).map(() => rnd());
  const total = 84; let done = 0; const prog = $('faithprog'); prog.hidden = false;
  const step = () => { done++; prog.value = done / total; };
  $('faithbtn').disabled = true; $('faithbtn').textContent = 'Checking…'; $('faithout').innerHTML = '<p class="hint">Testing 84 partly covered versions of the face.</p>';
  await new Promise((r) => setTimeout(r, 30));
  const a = await delIns(f, cls, ex.up, step), b = await delIns(f, cls, r, step);
  if (run !== state.run || face !== state.face || cls !== currentCls()) return;   // the user moved on
  const res = { del: a.del, ins: a.ins, rdel: b.del, rins: b.ins };
  const A = { del: auc(res.del), ins: auc(res.ins), rdel: auc(res.rdel), rins: auc(res.rins) };
  drawFaith(res, A, META.classes[cls]);
  const gd = A.del < A.rdel, gi = A.ins > A.rins;
  const verdict = gd && gi ? 'The heatmap passed. Covering the highlighted areas lowered the confidence faster than covering random areas, and showing them first raised it faster.'
    : gd || gi ? 'The heatmap passed one of the two tests. Use it as a rough guide only for this face.'
    : 'The heatmap did not pass for this face. The highlighted areas mattered no more than random areas, so do not rely on it here.';
  $('faithout').innerHTML = `<p><strong>${verdict}</strong></p>
   <p class="hint">Area under the curve: covering ${A.del.toFixed(2)} (random ${A.rdel.toFixed(2)}, lower is better); revealing ${A.ins.toFixed(2)} (random ${A.rins.toFixed(2)}, higher is better). The face was split into 16 × 16 pixel squares and blurred in 20 steps.</p>`;
  prog.hidden = true; $('faithbtn').disabled = false; $('faithbtn').textContent = 'Run the check again'; window.__fer.faith = { res, A };
}
function drawFaith(res, A, cname) {
  const c = $('faithplot'); c.hidden = false;
  const cssW = c.parentElement.clientWidth, dpr = window.devicePixelRatio || 1, stacked = cssW < 600;
  const pw = stacked ? cssW - 48 : (cssW - 120) / 2, ph = Math.min(200, pw * 0.6), panelH = ph + 70;
  const cssH = stacked ? 2 * panelH : panelH;
  c.style.height = `${cssH}px`; c.width = Math.round(cssW * dpr); c.height = Math.round(cssH * dpr);
  const ctx = c.getContext('2d'); ctx.scale(dpr, dpr); ctx.clearRect(0, 0, cssW, cssH);
  const font = (w, sz) => `${w} ${sz}px "Plex Sans", system-ui, sans-serif`;
  [['del', 'rdel', 'Covering the most important areas first'], ['ins', 'rins', 'Revealing the most important areas first']].forEach(([k, rk, title], p) => {
    const ox = stacked ? 36 : 40 + p * (pw + 60), oy = (stacked ? p * panelH : 0) + 28;
    ctx.fillStyle = '#1A2421'; ctx.font = font(600, 13); ctx.fillText(title, ox, oy - 12);
    ctx.strokeStyle = '#CBD5D1'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ox, oy + ph); ctx.lineTo(ox + pw, oy + ph); ctx.stroke();
    ctx.fillStyle = '#4A5753'; ctx.font = font(400, 11); ctx.textAlign = 'right'; ctx.fillText('100%', ox - 4, oy + 8); ctx.fillText('0', ox - 4, oy + ph); ctx.textAlign = 'left';
    ctx.fillText(`Share of the face changed`, ox, oy + ph + 16); ctx.fillText(`Confidence for ${cname}`, ox, oy + ph + 32);
    const line = (arr, col, dash, w) => { ctx.beginPath(); ctx.setLineDash(dash); ctx.strokeStyle = col; ctx.lineWidth = w; arr.forEach((v, i) => { const x = ox + pw * i / (arr.length - 1), y = oy + ph * (1 - v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); ctx.setLineDash([]); };
    line(res[rk], '#9DAFA8', [5, 4], 1.5); line(res[k], '#006A4E', [], 2.5);
    ctx.font = font(500, 11); ctx.fillStyle = '#006A4E'; ctx.textAlign = 'right'; ctx.fillText('heatmap order', ox + pw, oy + 12); ctx.fillStyle = '#6B7B76'; ctx.fillText('random order', ox + pw, oy + 27); ctx.textAlign = 'left';
  });
}

// ------------------------------------------------------------------ report PNG (made on the device)
function makeReport() {
  const f = state.faces[state.face], cls = currentCls(), ex = explain(f, cls, state.method), C = META.classes;
  const c = document.createElement('canvas'); c.width = 1240; c.height = 520; const ctx = c.getContext('2d');
  const font = (w, sz, fam = 'Plex Sans') => `${w} ${sz}px "${fam}", system-ui, sans-serif`;
  ctx.fillStyle = '#FAFBFA'; ctx.fillRect(0, 0, c.width, c.height);
  ctx.fillStyle = '#4A5753'; ctx.font = font(400, 14); ctx.fillText('Facial Expression Recognition for Bangladeshi Children', 40, 44);
  ctx.fillStyle = '#004D39'; ctx.font = font(500, 44, 'Plex Serif'); const top = argmax(f.probs); ctx.fillText(C[top], 40, 100);
  ctx.fillStyle = '#1A2421'; ctx.font = font(400, 18); ctx.fillText(`${pct(f.probs[top])} confidence. ${agreement(f)}`, 40, 132);
  const mname = state.method === 'gcpp' ? 'Grad-CAM++' : 'Grad-CAM';
  [['cin', 'Face as the model sees it'], ['cov', `${mname} for ${C[cls]}`], ['chm', 'Heatmap alone']].forEach(([id, t], i) => { ctx.drawImage($(id), 40 + i * 250, 170, 230, 230); ctx.fillStyle = '#4A5753'; ctx.font = font(400, 13); ctx.fillText(t, 40 + i * 250, 422); });
  const order = C.map((_, i) => i).sort((a, b) => f.probs[b] - f.probs[a]);
  order.forEach((k, j) => { const y = 176 + j * 28; ctx.fillStyle = '#1A2421'; ctx.font = font(k === top ? 600 : 400, 14); ctx.fillText(C[k], 820, y + 13); ctx.fillStyle = '#EEF2F0'; ctx.fillRect(920, y + 2, 230, 12); ctx.fillStyle = k === top ? '#006A4E' : '#9DAFA8'; ctx.fillRect(920, y + 2, 230 * f.probs[k], 12); ctx.fillStyle = '#4A5753'; ctx.font = font(400, 13); ctx.fillText(pct(f.probs[k]), 1160, y + 13); });
  const w = warnings(f); ctx.font = font(400, 13); ctx.fillStyle = w.length ? '#7A4A00' : '#004D39';
  ctx.fillText(w.length ? `Note: ${w[0]}` : 'Clear result: one expression stands out and the face is well placed.', 40, 462);
  ctx.fillStyle = '#4A5753'; ctx.fillText('Trained on posed expressions of boys aged 8 to 12 from Lakshmipur, Bangladesh. For research and teaching only, not for diagnosis.', 40, 486);
  ctx.fillText('Department of Computer Science and Engineering, Daffodil International University', 40, 506);
  const a = document.createElement('a'); a.download = `expression_result_${new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-')}.png`; a.href = c.toDataURL('image/png'); a.click();
}

// ------------------------------------------------------------------ about + wiring
function fillAbout() {
  const rows = META.test_results.map((r) => `<tr><td>Model ${r.seed + 1}</td><td>${(100 * r.accuracy).toFixed(1)}%</td><td>${r.macro_f1.toFixed(3)}</td></tr>`).join('');
  const m = META.test_results.reduce((s, r) => s + r.macro_f1, 0) / META.test_results.length;
  $('abouttable').innerHTML = `<table><thead><tr><th scope="col">Model</th><th scope="col">Accuracy</th><th scope="col">Macro-F1</th></tr></thead><tbody>${rows}</tbody></table><p class="hint">Macro-F1 gives each expression equal weight. Average over the three models: ${m.toFixed(3)}.</p>`;
}
function setStatus(t, busy = false) { $('status').textContent = t; $('status').classList.toggle('busy', busy); }
function wire() {
  const handle = async (file) => {
    if (!file) return;
    if (state.busy) { setStatus('Please wait until the current analysis or check is finished.'); return; }
    if (!file.type.startsWith('image/') && !/\.(jpe?g|png|webp|bmp|gif|heic|heif|avif)$/i.test(file.name)) { setStatus('This file is not a photo. Choose a JPG or PNG image.'); return; }
    state.busy = true;
    try { await analyse(file); }
    catch (e) {
      console.error(e);
      clearResults();
      setStatus(e.message === 'UNREADABLE' ? 'This photo could not be opened in this browser. Save it as JPG or PNG and try again (iPhone HEIC photos may need converting).' : `Something went wrong while analysing the photo (${e.message}). Reload the page and try again.`);
    } finally { state.busy = false; $('file').value = ''; }
  };
  $('file').addEventListener('change', (e) => handle(e.target.files[0]));
  const drop = $('drop');
  ['dragover', 'dragenter'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('hover'); }));
  ['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove('hover')));
  drop.addEventListener('drop', (e) => { e.preventDefault(); handle(e.dataTransfer.files[0]); });
  window.addEventListener('paste', (e) => { const it = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith('image/')); if (it) handle(it.getAsFile()); });
  const sel = $('explaincls'); sel.innerHTML = '<option value="pred">Predicted expression</option>' + META.classes.map((c, i) => `<option value="${i}">${c}</option>`).join('');
  sel.onchange = () => { state.cls = sel.value === 'pred' ? null : +sel.value; renderXAI(); resetFaith(); };
  $('alpha').oninput = (e) => { state.alpha = +e.target.value; renderXAI(); };
  $('faithbtn').onclick = async () => {
    if (state.busy) return;
    state.busy = true;
    try { await runFaith(); }
    catch (e) { console.error(e); $('faithout').textContent = `The check could not finish (${e.message}).`; $('faithbtn').disabled = false; $('faithbtn').textContent = 'Run the check'; $('faithprog').hidden = true; }
    finally { state.busy = false; }
  };
  $('reportbtn').onclick = makeReport;
  $('clearbtn').onclick = () => {
    if (state.busy) return;
    clearResults(); setStatus('Photo removed.');
    $('drop').classList.remove('compact'); $('drop').querySelector('.drop-action').textContent = 'Choose a photo';
    $('drop').querySelector('.drop-hint').textContent = 'or drag one here. On a phone you can take a new photo.';
    $('clearbtn').hidden = true; $('file').focus();
  };
  const mini = $('minibar');
  new IntersectionObserver(([e]) => {
    const show = !e.isIntersecting; mini.classList.toggle('show', show); mini.setAttribute('aria-hidden', String(!show));
    mini.querySelectorAll('a').forEach((a) => { a.tabIndex = show ? 0 : -1; });
  }).observe(document.querySelector('.site-header'));
  const links = [...document.querySelectorAll('.site-nav a, .mini-nav a')];
  const sectionObs = new IntersectionObserver((ents) => ents.forEach((e) => {
    if (e.isIntersecting) links.forEach((a) => a.classList.toggle('active', a.getAttribute('href') === `#${e.target.id}`));
  }), { rootMargin: '-45% 0px -50% 0px' });
  ['analyse', 'method', 'about'].forEach((id) => sectionObs.observe($(id)));
}
let rz; window.addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { const F = window.__fer?.faith; if (F && !$('faithplot').hidden) drawFaith(F.res, F.A, META.classes[currentCls()]); }, 150); });
init().then(() => { if (META) wire(); });
