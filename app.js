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
const REGION_LABELS = { forehead: 'Forehead', brows: 'Eyebrows', eyes: 'Eyes', nose: 'Nose', cheeks: 'Cheeks', mouth: 'Mouth', chin: 'Chin', other: 'Edges / outside' };
const COLORS = { Anger: '#d62728', Contempt: '#8c564b', Disgust: '#2ca02c', Fear: '#9467bd', Happiness: '#ff9f00', Neutral: '#7f7f7f', Sadness: '#1f77b4', Surprise: '#17becf' };

let cv, landmarker, sessions = [], classifiers = [], META;
const state = { photo: null, faces: [], face: 0, cls: null, method: 'gcpp', alpha: 0.45 };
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
    const tick = (n) => { loaded += n; bar.style.width = `${Math.min(99, 100 * loaded / expected).toFixed(0)}%`; };
    msg.textContent = 'Loading image tools…';
    cv = window.cv; if (cv instanceof Promise) cv = await cv; else if (!cv.Mat) await new Promise((r) => { cv.onRuntimeInitialized = r; });
    msg.textContent = 'Loading face landmark model…';
    const vision = await FilesetResolver.forVisionTasks('lib/wasm');
    landmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: { modelAssetPath: 'models/face_landmarker.task', delegate: 'CPU' }, runningMode: 'IMAGE', numFaces: 6,
    });
    msg.textContent = 'Loading the 3 expression models (about 43 MB, only the first time)…';
    ort.env.wasm.wasmPaths = new URL('lib/', location.href).href;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    for (const f of files) {
      const bytes = await fetchWithProgress(f, tick);
      sessions.push(await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }));
    }
    for (const s of META.seeds) classifiers.push(new Float32Array(await (await fetch(`models/b_seed${s}_classifier.f32`)).arrayBuffer()));
    bar.style.width = '100%'; $('loading').hidden = true; $('ready').hidden = false;
    fillAbout();
  } catch (e) { msg.textContent = `Could not start: ${e.message}. Please use a recent Chrome, Edge, Firefox or Safari.`; console.error(e); }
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
  const bmp = await createImageBitmap(file, { imageOrientation: 'from-image', colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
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
  for (const s of sessions) { const o = await s.run({ input: tensor }); res.push({ probs: softmax(Array.from(o.logits.data)), feats: o.feats.data }); }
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
async function analyse(file) {
  setStatus('Working…', true);
  const t0 = performance.now();
  disposePhoto();
  const raw = await loadPhoto(file); const eq = await equalise(raw); raw.delete();
  const eqId = imageDataFromRGB(eq); const W = eq.cols, H = eq.rows;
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
  if (!faces.length) { setStatus('No face was found. Use a clear photo where the face is visible, frontal and not too small.'); drawFaces(); $('results').hidden = true; return; }
  setStatus(`Done in ${((performance.now() - t0) / 1000).toFixed(1)} s · ${faces.length} face(s) · your photo stayed on this device.`);
  $('results').hidden = false; renderAll();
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
  const t = Math.max(2, Math.round(Math.max(W, H) / 400)); ctx.font = `bold ${Math.max(16, Math.round(Math.max(W, H) / 45))}px system-ui, sans-serif`;
  state.faces.forEach((f, i) => {
    const p = argmax(f.probs), name = META.classes[p], col = COLORS[name];
    const [x1, y1, x2, y2] = f.box; ctx.lineWidth = t * (i === state.face ? 2 : 1); ctx.strokeStyle = col; ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `#${i + 1} ${name} ${(100 * f.probs[p]).toFixed(0)}%`; const tw = ctx.measureText(label).width, th = parseInt(ctx.font.match(/(\d+)px/)[1], 10);
    const yy = Math.max(th + 6, y1 - 6); ctx.fillStyle = col; ctx.fillRect(x1, yy - th - 4, tw + 10, th + 8); ctx.fillStyle = '#fff'; ctx.fillText(label, x1 + 5, yy);
  });
}
const argmax = (a) => a.reduce((b, v, i) => (v > a[b] ? i : b), 0);
const pct = (v) => `${(100 * v).toFixed(0)}%`;

function renderAll() {
  drawFaces();
  const sel = $('facesel'); sel.innerHTML = '';
  state.faces.forEach((f, i) => { const b = document.createElement('button'); b.textContent = `Face #${i + 1}: ${META.classes[argmax(f.probs)]}`; b.className = i === state.face ? 'on' : ''; b.onclick = () => { state.face = i; state.cls = null; $('explaincls').value = 'pred'; renderAll(); }; sel.appendChild(b); });
  sel.hidden = state.faces.length < 2;
  renderPrediction(); renderXAI(); renderPipeline(); $('faithout').innerHTML = ''; $('faithplot').hidden = true;
}
function warnings(f) {
  const w = [], p = [...f.probs].sort((a, b) => b - a), order = f.probs.map((v, i) => i).sort((a, b) => f.probs[b] - f.probs[a]), C = META.classes;
  if (p[0] < LOW_CONF) w.push(`Low confidence: the top expression has only ${pct(p[0])}.`);
  if (p[0] - p[1] < CLOSE_CALL) w.push(`Close call between ${C[order[0]]} (${pct(p[0])}) and ${C[order[1]]} (${pct(p[1])}).`);
  const tops = f.runs.map((r) => C[argmax(r.probs)]); if (new Set(tops).size > 1) w.push(`The ${tops.length} models do not agree (they say: ${tops.join(', ')}).`);
  if (f.iod < SMALL_FACE_IOD) w.push(`The face is small in the photo (eye distance ${f.iod.toFixed(0)} px). Use a closer photo if possible.`);
  if (Math.abs(f.yaw) > TURNED_YAW) w.push('The face is turned to the side. The models were trained on mostly frontal faces.');
  if (Math.abs(f.roll) > 25) w.push(`The head is strongly tilted (${f.roll.toFixed(0)} degrees).`);
  return w;
}
function renderPrediction() {
  const f = state.faces[state.face], C = META.classes, order = C.map((_, i) => i).sort((a, b) => f.probs[b] - f.probs[a]);
  $('bars').innerHTML = order.map((i) => `<div class="bar"><span class="lab">${C[i]}</span><span class="track"><span class="fill" style="width:${(100 * f.probs[i]).toFixed(1)}%;background:${COLORS[C[i]]}"></span></span><span class="val">${pct(f.probs[i])}</span></div>`).join('');
  const w = warnings(f), top = order[0];
  $('verdict').innerHTML = `<h3>Predicted expression: <b style="color:${COLORS[C[top]]}">${C[top]}</b> (${pct(f.probs[top])})</h3>
    <p>Second choice: ${C[order[1]]} (${pct(f.probs[order[1]])}). Average of ${f.runs.length} models; each model's top answer: ${f.runs.map((r) => `${C[argmax(r.probs)]} ${pct(Math.max(...r.probs))}`).join(', ')}.</p>
    ${w.length ? `<div class="warn"><b>Please note:</b><ul>${w.map((x) => `<li>${x}</li>`).join('')}</ul></div>` : `<p class="ok">No warnings: one clear answer, the models agree, and the face is clear and frontal.</p>`}`;
}
function currentCls() { const f = state.faces[state.face]; return state.cls === null ? argmax(f.probs) : state.cls; }
function renderXAI() {
  const f = state.faces[state.face], cls = currentCls(), C = META.classes, mname = state.method === 'gcpp' ? 'Grad-CAM++' : 'Grad-CAM';
  const ex = explain(f, cls, state.method), n = B * B;
  putRGBA($('cin'), rgbToRGBA(f.rgbData, n), B, B);
  putRGBA($('cov'), overlayRGB(f.rgbData, ex.up, state.alpha), B, B);
  putRGBA($('chm'), overlayRGB(new Uint8Array(n * 3), ex.up, 1.0), B, B);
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
  $('regions').innerHTML = regs.map(([k, v]) => `<div class="bar"><span class="lab">${REGION_LABELS[k]}</span><span class="track"><span class="fill" style="width:${(100 * v / regs[0][1]).toFixed(1)}%;background:#1f77b4"></span></span><span class="val">${pct(v)}</span></div>`).join('');
  const top3 = regs.filter(([k]) => k !== 'other').slice(0, 3);
  $('xaitext').innerHTML = `<p><b>${mname}</b> for <b>${C[cls]}</b> (${cls === argmax(f.probs) ? 'the predicted expression' : 'not the predicted expression'}). Red = areas that pushed the models towards ${C[cls]}; blue = little effect.</p>
    <p>Most important face areas: ${top3.map(([k, v]) => `${REGION_LABELS[k]} ${pct(v)}`).join(', ')}.</p>
    ${ex.faceMass !== null ? `<p>${pct(ex.faceMass)} of the heatmap lies on the face (the face covers ${pct(ex.faceArea)} of the model input).</p>` : ''}
    <p class="muted">Heatmaps of the ${ex.n} models were averaged (mean spread between models ${ex.spread.toFixed(2)} on a 0-1 scale).</p>`;
}
function renderPipeline() {
  const f = state.faces[state.face], { eqId, W, H } = state.photo;
  const [x1, y1, x2, y2] = f.box, pad = 0.35 * (x2 - x1);
  const zx = Math.max(0, x1 - pad), zy = Math.max(0, y1 - pad), zw = Math.min(W, x2 + pad) - zx, zh = Math.min(H, y2 + pad) - zy;
  const c1 = $('p1'); c1.width = Math.round(zw); c1.height = Math.round(zh); const ctx = c1.getContext('2d');
  ctx.putImageData(eqId, -zx, -zy); ctx.strokeStyle = '#00c800'; ctx.lineWidth = Math.max(2, zw / 150); ctx.strokeRect(x1 - zx, y1 - zy, x2 - x1, y2 - y1);
  ctx.fillStyle = '#ff0000'; for (const [x, y] of f.pts5) { ctx.beginPath(); ctx.arc(x - zx, y - zy, Math.max(3, zw / 90), 0, 2 * Math.PI); ctx.fill(); }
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
    onStep();
  }
  img.delete(); blur.delete(); return curves;
}
const auc = (c) => { let s = 0; for (let i = 1; i < c.length; i++) s += (c[i] + c[i - 1]) / 2 / (c.length - 1); return s; };
async function runFaith() {
  const f = state.faces[state.face], cls = currentCls(), ex = explain(f, cls, state.method);
  const rnd = mulberry32(0), r = new Float32Array(B * B).map(() => rnd());
  const total = 84; let done = 0; const prog = $('faithprog'); prog.hidden = false;
  const step = () => { done++; prog.value = done / total; };
  $('faithbtn').disabled = true; $('faithout').innerHTML = '<p class="muted">Running 84 test images through the models…</p>';
  await new Promise((r) => setTimeout(r, 30));
  const a = await delIns(f, cls, ex.up, step), b = await delIns(f, cls, r, step);
  const res = { del: a.del, ins: a.ins, rdel: b.del, rins: b.ins };
  const A = { del: auc(res.del), ins: auc(res.ins), rdel: auc(res.rdel), rins: auc(res.rins) };
  drawFaith(res, A, META.classes[cls]);
  const gd = A.del < A.rdel, gi = A.ins > A.rins;
  $('faithout').innerHTML = `<p>Deletion AUC: heatmap ${A.del.toFixed(2)} vs random ${A.rdel.toFixed(2)} (lower is better). Insertion AUC: heatmap ${A.ins.toFixed(2)} vs random ${A.rins.toFixed(2)} (higher is better).</p>
   <p><b>${gd && gi ? 'The heatmap passes both checks:' : gd || gi ? 'The heatmap passes only part of the check' : 'The heatmap fails this check'}</b> ${gd && gi ? 'hiding the red areas lowers the probability faster than hiding random areas, and showing them first raises it faster.' : 'for this face, so read it with care.'}</p>
   <p class="muted">Method as in the thesis: 16 x 16 patches blurred (sigma 10) in 20 steps; one random order as the baseline.</p>`;
  prog.hidden = true; $('faithbtn').disabled = false; window.__fer.faith = { res, A };
}
function drawFaith(res, A, cname) {
  const c = $('faithplot'); c.hidden = false; const w = c.width = 860, h = c.height = 300, ctx = c.getContext('2d');
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, w, h); ctx.font = '12px system-ui';
  [['del', 'rdel', 'Deletion: hide most important parts first', 0], ['ins', 'rins', 'Insertion: show most important parts first', 1]].forEach(([k, rk, title, p]) => {
    const ox = 50 + p * 430, oy = 30, pw = 360, phh = 220;
    ctx.strokeStyle = '#999'; ctx.strokeRect(ox, oy, pw, phh); ctx.fillStyle = '#222'; ctx.fillText(title, ox, 18);
    ctx.fillText('0', ox - 12, oy + phh); ctx.fillText('1', ox - 12, oy + 8); ctx.fillText(`% of face changed → (P of ${cname} ↑)`, ox + 60, oy + phh + 18);
    const line = (arr, col, dash) => { ctx.beginPath(); ctx.setLineDash(dash); ctx.strokeStyle = col; ctx.lineWidth = 2; arr.forEach((v, i) => { const x = ox + pw * i / (arr.length - 1), y = oy + phh * (1 - v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); ctx.setLineDash([]); };
    line(res[rk], '#888', [5, 4]); line(res[k], '#d62728', []);
    ctx.fillStyle = '#d62728'; ctx.fillText(`heatmap order (AUC ${A[k].toFixed(2)})`, ox + 8, oy + 16); ctx.fillStyle = '#666'; ctx.fillText(`random order (AUC ${A[rk].toFixed(2)})`, ox + 8, oy + 32);
  });
}

// ------------------------------------------------------------------ report PNG (made on the device)
function makeReport() {
  const f = state.faces[state.face], cls = currentCls(), ex = explain(f, cls, state.method), C = META.classes;
  const c = document.createElement('canvas'); c.width = 1200; c.height = 420; const ctx = c.getContext('2d');
  ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height); ctx.fillStyle = '#111'; ctx.font = 'bold 18px system-ui';
  ctx.fillText(`Prediction: ${C[argmax(f.probs)]} (${pct(Math.max(...f.probs))}) · mean of ${f.runs.length} DenseNet121 models`, 20, 30);
  ctx.font = '13px system-ui';
  [['cin', 'Model input (aligned, CLAHE)'], ['cov', `${state.method === 'gcpp' ? 'Grad-CAM++' : 'Grad-CAM'}: ${C[cls]}`], ['chm', 'Heatmap only']].forEach(([id, t], i) => { ctx.drawImage($(id), 20 + i * 250, 60, 230, 230); ctx.fillText(t, 20 + i * 250, 310); });
  const order = C.map((_, i) => i).sort((a, b) => f.probs[b] - f.probs[a]);
  order.forEach((k, j) => { const y = 66 + j * 28; ctx.fillStyle = '#333'; ctx.fillText(C[k], 790, y + 14); ctx.fillStyle = COLORS[C[k]]; ctx.fillRect(880, y, 260 * f.probs[k], 18); ctx.fillStyle = '#333'; ctx.fillText(pct(f.probs[k]), 885 + 260 * f.probs[k], y + 14); });
  const w = warnings(f); ctx.fillStyle = '#555'; ctx.font = '12px system-ui';
  ctx.fillText(w.length ? `Notes: ${w.join(' ')}`.slice(0, 190) : 'Notes: none.', 20, 350);
  ctx.fillText('Research demo trained on posed expressions of boys aged 8-12 (Lakshmipur, Bangladesh). Not a diagnostic tool.', 20, 380);
  const a = document.createElement('a'); a.download = `fer_report_${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.png`; a.href = c.toDataURL('image/png'); a.click();
}

// ------------------------------------------------------------------ about + wiring
function fillAbout() {
  const rows = META.test_results.map((r) => `<tr><td>${r.seed}</td><td>${r.accuracy.toFixed(3)}</td><td>${r.macro_f1.toFixed(3)}</td></tr>`).join('');
  const m = META.test_results.reduce((s, r) => s + r.macro_f1, 0) / META.test_results.length;
  $('abouttable').innerHTML = `<table><thead><tr><th>Seed</th><th>Test accuracy</th><th>Test macro-F1</th></tr></thead><tbody>${rows}</tbody></table><p>Mean test macro-F1: <b>${m.toFixed(3)}</b>.</p>`;
}
function setStatus(t, busy = false) { $('status').textContent = t; $('status').classList.toggle('busy', busy); }
function wire() {
  const handle = (file) => { if (file && file.type.startsWith('image/')) analyse(file).catch((e) => { setStatus(`Error: ${e.message}`); console.error(e); }); };
  $('file').addEventListener('change', (e) => handle(e.target.files[0]));
  const drop = $('drop');
  ['dragover', 'dragenter'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('hover'); }));
  ['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove('hover')));
  drop.addEventListener('drop', (e) => { e.preventDefault(); handle(e.dataTransfer.files[0]); });
  window.addEventListener('paste', (e) => { const it = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith('image/')); if (it) handle(it.getAsFile()); });
  const sel = $('explaincls'); sel.innerHTML = '<option value="pred">Predicted expression</option>' + META.classes.map((c, i) => `<option value="${i}">${c}</option>`).join('');
  sel.onchange = () => { state.cls = sel.value === 'pred' ? null : +sel.value; renderXAI(); };
  $('method').onchange = (e) => { state.method = e.target.value; renderXAI(); };
  $('alpha').oninput = (e) => { state.alpha = +e.target.value; renderXAI(); };
  document.querySelectorAll('.tabs button').forEach((b) => b.onclick = () => {
    document.querySelectorAll('.tabs button').forEach((x) => x.classList.toggle('on', x === b));
    document.querySelectorAll('.tab').forEach((t) => { t.hidden = t.id !== b.dataset.tab; });
  });
  $('faithbtn').onclick = () => runFaith().catch((e) => { $('faithout').textContent = `Error: ${e.message}`; $('faithbtn').disabled = false; });
  $('reportbtn').onclick = makeReport;
}
init().then(() => { if (META) wire(); });
