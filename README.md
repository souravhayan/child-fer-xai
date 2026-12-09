# Facial expression recognition + XAI: browser version (free static website)

Everything runs in the visitor's browser: face landmarks (MediaPipe), alignment and CLAHE (OpenCV.js),
three DenseNet121 models (ONNX Runtime Web), Grad-CAM++ / Grad-CAM, face-area shares, faithfulness
check, PNG report. No photo is uploaded anywhere. No dataset photos are in this folder.

Test on your Mac:  `python serve_local.py . 8000`  then open http://127.0.0.1:8000

## Put it online with Vercel (free)
1. github.com -> New repository (e.g. `child-fer-xai`), Public -> Create.
2. On the empty repo page: "uploading an existing file" -> drag ALL files and folders of this folder
   (index.html, app.js, style.css, vercel.json, .nojekyll, lib/, models/ ...) -> Commit changes.
   (Every file is under GitHub's 25 MB browser limit.)
3. vercel.com -> sign up with GitHub -> Add New -> Project -> Import the repo ->
   Framework Preset: Other, no build command -> Deploy. You get https://<name>.vercel.app
   vercel.json turns on multi-threading (faster) and caching.

## Or GitHub Pages (free, no Vercel)
Repo -> Settings -> Pages -> Source: Deploy from a branch -> main / (root) -> Save.
Works the same, but single-threaded (the faithfulness check is slower).

## Files
- `models/b_seed{0,1,2}.onnx`: final configuration-B DenseNet121 models (weights stored as fp16,
  computed in fp32); `b_seed*_classifier.f32`: classifier weights for Grad-CAM; `meta.json`: classes,
  normalisation, test results (from results_registry.csv); `face_landmarker.task`: MediaPipe model.
- `lib/`: OpenCV.js 4.11, MediaPipe tasks-vision 1.2.3, ONNX Runtime Web 1.31 (same OpenCV and
  MediaPipe versions as the training pipeline).
- Rebuild the models with `src/app/export_onnx_web.py` (needs `pip install onnx`).
