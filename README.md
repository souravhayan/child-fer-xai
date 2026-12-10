# Facial Expression Recognition for Bangladeshi Children

A website that predicts the facial expression in a photo and shows which parts of the face the model used to decide. It accompanies the final year design project *Hybrid Deep Learning and Explainable AI for Facial Expression Recognition in Bangladeshi Children: A Comparative Study on the BDChildFER Benchmark*, Department of Computer Science and Engineering, Daffodil International University (December 2026).

**Live site:** https://child-fer-xai.vercel.app

Everything runs in the visitor's browser. Photos are never uploaded to a server, and no training photos are stored in this repository.

## What the website does

1. Finds every face in the photo (up to six) and marks five landmarks: the two eye centres, the nose tip and the two mouth corners.
2. Turns each face upright, crops it, and evens out the contrast.
3. Predicts one of eight expressions: anger, contempt, disgust, fear, happiness, neutral, sadness and surprise. The prediction is the average of three models.
4. Shows a Grad-CAM++ heatmap for any of the eight expressions, the share of the heatmap on each face area, and the heatmap placed back on the original photo.
5. Offers a check of the heatmap: the face is covered step by step, starting with the most highlighted areas, and compared with a random order (deletion and insertion curves).
6. Gives warnings when a result is uncertain: low confidence, two expressions close together, a small face, a turned face or a tilted head.
7. Saves the result as an image, created on the visitor's device.

## Data and models

| | |
|---|---|
| Training data | 1,543 photos of 187 boys aged 8 to 12 from schools and madrasas in Lakshmipur, Bangladesh; eight posed expressions; labels checked by two faculty members |
| Model | DenseNet121 pretrained on ImageNet, fine-tuned on aligned face crops (224 x 224, CLAHE), trained with three random seeds |
| Split | 150 children for development (128 for training, 22 for early stopping); 37 children held out for testing |
| Explanation | Grad-CAM++ on the last DenseNet layer (`features.norm5`); plain Grad-CAM was used as a baseline in the thesis |

Results on the held-out test set (37 children, 304 photos, used once):

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Seed 0 | 78.9% | 0.790 |
| Seed 1 | 80.6% | 0.807 |
| Seed 2 | 81.3% | 0.813 |
| Mean ± SD | 80.3% | 0.803 ± 0.012 |

The full comparison with the whole-photo model, the hybrid deep and handcrafted models and the statistical tests is in the thesis.

## Limits and intended use

- All participants were boys from one district, and the expressions were posed. Accuracy may be lower for girls, other age groups, other regions, natural expressions, side views or poor lighting.
- A heatmap shows where a model looked, not why it decided. The check on the website tests whether the highlighted areas matter for a given face; it does not prove the explanation is correct.
- This website is for research and teaching. It must not be used to judge a child's feelings or to support any medical, psychological, educational or legal decision.

## How the browser version works

The website repeats the research pipeline step by step with browser libraries:

| Step | Research code (Python) | Website (JavaScript) |
|---|---|---|
| Face landmarks | MediaPipe Face Landmarker 1.2.3 | MediaPipe tasks-vision 1.2.3, same model file |
| Alignment, resizing, CLAHE | OpenCV 4.11 | OpenCV.js 4.11 |
| Models | PyTorch, timm | ONNX Runtime Web (weights stored in 16-bit, computed in 32-bit) |
| Heatmaps | pytorch-grad-cam | Computed directly from the last-layer activations and the classifier weights |

Checks made before release: ONNX and PyTorch probabilities differ by at most 0.0011, and the browser heatmaps match pytorch-grad-cam within 0.003 on the same input. On three test photos the full browser pipeline gave the same predicted expression as the Python pipeline, with probabilities within 0.008. The research code finds faces with RetinaFace before alignment; the website uses MediaPipe alone, so small differences in the crop are possible.

## Run it on your own computer

The site needs a local web server; opening `index.html` directly will not work.

```
python serve_local.py . 8000
```

Then open http://127.0.0.1:8000 in Chrome, Edge, Firefox or Safari.

## Repository contents

```
index.html, style.css, app.js   the website
models/                         three ONNX models, classifier weights, MediaPipe model, meta.json
lib/                            OpenCV.js, MediaPipe tasks-vision, ONNX Runtime Web
fonts/                          IBM Plex Sans and IBM Plex Serif
favicon.svg                     site icon
vercel.json                     headers for multi-threading and caching on Vercel
serve_local.py                  local test server
THIRD_PARTY.md                  licences of the bundled software and fonts
```

## People

**Researchers:** Sourav Halder ([email](mailto:souravhalder.ac@gmail.com), [LinkedIn](https://www.linkedin.com/in/its-sourav/), [Google Scholar](https://scholar.google.com/citations?user=0zWgpkUAAAAJ&hl=en)) and Md. Imtiaz Hossen ([email](mailto:imtiazhossen2237@gmail.com)), Department of Computer Science and Engineering, Daffodil International University.

**Supervisor:** Md. Jakaria Zobair, Lecturer (Senior Scale), Department of CSE, Daffodil International University ([faculty profile](https://faculty.daffodilvarsity.edu.bd/profile/cse/jakaria.html)).

**Co-supervisor:** Mr. Tanvirul Islam, Lecturer (Senior Scale), Department of CSE, Daffodil International University ([faculty profile](https://faculty.daffodilvarsity.edu.bd/profile/cse/tanvirulcse.html)).

## Acknowledgements

We thank the children who took part, their parents and guardians for their consent, the heads and teachers of the participating schools and madrasas in Lakshmipur, and the two faculty members who checked the expression labels.

## Citation

```
@misc{halder2026childfer,
  author = {Halder, Sourav and Hossen, Md. Imtiaz},
  title  = {Hybrid Deep Learning and Explainable AI for Facial Expression Recognition
            in Bangladeshi Children: A Comparative Study on the BDChildFER Benchmark},
  note   = {B.Sc. final year design project, Department of Computer Science and Engineering,
            Daffodil International University. Supervised by Md. Jakaria Zobair;
            co-supervised by Tanvirul Islam},
  year   = {2026}
}
```

## Reuse

No open licence has been chosen for the code or the models yet. The models were trained on photos of children, so please contact the authors before reusing them. Bundled third-party software keeps its own licence (see `THIRD_PARTY.md`). The training photos are not shared, to protect the participants.
