# Ayn — Fashion-MNIST Clothing Classifier

أهلاً، أنا محمد علي. مشروع «عين» هو مصنّف صور ملابس مدرّب على مجموعة
Fashion-MNIST (٧٠ ألف صورة رمادية 28×28 لعشر فئات من الملابس والأحذية).
استخدمت شبكة عصبية بسيطة (MLP) من مكتبة scikit-learn، وجرّبت زيادة البيانات
(Data Augmentation) بإزاحات صغيرة للصورة وإضافة ضوضاء، وقارنت النتيجة
بنسخة بدون زيادة على مجموعة تحقق منفصلة قبل التقييم النهائي على مجموعة
الاختبار الكاملة. المشروع يشمل أيضاً واجهة برمجية صغيرة (HTTP API) وأداة
سطر أوامر للتصنيف من صورة أو من متجه بكسلات.

## Dataset

- **Source:** Fashion-MNIST (Xiao, Rasul & Vollgraf, 2017), fetched at
  runtime via scikit-learn's `fetch_openml("Fashion-MNIST", version=1)`
  (OpenML id 40996) and cached in the gitignored `data/` directory.
- **License:** MIT (Fashion-MNIST is released under the MIT license).
- **Size:** 70,000 grayscale 28×28 images, 10 classes (T-shirt/top,
  Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle
  boot). OpenML preserves the original ordering: first 60,000 = training
  pool, last 10,000 = test set.
- **Subsets used (exact sizes):** a class-balanced **25,000**-image
  training subset and a disjoint **5,000**-image validation slice, both
  drawn from the 60k pool; final evaluation on the **full 10,000**-image
  test set. I used a subset to keep CPU training time reasonable; the
  trade-off is a few points of accuracy versus training on all 60k.

## Preprocessing and augmentation

- Pixels scaled from 0–255 to [0, 1] and flattened to 784-vectors.
- Augmentation (implemented with numpy in `ayn/augment.py`): each training
  image gets one extra copy shifted by a random offset in ±2 px on both
  axes (zero-filled edges, no wrap-around) plus Gaussian noise
  (σ = 0.05), clipped back to [0, 1]. The augmented training set is
  therefore 50,000 images (25,000 originals + 25,000 augmented copies).

## Model

`MLPClassifier` with one hidden layer of 256 ReLU units, Adam optimiser,
batch size 256, `alpha=0.0001`, `max_iter=30` epochs. A plain MLP has no
notion of spatial locality, so this is deliberately a baseline-style model:
a small CNN would score higher, at the cost of a heavier framework
dependency.

## Results

Validation accuracy (5,000 images) with vs. without augmentation:

| Training data | Validation accuracy |
|---|---|
| 25,000 originals only | 0.888 |
| 25,000 originals + 25,000 augmented | 0.885 |

Honest result: augmentation did **not** help here — validation accuracy
dropped slightly (0.888 → 0.885, within noise for 5k images). Fashion-MNIST
items are already centred and size-normalised, so ±2 px shifts mostly add
label-preserving but uninformative variation for an MLP. The augmented
model is still the one evaluated and shipped below, since the comparison
was the point of the experiment; a future iteration could drop the noise or
train longer.

**Test accuracy (full 10,000 images): 0.8789**

Per-class results on the test set (support = 1,000 per class):

| Class | Precision | Recall | F1 |
|---|---|---|---|
| T-shirt/top | 0.7454 | 0.899 | 0.8150 |
| Trouser | 0.9888 | 0.968 | 0.9783 |
| Pullover | 0.7891 | 0.808 | 0.7984 |
| Dress | 0.8863 | 0.896 | 0.8911 |
| Coat | 0.8012 | 0.822 | 0.8115 |
| Sandal | 0.9650 | 0.965 | 0.9650 |
| Shirt | 0.7533 | 0.571 | 0.6496 |
| Sneaker | 0.9385 | 0.946 | 0.9422 |
| Bag | 0.9766 | 0.962 | 0.9693 |
| Ankle boot | 0.9492 | 0.952 | 0.9506 |

Confusion matrix (rows = actual, columns = predicted; also in
`confusion_matrix.csv`):

| Actual \ Pred | T-shirt | Trouser | Pullover | Dress | Coat | Sandal | Shirt | Sneaker | Bag | Boot |
|---|---|---|---|---|---|---|---|---|---|---|
| T-shirt/top | 899 | 3 | 20 | 16 | 7 | 5 | 44 | 0 | 6 | 0 |
| Trouser | 8 | 968 | 2 | 15 | 4 | 0 | 3 | 0 | 0 | 0 |
| Pullover | 22 | 0 | 808 | 15 | 93 | 0 | 62 | 0 | 0 | 0 |
| Dress | 39 | 4 | 16 | 896 | 29 | 0 | 12 | 0 | 4 | 0 |
| Coat | 2 | 1 | 74 | 36 | 822 | 0 | 61 | 0 | 4 | 0 |
| Sandal | 0 | 0 | 1 | 0 | 0 | 965 | 0 | 18 | 1 | 15 |
| Shirt | 228 | 2 | 95 | 30 | 65 | 0 | 571 | 0 | 8 | 1 |
| Sneaker | 0 | 0 | 0 | 0 | 0 | 19 | 0 | 946 | 0 | 35 |
| Bag | 8 | 1 | 8 | 3 | 6 | 4 | 4 | 4 | 962 | 0 |
| Ankle boot | 0 | 0 | 0 | 0 | 0 | 7 | 1 | 40 | 0 | 952 |

Most-confused pairs, straight from the matrix: **Shirt → T-shirt/top (228)**
dominates, followed by Shirt → Pullover (95), Pullover → Coat (93),
Coat → Pullover (74), and Shirt → Coat (65). Shirt recall is only 0.571 —
the classic Fashion-MNIST failure mode, since shirts, T-shirts, pullovers
and coats share silhouettes at 28×28. Footwear and bags are nearly solved
(F1 ≥ 0.94).

Training time on a modest CPU: baseline ≈ 94 s, augmented model ≈ 149 s
(30 epochs; scikit-learn reports the optimiser had not fully converged at
the epoch cap). First run also downloads the dataset (~17 MB from OpenML).
Machine-readable results: `metrics.json`.

## Setup and usage

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download data, run the augmentation comparison, train, write reports.
# The trained model is saved to artifacts/model.pkl (gitignored).
python -m ayn train

# Export one real test sample as JSON, then classify it
python scripts/make_sample.py 0
python -m ayn predict sample_input.json

# Classify an image file (grayscale-converted, resized to 28x28;
# dark-on-light images are auto-inverted to match Fashion-MNIST)
python -m ayn predict my_shoe.png

# Or start the HTTP API
python -m ayn serve --port 8000
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d @sample_input.json
```

`sample_input.json` (one test image, true label *Ankle boot*) produces:

```json
{
  "label": "Ankle boot",
  "class_index": 9,
  "top_3": [
    {"label": "Ankle boot", "class_index": 9, "probability": 0.9952},
    {"label": "Sneaker", "class_index": 7, "probability": 0.0038},
    {"label": "Sandal", "class_index": 5, "probability": 0.0011}
  ]
}
```

The API accepts `POST /predict` with `{"pixels": [784 numbers]}` (either
0–255 or 0–1 scale) and returns the label plus top-3 probabilities;
`GET /health` returns `{"status": "ok"}`. The CLI also accepts `.npy`,
`.csv`, and `.json` pixel vectors.

## Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover shift/augmentation shape and range preservation, label mapping,
top-3 formatting, prediction on a synthetic 784-vector, pixel scaling, and
input-length validation.

## Limitations

- MLP on flattened pixels ignores spatial structure; expect ~88% here
  versus ~93%+ for a small CNN.
- Trained on a 25k subset (50k with augmentation), not the full 60k pool,
  and capped at 30 epochs before full convergence.
- Augmentation as configured did not improve validation accuracy.
- Real-world photos (colour, backgrounds, poses) are far outside the
  Fashion-MNIST distribution; the image CLI is a demo, not a product
  classifier.

## Project layout

```
ayn/             data loading, augmentation, training, prediction, API, CLI
scripts/         make_sample.py demo-input generator
tests/           unit tests
metrics.json     machine-readable results from the last training run
confusion_matrix.csv
sample_input.json  one exported test sample for the demo above
```

— Muhammad Ali
