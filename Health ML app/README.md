# Health ML Estimator

One Streamlit app that brings together the team's two machine-learning features:

| Feature | Input | Models (3 each, all from the team notebooks) |
|---|---|---|
| 🫁 Lung cancer image classifier | One lung CT image slice | Custom CNN · Pre-trained ResNet-50 · Hybrid (EfficientNet-B0 + custom CNN + attention) |
| 🩸 Diabetes risk predictor | Health questionnaire (CDC BRFSS 2025 questions) | Residual MLP · TabPFN v2 · Hybrid stack (MLP + TabPFN + gradient boosting → logistic regression) |

> **Educational use only.** Every result is labelled as a machine-learning estimate, not a medical diagnosis,
> and users are told to consult a qualified healthcare professional for any medical decision.

---

## Project layout

```
health_ml_app/
├── Home.py                          # start page (streamlit run Home.py)
├── pages/
│   ├── 1_Lung_Cancer_Classifier.py  # upload → validate → 3 predictions → majority vote
│   └── 2_Diabetes_Predictor.py      # questionnaire → validate → 3 predictions → majority vote
├── core/
│   ├── disclaimer.py                # the one place the "not a diagnosis" wording lives
│   ├── ui.py                        # shared page setup, verdict box, paths (MODELS_DIR)
│   ├── lung/
│   │   ├── models.py                # architectures copied from the lung notebook
│   │   ├── config.py                # which .pth files, their hyper-parameters, test metrics
│   │   └── predict.py               # image validation, preprocessing, loading, voting
│   └── diabetes/
│       ├── features.py              # notebook's build_features() + the questionnaire + validation
│       ├── pipeline.py              # notebook's preprocessing, MLP, TabPFN helpers, tuned settings
│       └── bundle.py                # save/load exported models, predict, voting
├── scripts/
│   ├── export_diabetes_models.py    # one-time: produce deployable diabetes models
│   └── check_lung_models.py         # verify the lung .pth files load
├── models/
│   ├── lung/                        # put the notebook's .pth files here
│   └── diabetes/                    # written by the export script
├── tests/                           # pytest suite (fake data, random weights, offline)
├── .streamlit/config.toml
└── requirements.txt
```

---

## Setup

### 1. Create an environment (Python 3.10 – 3.13)

```bash
cd health_ml_app
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
```
(Conda works too, e.g. the `lungcancer` env the lung notebook used.)

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the lung models (already trained — no retraining)

The lung notebook saved its weights to `outputs/`. Copy them into `models/lung/`:

| File (from `outputs/`) | Used for |
|---|---|
| `custom_cnn_tuned.pth`, `pretrained_tuned.pth`, `hybrid_tuned.pth` | **Required** — the app's default "Tuned" models |
| `custom_cnn_baseline.pth`, `pretrained_baseline.pth`, `hybrid_baseline.pth` | Optional — "Baseline" choice in the sidebar |

Check they load:
```bash
python scripts/check_lung_models.py
```

### 4. Export the diabetes models (one-time)

The diabetes notebook evaluates its models with 5-fold cross-validation and, as its own conclusion states,
**does not save a deployable model**. The export script performs the "final refit" step the notebook describes,
using the notebook's exact preprocessing, weak-feature filter, SMOTENC balancing, architectures, **tuned
hyper-parameters** and threshold rule. Nothing is re-tuned.

```bash
python scripts/export_diabetes_models.py --data /path/to/LLCP2025.csv
```

* Needs the same `LLCP2025.csv` the notebook used (47,602 rows).
* **Use a GPU if you can** (e.g. run it in Colab and download `models/diabetes/`). The TabPFN step is slow on CPU.
* TabPFN downloads its pre-trained v2 weights from Hugging Face the first time, so internet access is needed once.
* It prints the inner-validation AUC and screening thresholds next to the notebook's values as a sanity check.

### 5. Run the app

```bash
streamlit run Home.py
```
Open the URL it prints (usually http://localhost:8501).

Optional environment variables: `MODELS_DIR` (another models folder), `APP_DEVICE=cuda|mps` (lung models on GPU;
default CPU), `TABPFN_FIT_MODE=fit_with_cache` (faster TabPFN predictions at the cost of memory).

---

## How the three models' results are combined and shown

Both pages use the same rule, and both always show every model's individual result.

1. **Each model gives a probability** and makes its own yes/no call at its own threshold:
   * **Lung:** probability that the image is in the *cancerous* class (softmax output). Cut-off **0.5** — the
     threshold the notebook used to report test results.
   * **Diabetes:** risk score (probability of a reported diabetes diagnosis). Cut-off = each model's **screening
     threshold**, chosen to maximise F2 on held-out rows (the notebook's rule). These are well below 0.5, so the
     models catch most cases but raise many false alarms (in cross-validation about 84–86 % of people with diabetes
     were caught, but only ~27–28 % of flagged people had diabetes). The page states this in plain words.
2. **Combined estimate = majority vote**: positive when **at least 2 of the 3** models make a positive call.
3. **Agreement is shown**: "all models agree" (3/3) versus "the models disagree" (2/1). Disagreement is shown in
   amber to signal a borderline case.
4. **Context next to each model**: its test-set metrics from the notebook (lung) or its cross-validated metrics
   (diabetes), so users can see each model's strengths — e.g. the lung hybrid catches every cancerous test image
   but wrongly flags about 22 % of non-cancerous ones.

Why voting rather than averaging probabilities: the three models' probabilities are not calibrated against each
other (and the diabetes models use different thresholds), so averaging would mix incomparable numbers. Voting
respects each model's own operating point and is easy to explain. The lung page still shows the average
probability for context. (The diabetes **Hybrid** is itself a learned combination of the MLP, TabPFN and gradient
boosting; its component scores are shown under it.)

---

## Input validation

**Lung image upload**
* Allowed types: PNG, JPG/JPEG, BMP, TIF/TIFF, GIF, WEBP (the notebook's list); max 10 MB; min 64 px per side;
  max 8000 px per side (blocks "decompression bomb" files).
* Empty, corrupted or non-image files are rejected with a specific message.
* **Warnings** (prediction still shown) when the image is unlike the training data: colour images (all training
  images were grayscale CT slices), non-square images (would be stretched), animated images (first frame used).

**Diabetes questionnaire**
* Every question must be answered; each has a "Don't know / prefer not to say" option that maps to the survey's own
  "don't know / refused" code, so the trained imputers handle it exactly as in training.
* Numeric ranges: age 18–120 (ages > 80 recorded as 80, as in the survey), unhealthy days 0–30, sleep 1–24 h,
  whole numbers only. Height/weight ranges are checked and the BMI must fall in the 12–70 range the models saw.
* If more than half the answers are "don't know", the app refuses to estimate and explains why.
* All problems are listed together, each naming the question to fix.
* Questions whose features were dropped by the notebook's weak-feature filter are not asked (listed in an expander).

---

## Changes made relative to the notebooks (and why)

| Change | Why |
|---|---|
| `build_backbone(..., pretrained=False)` builds ResNet/EfficientNet without downloading ImageNet weights | Every weight is overwritten by the saved `.pth`; skipping the download avoids needless internet access at start-up. Layer names are unchanged, so the files load with `strict=True`. |
| Lung preprocessing reproduced as a single-image function | Identical steps to `LungDataset` + `eval_tf`: RGB → bilinear resize 224 → ToTensor → ImageNet normalise. |
| Diabetes `train_nn`, TabPFN helpers take `device`/context as arguments | Code ran inside notebook globals; logic unchanged. Optuna pruning hooks were removed (no tuning happens). |
| New `scripts/export_diabetes_models.py` | The notebook saved no deployable diabetes model. The script refits the **tuned** configurations once on all eligible rows (85 % fit / 15 % inner-validation, exactly like one notebook fold) and saves them. |
| Questionnaire encodes answers as raw BRFSS codes, then calls the notebook's `build_features()` unchanged | Guarantees app inputs go through the same feature engineering as training. |
| Diabetes cross-validated metrics shown in the app are the notebook's | They are the honest out-of-fold estimates. The exported models' thresholds are recomputed by the same rule on the export's inner-validation rows, so they will be close to, but not identical to, the notebook's. |

---

## Testing

```bash
pytest -q tests
```
The tests build random-weight lung models and export diabetes models from a **fake** BRFSS-shaped dataset
(`tests/make_synthetic_brfss.py`), using an offline TabPFN stand-in (`tests/stubs/`). They check validation
messages, model loading, predictions, the voting rule, and drive the Streamlit pages headlessly
(empty form → errors; example answers → results with the disclaimer). Never use the stub or fake data for real results.

---

## Troubleshooting

| Message | Fix |
|---|---|
| *Model file not found* (lung) | Copy the `.pth` files from the notebook's `outputs/` folder into `models/lung/`. |
| *… does not match the … architecture* | The file came from a model with different hyper-parameters. Check `core/lung/config.py` matches what the notebook printed as "BEST hyper-parameters". |
| *The diabetes models have not been exported yet* | Run setup step 4. |
| *TabPFN could not be prepared* | First run needs internet to download TabPFN v2 weights; check `pip show tabpfn`. |
| Version warning on the diabetes page | Export and run with the same scikit-learn / TabPFN versions. |
| Diabetes page is slow | TabPFN is heavy on CPU. Use a GPU, or `TABPFN_FIT_MODE=fit_with_cache`. |

## Limitations to state when presenting

* Lung models were trained on 1,930 images from one source and tested on 290 (only 46 non-cancerous), so their
  specificity figures are uncertain, and they have never seen images from other scanners or modalities.
* Diabetes models learn associations in self-reported survey answers; pre-diabetes was treated as "no diabetes".
* Neither feature is clinically validated. Both are for learning and demonstration only.
