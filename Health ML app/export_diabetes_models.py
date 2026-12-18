"""Produce deployable diabetes models from the notebook's tuned settings.

WHY THIS SCRIPT EXISTS
    `diabetes_prediction_cv_three_models.ipynb` evaluates the models with 5-fold cross-validation and,
    as its conclusion says, "No deployable model file is produced". This script does the "final refit"
    step the notebook describes: it trains each of the three TUNED models once on all eligible records,
    using the notebook's exact preprocessing, weak-feature filter, SMOTENC balancing, architectures,
    tuned hyper-parameters and threshold rule, and saves them for the app.

PROTOCOL (same as one notebook fold, with every eligible row in the training part)
    all eligible rows -> 85 % fit / 15 % inner-validation (stratified, seed 42)
    fit rows:   weak-feature filter (|Spearman| < 0.05) -> fit imputers/scaler/one-hot -> SMOTENC 1:1
    models:     tuned residual MLP (early stopping on inner-val AUC), tuned TabPFN v2 (one model per
                <=10k-row chunk of the balanced fit rows), tuned gradient boosting
    hybrid:     logistic-regression meta-learner (C=0.1, class-balanced) on the inner-val log-odds
    thresholds: F2-optimal on the inner-val rows (the hybrid's via 5-fold cross_val_predict), as in the notebook

USAGE
    python scripts/export_diabetes_models.py --data /path/to/LLCP2025.csv
    (GPU strongly recommended for the TabPFN step; on CPU expect a long run.)
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.diabetes import pipeline as PL                       # noqa: E402
from core.diabetes.bundle import library_versions, save_bundle  # noqa: E402
from core.diabetes.features import (ALL_QUESTIONS, REQUIRED, binary_cols_of, build_features,  # noqa: E402
                                    nominal_cols, numeric_cols, ordinal_cols)

TARGET = "DIABETE4"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="path to LLCP2025.csv (the file the notebook used)")
    ap.add_argument("--out", default=str(ROOT / "models" / "diabetes"), help="output folder for the model bundle")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--max-epochs", type=int, default=PL.MAX_EPOCHS)
    args = ap.parse_args()

    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    t_start = time.time()
    print(f"Device: {device}")
    if device == "cpu":
        print("NOTE: no GPU - the TabPFN step can take a long time on CPU.")

    # ---- 1. load + target filter (notebook §1) ----
    raw = pd.read_csv(args.data, low_memory=False)
    print(f"Loaded {raw.shape} from {args.data}")
    missing = [c for c in REQUIRED + [TARGET] if c not in raw.columns]
    if missing:
        sys.exit("ERROR: the data file is missing columns: " + ", ".join(missing))
    if len(raw) < 40_000:
        print("WARNING: fewer than 40,000 rows - the notebook used 47,602. Is this the full LLCP2025.csv?")
    eligible = raw.loc[raw[TARGET].isin([1, 3, 4])].reset_index(drop=True)
    y = eligible[TARGET].eq(1).astype(int).to_numpy()
    print(f"Eligible rows: {len(eligible):,} | prevalence {y.mean():.2%}")

    # ---- 2. features (notebook §2.1) ----
    X = build_features(eligible)
    binary_cols = binary_cols_of(X)

    # ---- 3. fit / inner-validation split, weak-feature filter, preprocessing, SMOTENC (notebook §3) ----
    fit_i, in_i = train_test_split(np.arange(len(y)), test_size=PL.INNER_VAL, stratify=y, random_state=PL.SEED)
    Xa, ya = X.iloc[fit_i], y[fit_i]
    cols = numeric_cols + ordinal_cols + binary_cols
    r_ = Xa[cols].apply(lambda s: s.corr(pd.Series(ya, index=Xa.index), method="spearman")).abs().fillna(0)
    weak = r_[r_ < PL.MIN_ABS_CORR].index.tolist()
    print(f"Weak features dropped (|corr| < {PL.MIN_ABS_CORR}): {weak}")
    pre = PL.make_preprocessor([c for c in numeric_cols if c not in weak], [c for c in ordinal_cols if c not in weak],
                               [c for c in binary_cols if c not in weak], nominal_cols)
    Xf0 = pre.fit_transform(Xa)
    Xi = pre.transform(X.iloc[in_i]).to_numpy(np.float32); yi = y[in_i]
    Xf, yf, method = PL.oversample(Xf0, ya)
    Xf = Xf.to_numpy(np.float32); yf = yf.astype(np.float32)
    print(f"Fit rows {len(ya):,} -> balanced {len(yf):,} ({method}); inner-val rows {len(yi):,}; input columns {Xf.shape[1]}")

    # ---- 4a. Custom NN, tuned (notebook §4.1b) ----
    print("\nTraining the tuned custom NN ...")
    nn_model, nn_auc = PL.train_nn(Xf, yf, Xi, yi, PL.NN_TUNED, args.max_epochs, device=device)
    p_nn = PL.predict_nn(nn_model, Xi, device)

    # ---- 4b. TabPFN, tuned (notebook §4.2b) ----
    print("\nPreparing the tuned TabPFN ensemble ...")
    chunks = PL.tabpfn_chunks(yf)
    chunk_id = np.empty(len(yf), dtype=np.int16)
    for j, idx in enumerate(chunks):
        chunk_id[idx] = j
    tp_models = PL.fit_tabpfn_ensemble(Xf, yf, chunks, PL.TABPFN_TUNED, device)
    p_tp = PL.predict_tabpfn_ensemble(tp_models, Xi)

    # ---- 4c. Hybrid: tuned boosting + meta-learner (notebook §4.3b) ----
    print("\nTraining the hybrid's gradient-boosting component and meta-learner ...")
    hgb = HistGradientBoostingClassifier(random_state=PL.SEED, **PL.HGB_TUNED).fit(Xf, yf)
    p_hgb = hgb.predict_proba(Xi)[:, 1]
    Zi = np.column_stack([PL.logit(p_nn), PL.logit(p_tp), PL.logit(p_hgb)])
    meta = LogisticRegression(C=PL.META_C_TUNED, class_weight="balanced", max_iter=1000)
    p_hyb_cv = cross_val_predict(meta, Zi, yi, cv=StratifiedKFold(5, shuffle=True, random_state=PL.SEED),
                                 method="predict_proba")[:, 1]
    meta.fit(Zi, yi)

    # ---- 5. screening thresholds (F2-optimal on inner-validation rows) ----
    thresholds = {"Custom NN": PL.best_f2_threshold(yi, p_nn)[1],
                  "TabPFN (pre-trained)": PL.best_f2_threshold(yi, p_tp)[1],
                  "Hybrid (stack)": PL.best_f2_threshold(yi, p_hyb_cv)[1]}
    print("\nInner-validation AUC (optimistic: these rows also drove early stopping / the meta-learner):")
    for name, p in [("Custom NN", p_nn), ("TabPFN (pre-trained)", p_tp), ("Hybrid (stack)", p_hyb_cv)]:
        print(f"  {name:22s} AUC {roc_auc_score(yi, p):.4f}   screening threshold {thresholds[name]:.4f}  "
              f"(notebook CV threshold {PL.CV_RESULTS[name]['threshold']:.4f})")
    print(f"  meta-learner weights on [NN, TabPFN, boosting]: {meta.coef_.round(2).tolist()}")

    # ---- 6. save ----
    feat_to_raw = {q["feature"]: q["raw"] for q in ALL_QUESTIONS}
    feat_to_raw["BMI"] = "_BMI5"
    config = dict(
        created=dt.datetime.now().isoformat(timespec="seconds"), data_file=str(Path(args.data).name),
        n_eligible=int(len(y)), prevalence=float(y.mean()), n_fit=int(len(ya)), n_balanced=int(len(yf)),
        n_inner_val=int(len(yi)), oversampling=method, n_inputs=int(Xf.shape[1]), input_columns=list(Xf0.columns),
        dropped_features=weak, dropped_raw_columns=[feat_to_raw[f] for f in weak if f in feat_to_raw],
        nn_params=PL.NN_TUNED, tabpfn_params=PL.TABPFN_TUNED, hgb_params=PL.HGB_TUNED, meta_C=PL.META_C_TUNED,
        n_tabpfn_chunks=len(chunks), thresholds=thresholds, cv_results=PL.CV_RESULTS,
        inner_val_auc={"Custom NN": float(roc_auc_score(yi, p_nn)), "TabPFN (pre-trained)": float(roc_auc_score(yi, p_tp)),
                       "Hybrid (stack)": float(roc_auc_score(yi, p_hyb_cv))},
        versions=library_versions())
    save_bundle(args.out, config=config, preprocessor=pre, nn_model=nn_model, Xf=Xf, yf=yf, chunk_id=chunk_id,
                hgb=hgb, meta=meta)
    print(f"\nSaved model bundle to {args.out}  ({(time.time() - t_start) / 60:.1f} min)")


if __name__ == "__main__":
    main()
