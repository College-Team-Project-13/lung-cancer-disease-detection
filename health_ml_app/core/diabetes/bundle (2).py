"""Save / load the exported diabetes models and run predictions.

Bundle layout (written by scripts/export_diabetes_models.py):
    models/diabetes/
        config.json            settings, thresholds, dropped features, CV results, library versions
        preprocessor.joblib    fitted ColumnTransformer (imputers, scaler, one-hot)
        custom_nn.pt           TabularResMLP state_dict                       (model 1)
        random_forest.joblib   RandomForestClassifier                         (model 2, current version)
          - or -
        tabpfn_context.npz     TabPFN context rows                            (model 2, original notebook version)
        grad_boosting.joblib   HistGradientBoostingClassifier (hybrid component)
        meta_learner.joblib    LogisticRegression stacking NN + model 2 + boosting   (model 3 = hybrid)

config["second_model"] says which model 2 the bundle holds ("random_forest" or "tabpfn"; older bundles
without the key are TabPFN). Both kinds load, so an older TabPFN export keeps working.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np

from . import pipeline as PL
from .features import build_features

COMMON_FILES = ["config.json", "preprocessor.joblib", "custom_nn.pt", "grad_boosting.joblib", "meta_learner.joblib"]
SECOND_MODEL = {
    "random_forest": dict(file="random_forest.joblib", name="Random Forest", short="Random Forest"),
    "tabpfn": dict(file="tabpfn_context.npz", name="TabPFN (pre-trained)", short="TabPFN"),
}
HYBRID = "Hybrid (stack)"
NN = "Custom NN"


class BundleError(RuntimeError):
    pass


def _second_kind(bundle_dir) -> str:
    try:
        return json.loads((Path(bundle_dir) / "config.json").read_text()).get("second_model", "tabpfn")
    except Exception:
        return "random_forest"


def missing_files(bundle_dir) -> list[str]:
    files = COMMON_FILES + [SECOND_MODEL[_second_kind(bundle_dir)]["file"]]
    return [f for f in files if not (Path(bundle_dir) / f).exists()]


def model_names(kind: str) -> list[str]:
    return [NN, SECOND_MODEL[kind]["name"], HYBRID]


def save_bundle(out_dir, *, config, preprocessor, nn_model, second_model, hgb, meta):
    """Save a Random Forest bundle (the current export)."""
    import torch
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for old in ["tabpfn_context.npz"]:                   # don't leave files from an older export behind
        if (out / old).exists():
            (out / old).unlink()
    joblib.dump(preprocessor, out / "preprocessor.joblib")
    torch.save({k: v.cpu() for k, v in nn_model.state_dict().items()}, out / "custom_nn.pt")
    joblib.dump(second_model, out / "random_forest.joblib", compress=3)
    joblib.dump(hgb, out / "grad_boosting.joblib")
    joblib.dump(meta, out / "meta_learner.joblib")
    with open(out / "config.json", "w") as f:
        json.dump(config, f, indent=2)


def library_versions():
    import sklearn, torch
    return {"scikit-learn": sklearn.__version__, "torch": torch.__version__, "numpy": np.__version__}


class DiabetesPredictor:
    """Loads the bundle once; `predict(raw_df)` returns the three models' probabilities and verdicts."""

    def __init__(self, bundle_dir, device=None, log=print):
        import torch
        self.dir = Path(bundle_dir)
        miss = missing_files(self.dir)
        if miss:
            raise BundleError("The diabetes models have not been exported yet (missing: " + ", ".join(miss) +
                              "). Run `python scripts/export_diabetes_models.py --data path/to/LLCP2025.csv` first.")
        self.config = json.loads((self.dir / "config.json").read_text())
        self.kind = self.config.get("second_model", "tabpfn")
        self.names = model_names(self.kind)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        now = library_versions()
        was = self.config.get("versions", {}).get("scikit-learn")
        self.version_warnings = ([f"scikit-learn {was} was used to export the models but {now['scikit-learn']} is "
                                  "installed; results may differ slightly."] if was and was != now["scikit-learn"] else [])
        try:
            self.pre = joblib.load(self.dir / "preprocessor.joblib")
            self.hgb = joblib.load(self.dir / "grad_boosting.joblib")
            self.meta = joblib.load(self.dir / "meta_learner.joblib")
            self.nn = PL.make_mlp(self.config["n_inputs"], self.config["nn_params"])
            self.nn.load_state_dict(torch.load(self.dir / "custom_nn.pt", map_location="cpu", weights_only=True))
            self.nn.to(self.device).eval()
            if self.kind == "random_forest":     # small and fast, always loaded
                self.second = joblib.load(self.dir / "random_forest.joblib")
                self.second.set_params(n_jobs=1)          # one row at a time: no need for parallel workers
        except Exception as e:
            raise BundleError(f"The exported diabetes model files could not be loaded ({type(e).__name__}: {e}). "
                              "Re-run the export script with the library versions listed in requirements.txt.")
        # Which models to run (setting DIABETES_MODELS, e.g. "nn", "hybrid", "nn,pretrained,hybrid"; default all).
        # Model 2 (and the hybrid, which uses it) are only loaded when needed, so "nn" skips TabPFN entirely.
        keys = {"nn": 0, "custom": 0, "pretrained": 1, "second": 1, "tabpfn": 1, "random_forest": 1, "rf": 1,
                "hybrid": 2, "stack": 2}
        wanted = [k.strip().lower() for k in os.environ.get("DIABETES_MODELS", "").split(",") if k.strip()]
        self.active = sorted({keys[k] for k in wanted if k in keys}) or [0, 1, 2]
        self.active_names = [self.names[i] for i in self.active]
        self.needs_second = any(i in (1, 2) for i in self.active)
        if self.needs_second and self.kind == "tabpfn":
            self._load_tabpfn(log)
        self.thresholds = self.config["thresholds"]

    # ---- original notebook version (TabPFN); kept so older exports still load ----
    def _load_tabpfn(self, log):
        z = np.load(self.dir / "tabpfn_context.npz")
        Xf, yf, cid = z["Xf"], z["yf"], z["chunk_id"]
        chunks = [np.where(cid == c)[0] for c in np.unique(cid)]
        total = len(chunks)

        def _env_int(name):
            try:
                return max(0, int(os.environ.get(name, "0")))
            except ValueError:
                return 0
        n_use, max_rows, n_est = _env_int("TABPFN_CHUNKS"), _env_int("TABPFN_MAX_ROWS"), _env_int("TABPFN_ESTIMATORS")
        if 0 < n_use < total:
            chunks = chunks[:n_use]
        rng = np.random.RandomState(PL.SEED)
        if max_rows:
            chunks = [np.sort(rng.choice(c, max_rows, replace=False)) if len(c) > max_rows else c for c in chunks]
        params = dict(self.config["tabpfn_params"])
        if 0 < n_est < params["n_estimators"]:
            params["n_estimators"] = n_est
        try:
            self.second = PL.fit_tabpfn_ensemble(Xf, yf, chunks, params, self.device,
                                                 os.environ.get("TABPFN_FIT_MODE") or None, log)
        except Exception as e:
            raise BundleError(f"TabPFN could not be prepared ({type(e).__name__}: {e}). On first use TabPFN downloads "
                              "its pre-trained weights from Hugging Face, so internet access is needed once.")
        if len(chunks) < total or max_rows or params["n_estimators"] != self.config["tabpfn_params"]["n_estimators"]:
            self.version_warnings.append(
                f"Quick mode: TabPFN uses {len(chunks)} of {total} training-data chunks, up to "
                f"{max(len(c) for c in chunks):,} rows each, and {params['n_estimators']} ensemble passes, so its "
                "estimates (and the hybrid's) can differ from the full models.")

    @property
    def hidden_raw_columns(self) -> set:
        return set(self.config.get("dropped_raw_columns", []))

    def transform(self, raw_df):
        X = build_features(raw_df)
        return self.pre.transform(X).to_numpy(np.float32)

    def _predict_second(self, Xp):
        if self.kind == "random_forest":
            return self.second.predict_proba(Xp)[:, 1]
        return PL.predict_tabpfn_ensemble(self.second, Xp)

    def predict(self, raw_df) -> list[dict]:
        """Results for the active models only (all three by default), in the order NN, model 2, hybrid."""
        Xp = self.transform(raw_df)
        p_nn = PL.predict_nn(self.nn, Xp, self.device)
        probs = {0: p_nn}
        if self.needs_second:
            p_2 = self._predict_second(Xp)
            probs[1] = p_2
            if 2 in self.active:
                p_hgb = self.hgb.predict_proba(Xp)[:, 1]
                probs[2] = self.meta.predict_proba(
                    np.column_stack([PL.logit(p_nn), PL.logit(p_2), PL.logit(p_hgb)]))[:, 1]
        out = []
        for i in self.active:
            name = self.names[i]; thr = float(self.thresholds[name]); p = float(probs[i][0])
            r = dict(name=name, p=p, threshold=thr, positive=p >= thr,
                     cv=self.config.get("cv_results", {}).get(name, {}))
            if i == 2:
                r["components"] = dict(zip([NN, SECOND_MODEL[self.kind]["short"], "Gradient boosting"],
                                           [float(p_nn[0]), float(probs[1][0]), float(p_hgb[0])]))
            out.append(r)
        return out


def combine(results: list[dict]) -> dict:
    votes = sum(r["positive"] for r in results)
    n = len(results)
    return dict(n_models=n, votes_positive=int(votes), positive=votes * 2 > n, unanimous=votes in (0, n))
