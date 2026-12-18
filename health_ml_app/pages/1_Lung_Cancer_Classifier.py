import pandas as pd
import streamlit as st

from core.lung import config as C
from core.lung.predict import ImageValidationError, combine, load_models, pick_device, predict, preprocess, validate_image
from core.ui import LUNG_DIR, disclaimer_banner, page_setup, pct, result_footer, verdict_box

page_setup("Lung cancer classifier", "🫁")
from core.model_store import ensure_models_or_warn
ensure_models_or_warn()

@st.cache_resource(show_spinner="Loading the lung cancer models…")
def get_models(variant: str):
    return load_models(variant, LUNG_DIR, pick_device())


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    variant = st.radio("Model version", ["tuned", "baseline"], index=0,
                       format_func=lambda v: {"tuned": "Tuned (recommended)", "baseline": "Baseline"}[v],
                       help="Tuned = the models re-trained with the best hyper-parameters found in the notebook.")
    st.caption(f"Model folder: `{LUNG_DIR}`")

st.title("🫁 Lung cancer image classifier")
disclaimer_banner()

with st.expander("What kind of image should I upload?", expanded=False):
    st.markdown(
        f"""
* The models were trained on **1,930 grayscale lung CT image slices, 256 × 256 px, PNG** (305 non-cancerous,
  1,625 cancerous). They have only ever seen images like that.
* Accepted file types: {", ".join(sorted(e.lstrip('.').upper() for e in C.IMG_EXTS))}; up to {C.MAX_UPLOAD_MB} MB;
  at least {C.MIN_SIDE_PX} × {C.MIN_SIDE_PX} px.
* The app accepts any image, but **photos, X-rays, MRI or colour images are outside what the models learned** and
  will still get an answer that means nothing. You will see a warning when an image looks unlike the training data.
* Uploaded images are processed in memory and not stored.
"""
    )

loaded, load_errors = get_models(variant)
for err in load_errors:
    st.error(err, icon="🚫")
if not loaded:
    st.info("No lung model could be loaded, so predictions are unavailable. Copy the `.pth` files saved by the "
            "notebook (its `outputs/` folder) into the model folder shown in the sidebar, then reload this page.")
    st.stop()
if len(loaded) < 3:
    st.warning(f"Only {len(loaded)} of 3 models loaded; the combined result uses the available models only.")

upload = st.file_uploader("Upload a lung CT image", type=[e.lstrip(".") for e in sorted(C.IMG_EXTS)],
                          accept_multiple_files=False)
if upload is None:
    st.stop()

try:
    v = validate_image(upload.getvalue(), upload.name)
except ImageValidationError as e:
    st.error(f"**This file can't be used.** {e}", icon="🚫")
    st.stop()

left, right = st.columns([1, 2], gap="large")
with left:
    st.image(v.image, caption=f"{upload.name} · {v.original_size[0]}×{v.original_size[1]} px · mode {v.original_mode}",
             width="stretch")
    for w in v.warnings:
        st.warning(w, icon="⚠️")

with right:
    with st.spinner("Running the three models…"):
        results = predict(loaded, preprocess(v.image))
    comb = combine(results)

    n, k = comb["n_models"], comb["votes_cancer"]
    if comb["tie"]:
        verdict_box("Combined estimate: undecided",
                    f"{k} of {n} models estimate the image appears cancerous; the vote is tied.", "mixed")
    elif comb["positive"]:
        verdict_box("Combined estimate: appears cancerous",
                    f"{k} of {n} models estimate the image appears cancerous"
                    + (" (all models agree)." if comb["unanimous"] else " (the models disagree)."),
                    "pos" if comb["unanimous"] else "mixed")
    else:
        verdict_box("Combined estimate: appears non-cancerous",
                    f"{n - k} of {n} models estimate the image appears non-cancerous"
                    + (" (all models agree)." if comb["unanimous"] else " (the models disagree)."),
                    "neg" if comb["unanimous"] else "mixed")
    if v.warnings:
        st.caption("⚠️ See the warnings beside the image: this estimate is especially unreliable for this upload.")

    st.markdown("#### Each model's estimate")
    for r in results:
        with st.container(border=True):
            a, b = st.columns([3, 2])
            with a:
                st.markdown(f"**{r['name']}** — {'🔴 appears cancerous' if r['positive'] else '🟢 appears non-cancerous'}")
                st.progress(min(max(r["p_cancer"], 0.0), 1.0),
                            text=f"Estimated probability of 'cancerous': {pct(r['p_cancer'])} (cut-off 50%)")
                st.caption(r["what"])
            with b:
                m = r["metrics"]
                st.caption("On the notebook's 290 held-out test images:")
                st.markdown(f"Accuracy **{pct(m['accuracy'])}** · AUC **{m['auc']:.3f}**  \n"
                            f"Caught **{pct(m['sensitivity'])}** of cancerous images  \n"
                            f"Correctly cleared **{pct(m['specificity'])}** of non-cancerous images")

    with st.expander("How are the three results combined?"):
        st.markdown(
            f"""
* Each model outputs a probability that the image belongs to the *cancerous* class. A model calls the image
  **cancerous-appearing when that probability is 50 % or more** — the same cut-off used for the notebook's test results.
* The **combined estimate is a majority vote**: positive when at least 2 of the 3 models say *cancerous-appearing*.
* The average probability across models is **{pct(comb['mean_p'])}** (range {pct(comb['min_p'])} – {pct(comb['max_p'])}).
  It is shown for context only; probabilities from different models are not directly comparable, which is why the vote is used.
* Note the trade-off in the test numbers: all models catch most cancerous images, but they wrongly flag a sizeable share of
  non-cancerous ones (for example the hybrid cleared only {pct(C.LUNG_MODELS['tuned'][2]['metrics']['specificity'])} of them).
  The test set was small (46 non-cancerous images), so these percentages are themselves uncertain.
"""
        )
        st.dataframe(pd.DataFrame([{"Model": r["name"], "P(cancerous)": round(r["p_cancer"], 4),
                                    "Call": r["label"]} for r in results]), hide_index=True, width="stretch")
    result_footer()
