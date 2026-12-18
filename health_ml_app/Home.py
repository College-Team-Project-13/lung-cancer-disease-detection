"""Health ML Estimator — home page.

Run with:  streamlit run Home.py
"""
import streamlit as st

from core.diabetes.bundle import missing_files
from core.lung.config import LUNG_MODELS
from core.ui import DIABETES_DIR, LUNG_DIR, disclaimer_banner, page_setup

page_setup("Home", "🩺")
from core.model_store import ensure_models_or_warn
ensure_models_or_warn()
st.title("🩺 Health ML Estimator")
st.caption("A student team project: two machine-learning features, three models each.")
disclaimer_banner()

c1, c2 = st.columns(2)
with c1:
    st.subheader("🫁 Lung cancer image classifier")
    st.write("Upload a lung CT image slice. Three image models each estimate whether it **appears cancerous or "
             "non-cancerous**, and the app shows every model's result plus a combined majority vote.")
    st.page_link("pages/1_Lung_Cancer_Classifier.py", label="Open the lung cancer classifier", icon="➡️")
with c2:
    st.subheader("🩸 Diabetes risk predictor")
    st.write("Answer a short health questionnaire (based on the CDC BRFSS survey). Three models each estimate "
             "whether **diabetes is indicated**, and the app shows every model's result plus a combined majority vote.")
    st.page_link("pages/2_Diabetes_Predictor.py", label="Open the diabetes predictor", icon="➡️")

st.divider()
st.subheader("How the three models' results are combined")
st.markdown(
    """
Each feature uses **three different models**, and the app always shows **all three results side by side** — the
probability each model gives and the yes/no call it makes at its own decision threshold.

The headline result is a **majority vote**: the combined estimate is positive when **at least 2 of the 3 models**
make a positive call. Simple voting was chosen because it is easy to explain and no single model decides on its own.
The app also says whether the models **agree** (3 of 3) or **disagree** (2 of 3); disagreement means the input is a
borderline or unusual case and the estimate deserves even less weight.

* **Lung models** call an image *cancerous-appearing* when their probability is **50 % or higher** (the threshold the
  notebook used for its test results).
* **Diabetes models** use a lower **screening threshold** chosen during training to catch most people with diabetes
  (maximising the F2 score). That means they deliberately raise many false alarms — see the predictor page for numbers.
"""
)

st.divider()
st.subheader("Model files status")
lung_missing = [s["file"] for s in LUNG_MODELS["tuned"] if not (LUNG_DIR / s["file"]).exists()]
diab_missing = missing_files(DIABETES_DIR)
s1, s2 = st.columns(2)
with s1:
    if lung_missing:
        st.error(f"Lung models: missing {', '.join(lung_missing)} in `{LUNG_DIR}`. See README → Setup step 3.")
    else:
        st.success("Lung models: all three tuned model files found.")
with s2:
    if diab_missing:
        st.error(f"Diabetes models: not exported yet (`{DIABETES_DIR}`). See README → Setup step 4.")
    else:
        st.success("Diabetes models: exported model bundle found.")
