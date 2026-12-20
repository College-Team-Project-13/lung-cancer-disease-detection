import pandas as pd
import streamlit as st

from core.model_store import ensure_models_or_warn

from core.diabetes.bundle import BundleError, DiabetesPredictor, combine
from core.diabetes.features import (ALL_QUESTIONS, BMI_MODES, KEY_LAYOUT, OPTIONAL_RAW, QUESTION_BY_RAW, UNKNOWN,
                                    answers_to_raw, compute_bmi)
from core.ui import DIABETES_DIR, disclaimer_banner, page_setup, pct, result_footer, verdict_box

page_setup("Diabetes predictor", "🩸")
ensure_models_or_warn()


@st.cache_resource(show_spinner="Preparing the diabetes models…")
def get_predictor():
    return DiabetesPredictor(DIABETES_DIR, log=lambda *a, **k: None)


st.title("🩸 Diabetes risk predictor")
disclaimer_banner()

try:
    predictor = get_predictor()
except BundleError as e:
    st.error(str(e), icon="🚫")
    st.info("See README → Setup step 4. The notebook evaluated these models with cross-validation but did not save "
            "a deployable copy, so a one-time export is needed before this page can make predictions.")
    st.stop()
for w in predictor.version_warnings:
    st.warning(w)

hidden = predictor.hidden_raw_columns
cfg = predictor.config

# ------------------------------------------------------------------ example / clear helpers
EXAMPLE = {"_AGE80": 58, "_SEX": "Male", "_RACE": "White, non-Hispanic", "MARITAL": "Married",
           "_EDUCAG": "Graduated high school", "_INCOMG1": "$35,000 – $49,999", "EMPLOY1": "Employed for wages",
           "GENHLTH": "Fair", "PHYSHLTH": 5, "MENTHLTH": 2, "SLEPTIM1": 6, "CHECKUP1": "Within the past year",
           "EXERANY2": "No", "_SMOKER3": "Former smoker", "_RFDRHV9": "No", "_FRTLT1A": "No", "_VEGLT1A": "Yes",
           "_HLTHPL2": "Yes", "MEDCOST1": "No", "DIFFWALK": "No", "BPHIGH6": "Yes", "TOLDHI3": "Yes", "CVDINFR4": "No",
           "CVDCRHD4": "No", "CVDSTRK3": "No", "CHCKDNY2": "No", "ASTHMA3": "No", "CHCCOPD3": "No", "CHCSCNC1": "No",
           "CHCOCNC1": "No", "ADDEPEV3": "No", "HAVARTH4": "Yes"}


def fill_example():
    for q in ALL_QUESTIONS:
        val = EXAMPLE[q["raw"]]
        st.session_state[f"q_{q['raw']}"] = val
        if q["kind"] == "int":
            st.session_state[f"unk_{q['raw']}"] = False
    st.session_state.update(bmi_mode=BMI_MODES[0], h_cm=175.0, w_kg=98.0)


def clear_form():
    for key in list(st.session_state.keys()):
        if key.startswith(("q_", "unk_")) or key in ("h_cm", "w_kg", "ft", "inch", "lb", "bmi_val"):
            del st.session_state[key]
    st.session_state["bmi_mode"] = BMI_MODES[0]


b1, b2, _ = st.columns([1, 1, 4])
b1.button("Fill in an example", on_click=fill_example, help="Fictional answers, for trying the app out.")
b2.button("Clear all answers", on_click=clear_form)

st.markdown("Answer the **key questions** below. If you don't know an answer or prefer not to say, choose "
            f"**“{UNKNOWN}”** — the models then use a typical value from the training data.")
with st.expander("Why these questions?"):
    st.write("These are the answers the models rely on most. We tested this on 15,000 survey records: leaving any of "
             "them unanswered lowers the models' accuracy the most, while asking only these keeps nearly all of it "
             "(AUC 0.819 vs 0.824 with every question). The other questions are optional and can make the estimate "
             "slightly more specific to you."
             + (" Some survey questions are never asked because the models don't use them: "
                + ", ".join(sorted(cfg.get("dropped_features", []))) + "." if hidden else ""))


def ask(q, optional=False):
    """Draw one question and return its answer (option label, number, UNKNOWN or None)."""
    key = f"q_{q['raw']}"
    if q["kind"] == "choice":
        options = [lab for lab, _ in q["options"]] + [UNKNOWN]
        if optional:
            st.session_state.setdefault(key, UNKNOWN)
            return st.selectbox(q["label"], options, key=key, help=q["help"])
        return st.selectbox(q["label"], options, index=None, placeholder="Select an answer…", key=key, help=q["help"])
    unk = False
    if q.get("unknown_code") is not None:
        if optional:
            st.session_state.setdefault(f"unk_{q['raw']}", True)
        unk = st.checkbox(f"{UNKNOWN}", key=f"unk_{q['raw']}")
    val = st.number_input(q["label"], min_value=q["min"], max_value=q["max"], value=None, step=1,
                          placeholder=f"{q['min']}–{q['max']}", key=key, help=q["help"], disabled=unk)
    return UNKNOWN if unk else val


def two_columns(questions, optional=False):
    cols = st.columns(2, gap="large")
    for i, q in enumerate(questions):
        with cols[i % 2]:
            answers[q["raw"]] = ask(q, optional)


# ------------------------------------------------------------------ key questions
answers, bmi_kw = {}, {}
for title, raws in KEY_LAYOUT:
    qs = [QUESTION_BY_RAW[r] for r in raws if r not in hidden]
    if not qs:
        continue
    st.subheader(title)
    two_columns(qs)
    if title == "About you" and "_BMI5" not in hidden:
        st.markdown("**Height and weight** (used to calculate BMI)")
        mode = st.radio("How would you like to enter this?", BMI_MODES, key="bmi_mode", horizontal=True,
                        label_visibility="collapsed")
        if mode == BMI_MODES[0]:
            x, y_ = st.columns(2)
            bmi_kw["height_cm"] = x.number_input("Height (cm)", 100.0, 250.0, value=None, step=1.0, key="h_cm")
            bmi_kw["weight_kg"] = y_.number_input("Weight (kg)", 25.0, 350.0, value=None, step=0.5, key="w_kg")
        elif mode == BMI_MODES[1]:
            x, y_, z = st.columns(3)
            bmi_kw["feet"] = x.number_input("Height (feet)", 3, 8, value=None, step=1, key="ft")
            bmi_kw["inches"] = y_.number_input("Height (inches)", 0.0, 11.9, value=None, step=0.5, key="inch")
            bmi_kw["pounds"] = z.number_input("Weight (lb)", 50.0, 800.0, value=None, step=1.0, key="lb")
        elif mode == BMI_MODES[2]:
            bmi_kw["bmi"] = st.number_input("BMI (kg/m²)", 5.0, 100.0, value=None, step=0.1, key="bmi_val")

# ------------------------------------------------------------------ optional questions
optional_qs = [QUESTION_BY_RAW[r] for r in OPTIONAL_RAW if r not in hidden]
if optional_qs:
    with st.expander(f"More questions (optional, {len(optional_qs)}) — can make the estimate slightly more specific"):
        st.caption(f"These start as “{UNKNOWN}”. Change any you'd like to answer.")
        two_columns(optional_qs, optional=True)

st.divider()
go = st.button("Estimate diabetes risk", type="primary")
if not go:
    st.stop()

# ------------------------------------------------------------------ validate + predict
errors = []
bmi_value = None
if "_BMI5" not in hidden:
    bmi_value, bmi_errors = compute_bmi(st.session_state.get("bmi_mode", BMI_MODES[0]), **bmi_kw)
    errors += bmi_errors
raw, form_errors, notes = answers_to_raw(answers, bmi_value, hidden, optional=set(OPTIONAL_RAW))
errors = form_errors + errors
if errors:
    st.error("**Please fix the following before an estimate can be made:**\n\n" + "\n".join(f"- {e}" for e in errors),
             icon="✋")
    st.stop()

try:
    with st.spinner("Running the model…" if len(predictor.active) == 1 else "Running the models…"):
        results = predictor.predict(raw)
except Exception as e:  # unexpected failure: show a readable message instead of a stack trace
    st.error(f"Something went wrong while running the models ({type(e).__name__}: {e}). Please try again; "
             "if it keeps happening, re-export the models (README → Setup step 4).", icon="🚫")
    st.stop()
comb = combine(results)

st.subheader("Results")
if bmi_value is not None:
    st.caption(f"BMI used: {bmi_value:.1f}")
for n_ in notes:
    st.caption("ℹ️ " + n_)

k, n = comb["votes_positive"], comb["n_models"]
if n == 1:
    r0 = results[0]
    verdict_box(f"Estimate ({r0['name']}): diabetes {'indicated' if r0['positive'] else 'not indicated'}",
                ("The model flags a pattern of answers similar to people with diabetes in the survey."
                 if r0["positive"] else "The model does not flag diabetes for these answers."),
                "pos" if r0["positive"] else "neg")
elif comb["positive"]:
    verdict_box("Combined estimate: diabetes indicated",
                f"{k} of {n} models flag a pattern of answers similar to people with diabetes in the survey"
                + (" (all models agree)." if comb["unanimous"] else " (the models disagree)."),
                "pos" if comb["unanimous"] else "mixed")
else:
    verdict_box("Combined estimate: diabetes not indicated",
                f"{n - k} of {n} models do not flag diabetes for these answers"
                + (" (all models agree)." if comb["unanimous"] else " (the models disagree)."),
                "neg" if comb["unanimous"] else "mixed")
if n < 3:
    st.caption(f"This version runs {' and '.join(predictor.active_names)} only. The full app compares three models: "
               + ", ".join(predictor.names) + ".")

cols = st.columns(len(results))
for col, r in zip(cols, results):
    with col, st.container(border=True):
        st.markdown(f"**{r['name']}**")
        st.markdown("🔴 Diabetes indicated" if r["positive"] else "🟢 Not indicated")
        st.progress(min(max(r["p"], 0.0), 1.0), text=f"Risk score {pct(r['p'])}")
        st.caption(f"Flags diabetes at a score of {pct(r['threshold'])} or more (screening threshold).")
        cv = r.get("cv") or {}
        if cv:
            st.caption(f"In cross-validation on 47,197 survey records: AUC {cv['auc']:.3f}; caught {pct(cv['recall'])} "
                       f"of people with diabetes; {pct(cv['precision'])} of people it flagged actually had diabetes.")
        if "components" in r:
            st.caption("Combines: " + ", ".join(f"{k_} {pct(v_)}" for k_, v_ in r["components"].items()))

cvs = [r["cv"] for r in results if r.get("cv")]
prec_rng = f"{100 * min(c['precision'] for c in cvs):.0f}–{100 * max(c['precision'] for c in cvs):.0f} %" if cvs else "a minority"
rec_rng = f"{100 * min(c['recall'] for c in cvs):.0f}–{100 * max(c['recall'] for c in cvs):.0f} %" if cvs else "most"
with st.expander("How to read these results, and how they are combined", expanded=True):
    st.markdown(
        f"""
* **Risk score** — each model's estimated probability that someone with these answers reported a diabetes
  diagnosis in the 2025 CDC BRFSS survey. It reflects *survey patterns*, not a blood test.
* **Screening threshold** — each model flags diabetes when its score passes a cut-off that was chosen during training
  to catch most people with diabetes (maximising F2, which weights catching cases twice as much as avoiding false alarms).
  The cut-offs are well below 50 %, so **most people flagged do not have diabetes**: in cross-validation only about
  **{prec_rng}** of flagged records really had diabetes, while about **{rec_rng}** of people with diabetes were caught.
* **The models**: the full app has three — a custom residual neural network, a {predictor.names[1]}, and a hybrid
  that stacks the neural network, the {predictor.names[1]} and gradient boosting with a logistic-regression
  meta-learner. This version runs: {", ".join(predictor.active_names)}.
* **Combined estimate** — {"a majority vote: *diabetes indicated* when more than half of the models shown flag it."
  if len(results) > 1 else "with one model, the estimate is that model's own call."}
* **Pre-diabetes** was counted as “no diabetes” when the models were trained, so a negative result says nothing about
  pre-diabetes.
"""
        )
    st.dataframe(pd.DataFrame([{"Model": r["name"], "Risk score": round(r["p"], 4),
                                "Threshold": round(r["threshold"], 4),
                                "Call": "Indicated" if r["positive"] else "Not indicated"} for r in results]),
                 hide_index=True)
result_footer()
