"""Run with:  pytest -q tests      (takes ~1–2 minutes; uses fake data and random weights)"""
import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

from core.diabetes.features import ALL_QUESTIONS, BMI_MODES, UNKNOWN, answers_to_raw, compute_bmi


def png_bytes(arr, mode="L"):
    b = io.BytesIO(); Image.fromarray(arr.astype("uint8"), mode).save(b, "PNG"); return b.getvalue()


# ------------------------------------------------------------------ lung
def test_lung_validation_rejects_bad_files():
    from core.lung.predict import ImageValidationError, validate_image
    good = png_bytes(np.random.rand(256, 256) * 255)
    for data, name, msg in [(b"", "a.png", "empty"), (b"hello", "a.png", "could not be read"),
                            (good, "a.pdf", "not a supported"), (png_bytes(np.zeros((20, 20))), "a.png", "at least")]:
        with pytest.raises(ImageValidationError, match=msg):
            validate_image(data, name)


def test_lung_validation_warns_on_colour_and_shape():
    from core.lung.predict import validate_image
    colour = np.zeros((200, 400, 3)); colour[..., 0] = 255
    v = validate_image(png_bytes(colour, "RGB"), "c.png")
    assert any("colour" in w for w in v.warnings) and any("not square" in w for w in v.warnings)
    assert validate_image(png_bytes(np.random.rand(256, 256) * 255), "g.png").warnings == []


def test_lung_models_load_and_predict(models_dir):
    from core.lung.predict import combine, load_models, predict, preprocess, validate_image
    loaded, errors = load_models("tuned", models_dir / "lung")
    assert errors == [] and len(loaded) == 3
    x = preprocess(validate_image(png_bytes(np.random.rand(256, 256) * 255), "g.png").image)
    assert tuple(x.shape) == (1, 3, 224, 224)
    res = predict(loaded, x)
    assert all(0 <= r["p_cancer"] <= 1 for r in res)
    c = combine(res)
    assert c["positive"] == (c["votes_cancer"] >= 2)


def test_lung_missing_file_message(tmp_path):
    from core.lung.predict import load_models
    loaded, errors = load_models("tuned", tmp_path)
    assert loaded == [] and len(errors) == 3 and "not found" in errors[0]


# ------------------------------------------------------------------ diabetes inputs
def full_answers():
    return {q["raw"]: (q["options"][0][0] if q["kind"] == "choice" else q["min"] + 1) for q in ALL_QUESTIONS}


def test_diabetes_valid_answers_encode():
    raw, errors, _ = answers_to_raw(full_answers(), 27.5)
    assert errors == [] and raw.shape == (1, 33) and raw["_BMI5"].iloc[0] == 2750


def test_diabetes_errors_are_specific():
    a = full_answers(); a["GENHLTH"] = None; a["PHYSHLTH"] = 31; a["_AGE80"] = 12
    raw, errors, _ = answers_to_raw(a, None)
    assert raw is None and len(errors) == 3
    assert any("rate your health" in e for e in errors) and any("between 0 and 30" in e for e in errors)


def test_diabetes_too_many_unknowns_refused():
    a = {q["raw"]: UNKNOWN for q in ALL_QUESTIONS}; a["_AGE80"] = 40
    raw, errors, _ = answers_to_raw(a, None)
    assert raw is None and "Please answer more questions" in errors[0]


def test_bmi():
    assert compute_bmi(BMI_MODES[0], height_cm=180, weight_kg=81) == (25.0, [])
    assert compute_bmi(BMI_MODES[1], feet=5, inches=9, pounds=180)[0] == 26.6
    assert compute_bmi(BMI_MODES[0], height_cm=150, weight_kg=300)[0] is None
    assert compute_bmi(BMI_MODES[3]) == (None, [])


def test_diabetes_predictor(models_dir):
    from core.diabetes.bundle import DiabetesPredictor
    p = DiabetesPredictor(models_dir / "diabetes", log=lambda *a: None)
    raw, errors, _ = answers_to_raw(full_answers(), 31.0, p.hidden_raw_columns)
    res = p.predict(raw)
    assert [r["name"] for r in res] == ["Custom NN", "TabPFN (pre-trained)", "Hybrid (stack)"]
    assert all(0 <= r["p"] <= 1 and 0 < r["threshold"] < 1 for r in res)


# ------------------------------------------------------------------ Streamlit pages (headless)
def test_pages_render(models_dir):
    from streamlit.testing.v1 import AppTest
    home = AppTest.from_file(str(ROOT / "Home.py"), default_timeout=60).run()
    assert not home.exception and any("all three tuned model files found" in s.value for s in home.success)

    lung = AppTest.from_file(str(ROOT / "pages/1_Lung_Cancer_Classifier.py"), default_timeout=120).run()
    assert not lung.exception and not lung.error


def test_diabetes_page_flow(models_dir):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "pages/2_Diabetes_Predictor.py"), default_timeout=120).run()
    assert not at.exception
    estimate = next(b for b in at.button if b.label == "Estimate diabetes risk")
    estimate.click().run()
    assert at.error and "Please fix the following" in at.error[0].value       # empty form -> clear errors

    next(b for b in at.button if b.label == "Fill in an example").click().run()
    next(b for b in at.button if b.label == "Estimate diabetes risk").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    md = " ".join(m.value for m in at.markdown)
    assert "Combined estimate" in md and "NOT A DIAGNOSIS" in md
