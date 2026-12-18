"""Downloads the trained models on a server (set MODELS_URL to the models.zip link)."""
from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import PurePosixPath

import streamlit as st

from .diabetes.bundle import missing_files
from .lung.config import LUNG_MODELS
from .ui import DIABETES_DIR, LUNG_DIR, MODELS_DIR


def _models_url():
    url = os.environ.get("MODELS_URL")
    if url:
        return url
    try:
        return st.secrets.get("MODELS_URL")
    except Exception:
        return None


def models_present() -> bool:
    lung_ok = all((LUNG_DIR / s["file"]).exists() for s in LUNG_MODELS["tuned"])
    return lung_ok and not missing_files(DIABETES_DIR)


def _extract(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            p = PurePosixPath(info.filename)
            if info.is_dir() or ".." in p.parts or p.parts[:1] != ("models",) or len(p.parts) < 3:
                continue
            if p.parts[1] not in ("lung", "diabetes"):
                continue
            target = MODELS_DIR.joinpath(*p.parts[1:])
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


@st.cache_resource(show_spinner="Downloading the trained models (first start only)…")
def ensure_models() -> str | None:
    if models_present():
        return None
    url = _models_url()
    if not url:
        return None
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
            with urllib.request.urlopen(url, timeout=120) as resp:
                shutil.copyfileobj(resp, tmp)
        _extract(tmp.name)
    except Exception as e:
        return f"Could not download the trained models from MODELS_URL ({type(e).__name__}: {e})."
    finally:
        if tmp is not None and os.path.exists(tmp.name):
            os.unlink(tmp.name)
    return None if models_present() else "The downloaded zip did not contain all the expected model files."


def ensure_models_or_warn():
    err = ensure_models()
    if err:
        st.error(err + " Check the MODELS_URL setting, then reload the page.", icon="🚫")
        ensure_models.clear()
