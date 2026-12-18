"""Test fixtures: random-weight lung models + a diabetes bundle exported from FAKE data.

Nothing here touches your real models. The TabPFN stub (tests/stubs) is used so tests run offline.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
STUBS = ROOT / "tests" / "stubs"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(STUBS))


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory):
    import torch
    from core.lung import config as C

    d = tmp_path_factory.mktemp("models")
    (d / "lung").mkdir()
    for variant in ("tuned", "baseline"):
        for spec in C.LUNG_MODELS[variant]:
            torch.manual_seed(0)
            torch.save(spec["build"]().state_dict(), d / "lung" / spec["file"])

    csv = d / "fake.csv"
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(STUBS), str(ROOT)])}
    subprocess.run([sys.executable, str(ROOT / "tests" / "make_synthetic_brfss.py"), "--rows", "8000", "--out", str(csv)],
                   check=True, env=env)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "export_diabetes_models.py"), "--data", str(csv),
                    "--out", str(d / "diabetes"), "--max-epochs", "3", "--device", "cpu"],
                   check=True, env=env, stdout=subprocess.DEVNULL)
    os.environ["MODELS_DIR"] = str(d)
    return d
