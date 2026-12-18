"""Check that the lung .pth files load into the app's architectures.

    python scripts/check_lung_models.py            # checks models/lung
    python scripts/check_lung_models.py --dir path/to/outputs
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.lung.predict import load_models  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default=str(ROOT / "models" / "lung"))
a = ap.parse_args()
ok = True
for variant in ("tuned", "baseline"):
    loaded, errors = load_models(variant, Path(a.dir))
    print(f"{variant:8s}: {len(loaded)}/3 loaded")
    for e in errors:
        print("   -", e)
    ok &= variant != "tuned" or not errors
sys.exit(0 if ok else 1)
