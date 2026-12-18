"""Write a small FAKE dataset shaped like LLCP2025.csv, for smoke-testing the export script and the app.

The values are random (with a few made-up associations so the models have something to learn).
Models exported from this file are meaningless; never use them for anything but testing.

    python tests/make_synthetic_brfss.py --rows 6000 --out /tmp/fake_LLCP2025.csv
"""
import argparse

import numpy as np
import pandas as pd


def make(n, seed=0):
    r = np.random.default_rng(seed)
    yn = lambda p=0.2: np.where(r.random(n) < p, 1, 2) + np.where(r.random(n) < 0.02, 5, 0)   # 1/2, some 7 (don't know)
    d = pd.DataFrame({
        "_AGE80": r.integers(18, 81, n), "_BMI5": (r.normal(28, 6, n).clip(13, 69) * 100).round(),
        "PHYSHLTH": r.choice([88, 1, 2, 5, 10, 30, 77], n, p=[.6, .1, .08, .08, .06, .06, .02]),
        "MENTHLTH": r.choice([88, 1, 2, 5, 10, 30, 99], n, p=[.6, .1, .08, .08, .06, .06, .02]),
        "SLEPTIM1": r.choice([5, 6, 7, 8, 9, 77], n), "GENHLTH": r.choice([1, 2, 3, 4, 5, 7], n, p=[.15, .3, .3, .15, .08, .02]),
        "_EDUCAG": r.choice([1, 2, 3, 4, 9], n), "_INCOMG1": r.choice([1, 2, 3, 4, 5, 6, 7, 9], n),
        "CHECKUP1": r.choice([1, 2, 3, 4, 8, 7], n), "_SMOKER3": r.choice([1, 2, 3, 4, 9], n), "_SEX": r.choice([1, 2], n),
        "BPHIGH6": r.choice([1, 2, 3, 4, 7], n, p=[.35, .02, .55, .06, .02]),
        "_RFDRHV9": r.choice([1, 2, 9], n, p=[.9, .06, .04]), "_FRTLT1A": r.choice([1, 2, 9], n),
        "_VEGLT1A": r.choice([1, 2, 9], n), "_HLTHPL2": r.choice([1, 2, 9], n, p=[.9, .07, .03]),
        "_RACE": r.choice([1, 2, 3, 4, 5, 6, 7, 8, 9], n), "EMPLOY1": r.choice([1, 2, 3, 4, 5, 6, 7, 8, 9], n),
        "MARITAL": r.choice([1, 2, 3, 4, 5, 6, 9], n),
    })
    for c in ["TOLDHI3", "CVDINFR4", "CVDCRHD4", "CVDSTRK3", "ASTHMA3", "CHCSCNC1", "CHCOCNC1", "CHCCOPD3",
              "ADDEPEV3", "CHCKDNY2", "HAVARTH4", "EXERANY2", "DIFFWALK", "MEDCOST1"]:
        d[c] = yn(0.7 if c == "EXERANY2" else 0.15)
    z = (0.04 * (d["_AGE80"] - 50) + 0.08 * (d["_BMI5"] / 100 - 28) + 0.6 * (d["GENHLTH"].clip(1, 5) - 3)
         + 0.9 * (d["BPHIGH6"] == 1) + 0.5 * (d["TOLDHI3"] == 1) + 0.6 * (d["CHCKDNY2"] == 1)
         - 0.4 * (d["EXERANY2"] == 1) - 1.8 + r.normal(0, 1, n))
    p = 1 / (1 + np.exp(-z))
    d["DIABETE4"] = np.where(r.random(n) < p, 1, r.choice([3, 3, 3, 3, 4], n))
    excl = r.random(n) < 0.01                       # a few rows with codes the notebook excludes (2, 7, 9)
    d.loc[excl, "DIABETE4"] = r.choice([2, 7, 9], int(excl.sum()))
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=6000)
    ap.add_argument("--out", default="fake_LLCP2025.csv")
    a = ap.parse_args()
    df = make(a.rows)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} fake rows to {a.out} (prevalence {(df.DIABETE4 == 1).mean():.1%})")
