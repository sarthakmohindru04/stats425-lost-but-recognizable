"""Step 1b: corrected strict label for the scientific-notation grading artifact.

Problem: the paper's grader marks answers like `3.89\\times10^{-10}` wrong when the reference
is written `3.89e-10` (58 Minerva problems have e-notation references).

Fix (narrow, only ever flips wrong -> right):
  - pred, after stripping whitespace and trailing `\\,` / `\\!` spacing, must be exactly
    [-]a\\times10^{b}, [-]a\\times10^b, [-]a*10^b, [-]ax10^b, or 10^{b}
    (\\cdot also accepted as the multiplication sign); no units or other text;
  - the reference must parse as a plain float;
  - correct if |pred - gt| <= 1e-4 * |gt| (the grader's relative tolerance).
Grade timeouts are left untouched (still excluded from judge analyses).
graded_main.parquet is NOT modified; output goes to analysis/labels/.
"""
import math
import re

import pandas as pd

from common import OUT, load_graded, save_table

LAB = OUT / "labels"
LAB.mkdir(exist_ok=True)

SCI = re.compile(r"(-?)(?:([0-9]*\.?[0-9]+)(?:\\times|\\cdot|\*|x))?10\^(?:\{(-?[0-9]+)\}|(-?[0-9]+))")


def sci_value(pred):
    if not isinstance(pred, str):
        return None
    s = re.sub(r"\s+", "", pred)
    s = re.sub(r"(\\[,!;:])+$", "", s)
    m = SCI.fullmatch(s)
    if not m:
        return None
    sign, mant, e1, e2 = m.groups()
    mant = float(mant) if mant else 1.0
    return (-1 if sign else 1) * mant * 10.0 ** int(e1 if e1 is not None else e2)


def as_float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


g = load_graded()
pv = g.pred.map(sci_value)
gv = g["gt"].map(as_float)
ok = pv.notna() & gv.notna()
close = pd.Series(False, index=g.index)
close[ok] = [math.isclose(a, b, rel_tol=1e-4) for a, b in zip(pv[ok], gv[ok])]

flip = close & ~g.correct_strict & ~g.grade_timeout & ~g.gt_broken
out = g[["pid", "benchmark", "model", "sample", "correct_strict", "grade_timeout"]].copy()
out["correct_fixed"] = g.correct_strict | flip
out["flipped"] = flip
out.to_parquet(LAB / "labels_fixed.parquet", index=False)

summ = out.groupby(["benchmark", "model"]).agg(
    samples=("flipped", "size"), flipped=("flipped", "sum"),
    pass1_strict=("correct_strict", "mean"), pass1_fixed=("correct_fixed", "mean"),
    problems_touched=("pid", lambda p: p[out.loc[p.index, "flipped"]].nunique())).reset_index()
save_table(summ.round(4), "step1b_label_fix_summary")
print(summ.round(4).to_string(index=False))
print("\nexamples of flipped preds:")
ex = g[flip].groupby("pred").size().sort_values(ascending=False).head(10)
print(ex.to_string())
print("\nsanity: no right->wrong flips:", bool((out.correct_strict & ~out.correct_fixed).sum() == 0))
