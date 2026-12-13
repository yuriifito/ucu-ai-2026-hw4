"""Per-skill routing: take answers from a `base` experiment, but for chosen skills use `alt`.

    python route.py <base_exp> <alt_exp> <out_dir> [SKILL ...]

Skills default to those where `alt` beats `base` on val (note: picked on val, so val acc
of the router is optimistic; route.py also prints a 2-fold CV estimate).
Writes <out_dir>/preds_val.csv, metrics_val.json and, if both have test preds, submission.csv.
"""
import glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import main_root  # noqa: E402

ROOT = main_root(Path(__file__).resolve().parent)  # repository root: data/ and runs/ live there


def load(exp, split):
    f = glob.glob(str(ROOT / f"runs/*/out/{exp}/preds_{split}.csv"))
    return pd.read_csv(f[0], dtype=str, keep_default_na=False).set_index("id") if f else None


def pick(base, alt, idx):
    b = (base.loc[idx].pred == base.loc[idx].answer).groupby(base.loc[idx].skill).mean()
    ia = idx[np.isin(idx, alt.index)]
    a = (alt.loc[ia].pred == alt.loc[ia].answer).groupby(alt.loc[ia].skill).mean()
    return sorted(s for s in a.index if a[s] > b.get(s, 0))


def combine(base, alt, skills):
    out = base.copy()
    m = out.skill.isin(skills) & out.index.isin(alt.index)
    out.loc[m, "pred"] = alt.loc[out.index[m], "pred"]
    return out


def main():
    base_exp, alt_exp, out_dir, *skills = sys.argv[1:]
    bv, av = load(base_exp, "val"), load(alt_exp, "val")
    if not skills:
        skills = pick(bv, av, bv.index.values)
    rv = combine(bv, av, skills)
    acc = float((rv.pred == rv.answer).mean())
    rng, cv = np.random.default_rng(0), []
    for _ in range(200):
        idx = rng.permutation(bv.index.values)
        h = len(idx) // 2
        for tr, te in ((idx[:h], idx[h:]), (idx[h:], idx[:h])):
            r = combine(bv.loc[te], av, pick(bv, av, tr))
            cv.append((r.pred == r.answer).mean())
    out = ROOT / "runs/routed" / out_dir
    out.mkdir(parents=True, exist_ok=True)
    rv.reset_index().to_csv(out / "preds_val.csv", index=False)
    json.dump({"acc": acc, "cv_acc": float(np.mean(cv)), "base": base_exp, "alt": alt_exp,
               "skills": skills, "per_skill": (rv.pred == rv.answer).groupby(rv.skill).mean().to_dict()},
              open(out / "metrics_val.json", "w"), indent=1, ensure_ascii=False)
    print(f"skills={skills}\nval acc={acc:.4f} (optimistic)  2-fold CV acc={np.mean(cv):.4f}")
    bt, at = load(base_exp, "test"), load(alt_exp, "test")
    if bt is not None and at is not None:
        rt = combine(bt, at, skills)
        n = int((rt.skill.isin(skills) & rt.index.isin(at.index)).sum())
        rt["answer"] = rt.pred.replace("", "0")
        rt[["answer"]].reset_index().to_csv(out / "submission.csv", index=False)
        print(f"test: {n} rows from {alt_exp}; wrote {out/'submission.csv'} ({len(rt)} rows)")


if __name__ == "__main__":
    main()
