"""Submission 3: Gemma+LoRA answers; on the routed skills, majority vote of Gemma+LoRA, MamayLM+LoRA and
MamayLM-written code (the code answer when all three differ).

    python code/vote3.py [out_dir]     # default runs/routed/vote3
"""
import collections, glob, sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import main_root  # noqa: E402

ROOT = main_root(Path(__file__).resolve().parent)
SKILLS = ["AVG", "D-SUB", "G-VOL", "N-DIV-MULTI", "N-GCD", "N-LCM"]
MAIN, OTHER, CODE = "gemma-sft-cot", "mamay-sft-cot", "mamay-pot2-route"


def load(exp, split):
    f = glob.glob(str(ROOT / f"runs/*/out/{exp}/preds_{split}.csv"))
    return pd.read_csv(f[0], dtype=str, keep_default_na=False).set_index("id")


def vote(split):
    g, m, p = load(MAIN, split), load(OTHER, split), load(CODE, split)
    out = g.pred.copy()
    for i in g.index:
        if g.skill[i] in SKILLS and i in p.index:
            top, n = collections.Counter([g.pred[i], m.pred[i], p.pred[i]]).most_common(1)[0]
            out[i] = top if n >= 2 else p.pred[i]
    return g, out


def main():
    out_dir = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "runs/routed/vote3")
    g, v = vote("val")
    print(f"val acc {(v == g.answer).mean():.4f}")
    g, v = vote("test")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": g.index, "answer": v.replace("", "0").values}).to_csv(out_dir / "submission.csv", index=False)
    print(f"wrote {out_dir / 'submission.csv'} ({len(v)} rows)")


if __name__ == "__main__":
    main()
