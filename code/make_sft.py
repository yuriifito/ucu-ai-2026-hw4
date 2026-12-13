"""Build an SFT config from teacher runs: keep only teacher completions whose answer is correct.

    python make_sft.py <out.json> <model: gemma|mamay> <teacher_exp>[:max_per_problem] [...] [key=value ...]

The student prompt is the same prompt the teacher got (build_prompt with the teacher experiment's strategy),
so the fine-tuned model is evaluated with that strategy. Only pool rows are used (never the validation split).
"""
import base64
import gzip
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import main_root  # noqa: E402

ROOT = main_root(Path(__file__).resolve().parent)  # runs/ is shared by all worktrees
from common import build_prompt, canon, extract_code, fmt_value, load_data, run_code, split_train  # noqa: E402


def find_preds(exp):
    c = sorted(list(ROOT.glob(f"runs/*/out/{exp}/preds_pool.csv")) + list(ROOT.glob(f"runs/*/out/{exp}/preds_synth.csv")),
               key=lambda p: p.stat().st_mtime)
    if not c:
        sys.exit(f"no pool predictions for {exp}")
    return c[-1]


def clean(t):
    t = re.sub(r"<think>.*?</think>", "", t, flags=re.S).strip()
    return t


def main():
    out, model, *rest = sys.argv[1:]
    teachers = [a for a in rest if "=" not in a]
    extra = dict(a.split("=", 1) for a in rest if "=" in a)
    train, _ = load_data()
    pool, val = split_train(train)
    stat = pool.set_index("id")
    synth = sorted(ROOT.glob("configs/synth*.csv"))
    if synth:  # synthetic problems used by teacher runs
        stat = pd.concat([stat] + [pd.read_csv(f, dtype=str, keep_default_na=False).set_index("id") for f in synth])
    pairs = []
    for t in teachers:
        exp, _, k = t.partition(":")
        k = int(k or 2)
        p = find_preds(exp)
        m = json.loads((p.parent / p.name.replace("preds_", "metrics_").replace(".csv", ".json")).read_text())
        strategy = m["exp"]["strategy"]
        df = pd.read_csv(p, dtype=str, keep_default_na=False)
        assert not set(df["id"]) & set(val["id"]), "validation rows in teacher data"
        n0 = len(pairs)
        for r in df.itertuples():
            row = stat.loc[r.id]
            seen = set()
            for txt in json.loads(r.raws):
                txt = clean(txt)
                if strategy.startswith("pot"):
                    v, _ = run_code(extract_code(txt))
                    ok = v is not None and fmt_value(v, row.statement) == r.answer
                else:
                    ok = canon(txt, row.statement) == r.answer and "Відповідь:" in txt
                latin = not strategy.startswith("pot") and re.search(r"[a-zA-Z]{12,}", txt)  # drop English solutions
                if ok and txt not in seen and not latin:
                    seen.add(txt)
                    prompt = build_prompt(strategy, {"statement": row.statement, "skill": row.skill, "id": r.id})
                    pairs.append({"prompt": prompt, "response": txt, "skill": row.skill})
                if len(seen) >= k:
                    break
        print(f"{exp} ({strategy}): {len(pairs) - n0} pairs from {len(df)} problems")
    cfg = {"model": model, **{k: json.loads(v) for k, v in extra.items()}}
    cfg["data_b64"] = base64.b64encode(gzip.compress(json.dumps(
        [{"prompt": p["prompt"], "response": p["response"]} for p in pairs], ensure_ascii=False).encode())).decode()
    Path(out).write_text(json.dumps(cfg))
    (Path(out).with_suffix(".pairs.jsonl")).write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs))
    print(f"{len(pairs)} pairs -> {out}")


if __name__ == "__main__":
    main()
