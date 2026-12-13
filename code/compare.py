"""Compare experiments on the fixed validation split.

    python compare.py                       # table of all val runs -> results.md
    python compare.py --vote a b c          # majority vote over the per-sample votes of several experiments
    python compare.py --errors <exp> [N]    # show N wrong validation answers of an experiment

Reads runs/<kernel>/out/<experiment>/{metrics_val.json, preds_val.csv}.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import main_root  # noqa: E402

ROOT = main_root(Path(__file__).resolve().parent)  # runs/ is shared by all worktrees


def experiments():
    found = {}
    for m in sorted(ROOT.glob("runs/*/out/*/metrics_val.json"), key=lambda p: p.stat().st_mtime):
        d = m.parent
        if d.name.startswith("smoke"):
            continue
        found[d.name] = d  # later runs of the same name win
    return found


def load(name):
    d = experiments()[name]
    return json.loads((d / "metrics_val.json").read_text()), pd.read_csv(d / "preds_val.csv", dtype=str,
                                                                          keep_default_na=False)


def table():
    rows, per = [], {}
    for name, d in experiments().items():
        m = json.loads((d / "metrics_val.json").read_text())
        e = m["exp"]
        rows.append({"experiment": name, "model": e["model"] + ("+lora" if e.get("lora") else ""),
                     "strategy": e["strategy"], "k": e.get("k", 0), "n": e.get("n", 1),
                     "T": e.get("temperature", 0), "acc": m["acc"], "no_ans": m["no_answer"],
                     "sec": m["seconds"], "tok/row": round(m["gen_tokens"] / m["n_rows"] / e.get("n", 1)),
                     "kernel": d.parent.parent.name})
        per[name] = m["per_skill"]
    if not rows:
        print("no runs yet")
        return
    t = pd.DataFrame(rows).sort_values("acc", ascending=False)
    p = pd.DataFrame(per).loc[:, t["experiment"]]
    p.loc["ALL"] = t.set_index("experiment")["acc"]
    md = "# Validation results (457 rows, fixed split)\n\n" + t.to_markdown(index=False) \
         + "\n\n## Accuracy per skill\n\n" + (p * 100).round(0).astype("Int64").to_markdown() + "\n"
    (Path(__file__).resolve().parent / "results.md").write_text(md)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(t.to_string(index=False))
    print("-> results.md")


def vote(names):
    dfs = [load(n)[1].set_index("id") for n in names]
    base = dfs[0]
    preds = []
    for i in base.index:
        votes = []
        for d in dfs:
            votes += [v for v in json.loads(d.at[i, "votes"]) if v]
        preds.append(Counter(votes).most_common(1)[0][0] if votes else "")
    acc = (pd.Series(preds, index=base.index) == base["answer"]).mean()
    print(f"vote {names}: acc={acc:.4f}")
    return acc


def errors(name, n=30):
    m, df = load(name)
    bad = df[df["pred"] != df["answer"]]
    from common import load_data
    train, _ = load_data()
    q = train.set_index("id")["statement"]
    print(f"{name}: {len(bad)} wrong of {len(df)}; by skill:", bad["skill"].value_counts().to_dict())
    for r in bad.head(n).itertuples():
        print(f"\n[{r.skill}] {q[r.id]}\n  gold={r.answer} pred={r.pred} votes={r.votes}\n  "
              + r.raw[-400:].replace("\n", "\n  "))


def rerun(name, new_name):
    """Re-execute the code of a PoT experiment with the current tool runner (no new generation)."""
    from common import extract_code, fmt_value, load_data, run_codes, score
    d = experiments()[name]
    m = json.loads((d / "metrics_val.json").read_text())
    df = pd.read_csv(d / "preds_val.csv", dtype=str, keep_default_na=False)
    train, _ = load_data()
    q = train.set_index("id")["statement"]
    res = run_codes([extract_code(t) for t in df["raw"]])
    df["pred"] = [fmt_value(v, q[i]) if v is not None else "" for (v, _), i in zip(res, df["id"])]
    df["votes"] = [json.dumps([p]) for p in df["pred"]]
    acc, per = score(df)
    out = d.parent / new_name
    out.mkdir(exist_ok=True)
    df.to_csv(out / "preds_val.csv", index=False)
    m.update(name=new_name, acc=round(acc, 4), per_skill=per, no_answer=int((df["pred"] == "").sum()),
             note=f"code of {name} re-executed with the current runner")
    (out / "metrics_val.json").write_text(json.dumps(m, ensure_ascii=False, indent=1))
    print(f"{name} -> {new_name}: acc={acc:.4f} no_answer={m['no_answer']}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--rerun":
        rerun(a[1], a[2])
        sys.exit()
    a = sys.argv[1:]
    if a and a[0] == "--vote":
        vote(a[1:])
    elif a and a[0] == "--errors":
        errors(a[1], int(a[2]) if len(a) > 2 else 30)
    else:
        table()
