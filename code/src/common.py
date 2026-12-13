# ==== common.py: data, split, prompts, answer parsing and formatting, scoring ====
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
VAL_FRAC = 0.3


def main_root(start=None):
    """Root of the main git worktree: data/ and runs/ live there and are shared by all worktrees."""
    start = Path(start or (Path(__file__).resolve().parent.parent if "__file__" in globals() else "."))
    try:
        out = subprocess.run(["git", "-C", str(start), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                             capture_output=True, text=True).stdout.strip()
        return Path(out).parent if out else start
    except OSError:
        return start


def find_data_dir():
    for p in [os.environ.get("HW4_DATA", ""), "/kaggle/input/ukrainian-school-math-slm-hw4-ucu-ai-2026",
              str(main_root() / "data") if not Path("/kaggle").exists() else "", "data"]:
        if p and (Path(p) / "train.csv").exists():
            return Path(p)
    for p in Path("/kaggle/input").glob("**/train.csv"):  # newer Kaggle mounts competitions under subfolders
        if (p.parent / "test.csv").exists():
            return p.parent
    raise FileNotFoundError("train.csv not found")


def load_data():
    d = find_data_dir()
    train = pd.read_csv(d / "train.csv", dtype=str, keep_default_na=False)
    test = pd.read_csv(d / "test.csv", dtype=str, keep_default_na=False)
    return train, test


def split_train(train):
    """Fixed validation split: VAL_FRAC of every skill, seed SEED. Returns (pool, val)."""
    rng = np.random.default_rng(SEED)
    val_ids = []
    for _, g in train.sort_values("id").groupby("skill"):
        n = int(round(len(g) * VAL_FRAC))
        val_ids += list(rng.choice(g["id"].values, n, replace=False))
    is_val = train["id"].isin(set(val_ids))
    return train[~is_val].reset_index(drop=True), train[is_val].reset_index(drop=True)


# ---------- answers ----------

DEC_IN_TEXT = re.compile(r"\d[,.]\d")
NUM = re.compile(r"-?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def fmt_value(v, statement=""):
    """Canonical string of an exact value. A non-integer is a decimal when the problem has decimals in it
    and the value is a finite decimal, otherwise a fraction a/b in lowest terms (the dataset's convention)."""
    v = Fraction(v)
    if v.denominator == 1:
        return str(v.numerator)
    d = v.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d == 1 and DEC_IN_TEXT.search(statement or ""):
        return _exact_decimal(v)
    return f"{v.numerator}/{v.denominator}"


def _exact_decimal(v):
    sign = "-" if v < 0 else ""
    v = abs(v)
    k = 0
    while (v * 10 ** k).denominator != 1:
        k += 1
    n = (v * 10 ** k).numerator
    s = str(n).rjust(k + 1, "0")
    s = s[:-k] + "." + s[-k:] if k else s
    return sign + (s.rstrip("0").rstrip(".") if "." in s else s)


def parse_number(s):
    """A number written by the model (1 220, 17,7, 9/10, 3.50, 1 1/2) -> Fraction or None."""
    if s is None:
        return None
    s = str(s).replace("\u00a0", " ").replace("\u202f", " ").replace("\u2009", " ").replace("−", "-")
    s = s.replace("\\frac{", "").replace("}{", "/").replace("}", "")
    s = re.sub(r"(?<=\d)[ ](?=\d{3}(?!\d))", "", s)  # thousands separators
    m = re.search(r"(-?\d+)\s+(\d+)\s*/\s*(\d+)", s)  # mixed number
    if m and int(m.group(3)) != 0:
        whole, a, b = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return Fraction(whole) + (Fraction(a, b) if whole >= 0 else -Fraction(a, b))
    m = NUM.search(s)
    if not m:
        return None
    t = m.group(0).replace(" ", "").replace(",", ".")
    try:
        if "/" in t:
            a, b = t.split("/")
            return Fraction(Fraction(a), Fraction(b)) if Fraction(b) != 0 else None
        return Fraction(t)
    except (ValueError, ZeroDivisionError):
        return None


ANS_RE = re.compile(r"(?:Відповідь|Answer|ВІДПОВІДЬ)\s*[:：]?\s*\**\s*([^\n]*)", re.I)


def extract_answer(text):
    """Value after the last 'Відповідь:'; else the last number in the text."""
    text = text or ""
    hits = ANS_RE.findall(text)
    for h in reversed(hits):
        v = parse_number(h)
        if v is not None:
            return v
    m = re.search(r"\\boxed\{([^}]*)\}", text)
    if m and parse_number(m.group(1)) is not None:
        return parse_number(m.group(1))
    nums = NUM.findall(text.replace("\u00a0", " "))
    return parse_number(nums[-1]) if nums else None


def canon(text, statement=""):
    v = extract_answer(text) if not isinstance(text, Fraction) else text
    return None if v is None else fmt_value(v, statement)


# ---------- python tool ----------

CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)
RUNNER = r'''
import sys, math, fractions
from fractions import Fraction
from math import gcd, lcm
fractions.gcd, fractions.lcm = gcd, lcm  # models often write the Python 2 'from fractions import gcd'
src = sys.stdin.read()
ns = {"Fraction": Fraction, "math": math, "gcd": gcd, "lcm": lcm}
import io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(src, "<model>", "exec"), ns)
ans = ns.get("answer", ns.get("result", None))
if ans is None:
    out = buf.getvalue().strip().splitlines()
    ans = out[-1] if out else None
if isinstance(ans, float):
    ans = Fraction(repr(round(ans, 10)))
elif isinstance(ans, (int, Fraction)):
    ans = Fraction(ans)
print("__ANS__", ans)
'''


def extract_code(text):
    blocks = CODE_RE.findall(text or "")
    if blocks:
        return blocks[-1]
    if "```" in (text or ""):  # unterminated block
        return text.split("```", 1)[1].split("\n", 1)[-1]
    return None


def run_code(code, timeout=5):
    if not code:
        return None, "no code"
    try:
        r = subprocess.run([sys.executable, "-I", "-c", RUNNER], input=code, capture_output=True, text=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    m = re.search(r"__ANS__ (.*)", r.stdout)
    if not m or m.group(1).strip() == "None":
        return None, (r.stderr.strip().splitlines() or ["no answer"])[-1][:200]
    return parse_number(m.group(1)), None


def run_codes(codes, workers=8):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(run_code, codes))


# ---------- prompts ----------

P_DIRECT = ("Розв'яжи задачу з математики для 5 класу. Не пиши розв'язання, напиши лише відповідь "
            "у форматі «Відповідь: <число>».\n\nЗадача: {q}")
P_COT = ("Розв'яжи задачу з математики для 5 класу. Міркуй крок за кроком і виконуй обчислення дуже уважно. "
         "Наприкінці напиши відповідь у форматі «Відповідь: <число>» (лише число, без одиниць; десятковий дріб "
         "через крапку, звичайний дріб як a/b).\n\nЗадача: {q}")
P_PLAN = ("Розв'яжи задачу з математики для 5 класу. Спочатку коротко склади план: що відомо, що треба знайти "
          "і які дії виконати. Потім виконай план, записуючи кожне обчислення окремо, і перевір результат. "
          "Наприкінці напиши «Відповідь: <число>» (лише число, без одиниць).\n\nЗадача: {q}")
P_POT = ("Розв'яжи задачу з математики для 5 класу, написавши коротку програму на Python. Спочатку в коментарях "
         "поясни, що треба обчислити, потім обчисли. Для звичайних і десяткових дробів використовуй "
         "Fraction (з fractions), наприклад Fraction('2.5'). Остаточну відповідь (одне число) запиши у змінну "
         "answer. Дай лише один блок коду ```python ... ```.\n\nЗадача: {q}")
P_POT2 = ("Розв'яжи задачу з математики для 5 класу, написавши коротку програму на Python. Спочатку в коментарі "
          "запиши, що саме питають (яке число треба знайти). Потім обчисли його. Для цілих чисел використовуй "
          "звичайні int та операції +, -, *, // (неповна частка), % (остача); для дробів і десяткових чисел — "
          "Fraction, наприклад Fraction('2.5') або Fraction(3, 4). Доступні функції gcd(a, b) і lcm(a, b). "
          "Не округлюй результат, якщо цього не вимагає задача. Остаточну відповідь (одне число) запиши у змінну "
          "answer. Дай лише один блок коду ```python ... ```.\n\nЗадача: {q}")
P_FEWSHOT_HEAD = "Ось приклади задач з відповідями.\n\n"


def fewshot_block(rows):
    parts = []
    for r in rows:
        steps = json.loads(r["steps"]) if r.get("steps") else []
        mid = f"Проміжні результати: {', '.join(map(str, steps))}.\n" if steps else ""
        parts.append(f"Задача: {r['statement']}\n{mid}Відповідь: {r['answer']}")
    return P_FEWSHOT_HEAD + "\n\n".join(parts) + "\n\n"


def pick_shots(pool, row, k, seed=0):
    same = pool[(pool["skill"] == row["skill"]) & (pool["id"] != row["id"])]
    if len(same) == 0 or k == 0:
        return []
    return same.sample(min(k, len(same)), random_state=(hash(row["id"]) + seed) % 2 ** 31).to_dict("records")


def build_prompt(strategy, row, pool=None, k=0, demos=None):
    q = row["statement"]
    base = {"direct": P_DIRECT, "cot": P_COT, "plan": P_PLAN, "pot": P_POT, "pot2": P_POT2}[strategy]
    pre = ""
    if demos is not None:  # full worked demos (e.g. teacher solutions): list of (question, solution)
        pre = "Ось приклади розв'язаних задач.\n\n" + "\n\n".join(f"Задача: {a}\n{b}" for a, b in demos) + "\n\n"
        pre += "Тепер розв'яжи нову задачу так само.\n\n"
    elif k and pool is not None:
        pre = fewshot_block(pick_shots(pool, row, k))
    return pre + base.format(q=q)


# ---------- scoring ----------

def score(df, pred_col="pred"):
    df = df.copy()
    df["correct"] = df[pred_col].astype(str) == df["answer"].astype(str)
    per = df.groupby("skill")["correct"].mean().round(4).to_dict()
    return float(df["correct"].mean()), per


def majority(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return Counter(vals).most_common(1)[0][0]
