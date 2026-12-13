"""Run hw4 jobs on Kaggle GPUs (2x T4) and fetch their outputs.

    python kaggle/push.py push <run> <task> <config.json | inline JSON> [--cpu] [--src owner/kernel ...]
        (waits and retries while both GPU session slots are busy)
        task: a file in src/ (infer, teacher, sft); the job is src/common.py + src/<task>.py with CONFIG set
    python kaggle/push.py status <run> [<run> ...]
    python kaggle/push.py wait <run> [<run> ...]    # block until every run is complete or failed
    python kaggle/push.py pull <run>                # outputs -> runs/<run>/, log -> runs/<run>/log.txt
    python kaggle/push.py list                      # all hw4 kernels with status

Kernels are private, named hw4-<run>, with the competition data attached and internet on (pip, Hugging Face).
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # this worktree: src/, kaggle/pushed/
_common = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                         capture_output=True, text=True).stdout.strip()
MAIN = Path(_common).parent if _common else ROOT  # main worktree: runs/ shared by all worktrees
COMP = "ukrainian-school-math-slm-hw4-ucu-ai-2026"
KAGGLE = ["kaggle"] if shutil.which("kaggle") else ["uvx", "--with", "six", "kaggle"]
USER = "yuriifito"

BOOT = '''import json, os, subprocess, sys, time
t0 = time.time()
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True)
PIP = {pip!r}
if PIP:
    subprocess.run("pip install -q uv", shell=True)
    r = subprocess.run("uv pip install --system -q " + PIP, shell=True)
    print("pip exit", r.returncode, "in", round(time.time() - t0), "s", flush=True)
POST = {post!r}
if POST:
    subprocess.run(POST, shell=True)
subprocess.run("pip list 2>/dev/null | grep -iE '^(vllm|torch|transformers|unsloth|trl|peft) '", shell=True)
os.makedirs("/kaggle/working/out", exist_ok=True)
open("/kaggle/working/job.py", "w").write({job!r})
r = subprocess.run([sys.executable, "-u", "/kaggle/working/job.py"], cwd="/kaggle/working")
print("job exit", r.returncode, "total", round(time.time() - t0), "s", flush=True)
'''
DEFAULT_PIP = {"infer": "vllm", "teacher": "vllm", "sft": "unsloth"}


def slug(run):
    return "hw4-" + re.sub(r"[^a-z0-9]+", "-", run.lower()).strip("-")


def kaggle(*args, check=True):
    r = subprocess.run(KAGGLE + list(args), capture_output=True, text=True)
    if check and r.returncode:
        sys.exit(r.stdout + r.stderr)
    return (r.stdout + r.stderr).strip()


def build(run, task, cfg, out_dir, gpu=True, sources=()):
    job = (ROOT / "src" / "common.py").read_text() + "\n\nCONFIG = json.loads(" + repr(json.dumps(cfg, ensure_ascii=False)) + ")" \
        + "\n\n" + (ROOT / "src" / f"{task}.py").read_text()
    name = slug(run)
    code = BOOT.format(pip=cfg.get("pip", DEFAULT_PIP.get(task, "")), post=cfg.get("post", ""), job=job)
    (out_dir / f"{name}.py").write_text(code)
    (out_dir / f"{name}.job.py").write_text(job)  # kept locally for the record
    meta = {"id": f"{USER}/{name}", "title": name, "code_file": f"{name}.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": True,
            "competition_sources": [COMP], "dataset_sources": list(cfg.get("datasets", [])),
            "kernel_sources": list(sources) + list(cfg.get("kernels", [])), "model_sources": []}
    (out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    return meta


def status(run):
    out = kaggle("kernels", "status", f"{USER}/{slug(run)}", check=False)
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)', out)
    return (m.group(1) if m else out).upper()


def pull(run):
    out = MAIN / "runs" / run
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    print(kaggle("kernels", "output", f"{USER}/{slug(run)}", "-p", str(out), check=False)[-500:])
    for log in out.glob("*.log"):  # Kaggle's log is JSON lines of {stream_name, time, data}
        try:
            parts = json.loads(log.read_text())
            (out / "log.txt").write_text("".join(p.get("data", "") for p in parts))
        except Exception:  # noqa
            shutil.copy(log, out / "log.txt")
    print("->", out)
    return out


def main():
    a = sys.argv[1:]
    if not a:
        sys.exit(__doc__)
    act = a[0]
    if act == "push":
        run, task, cfg = a[1], a[2], a[3]
        cfg = json.loads(Path(cfg).read_text() if cfg.endswith(".json") else cfg)
        gpu = "--cpu" not in a
        sources = [a[i + 1] for i, x in enumerate(a) if x == "--src"]
        keep = ROOT / "kaggle" / "pushed" / run
        shutil.rmtree(keep, ignore_errors=True)
        keep.mkdir(parents=True)
        build(run, task, cfg, keep, gpu, sources)
        cmd = ["kernels", "push", "-p", str(keep)] + (["--accelerator", "NvidiaTeslaT4"] if gpu else [])
        while True:  # Kaggle allows 2 GPU sessions at a time: wait for a free slot
            out = kaggle(*cmd, check=False)
            print(time.strftime("%H:%M:%S"), out, flush=True)
            if "Maximum batch GPU session count" not in out:
                break
            time.sleep(120)
    elif act == "status":
        for run in a[1:]:
            print(run, status(run))
    elif act == "wait":
        runs, t0 = a[1:], time.time()
        while True:
            st = {r: status(r) for r in runs}
            print(time.strftime("%H:%M:%S"), st, flush=True)
            if all(s in ("COMPLETE", "ERROR", "CANCELACKNOWLEDGED", "CANCELREQUESTED") for s in st.values()):
                break
            time.sleep(60)
        print(f"done after {(time.time() - t0) / 60:.0f} min")
    elif act == "pull":
        for run in a[1:]:
            pull(run)
    elif act == "list":
        print(kaggle("kernels", "list", "--mine", "-s", "hw4-", "--page-size", "100"))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
