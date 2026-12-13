# Code: Ukrainian school math with small LLMs (HW4, UCU AI 2026)

Kaggle competition: https://www.kaggle.com/competitions/ukrainian-school-math-slm-hw4-ucu-ai-2026
The report is `../report.md` (published with GitHub Pages).

All GPU work runs as Kaggle script kernels (2×T4). The local machine only builds and pushes kernels,
downloads their outputs, and compares results.

## Setup

```bash
uv venv .venv && uv pip install pandas numpy tabulate          # from the repository root
mkdir -p data && cd data && kaggle competitions download -c ukrainian-school-math-slm-hw4-ucu-ai-2026 && unzip *.zip && cd ..
```

`data/` (competition files) and `runs/` (downloaded kernel outputs) live in the repository root and are not committed.
Kaggle CLI needs an API token (`~/.kaggle/`).

## Layout

- `src/common.py`: data loading, the fixed validation split (30% of every skill, seed 2026: 1069 pool / 457 val),
  prompts, answer parsing and canonical formatting, execution of model-written Python, scoring
- `src/infer.py`: inference experiments (transformers fp32 for Gemma/MamayLM on T4, vLLM for the Qwen3 teacher),
  optional LoRA adapter, writes predictions, metrics and `submission.csv`
- `src/sft.py`: LoRA SFT with Unsloth
- `src/synth.py`: own generators of synthetic problems with answers for all 29 skills
- `kaggle/push.py`: builds a Kaggle kernel from `src/common.py` + task + config, pushes, waits, pulls outputs
- `configs/`: experiment configs (SFT configs embed their training data)
- `make_sft.py`: SFT data from teacher runs (only completions with the correct answer, never validation rows)
- `compare.py`: validation table and per-skill accuracy (`results.md`), voting, error listing
- `vote3.py`: the voting combination used for submission 3
- `route.py`: per-skill combination of two experiments (SFT answer, or model-written code for chosen skills)
- `submissions/`: the five submitted files; `results.md`, `NOTES.md`: results and experiment log
- `hf/`: model card for the published LoRA adapter

## Workflow

```bash
python code/kaggle/push.py push <run> infer code/configs/<cfg>.json   # GPU kernel hw4-<run>
python code/kaggle/push.py wait <run>
python code/kaggle/push.py pull <run>                                  # -> runs/<run>/out/<experiment>/
.venv/bin/python code/compare.py                                       # -> code/results.md
```

A run with `"split": "both"` also writes `runs/<run>/out/<exp>/submission.csv` for the test set.

## Reproducing the final submissions

```bash
P="python code/kaggle/push.py"
$P push base-mamay   infer code/configs/base-mamay.json      # prompting baselines (also base-gemma, mamay2)
$P push teacher-qwen8 infer code/configs/teacher-qwen8.json  # Qwen3-8B solutions for pool + synthetic problems
$P pull teacher-qwen8
python code/make_sft.py code/configs/sft-gemma-cot.json gemma qwen8-cot-pool:2 qwen8-cot-synth:1 epochs=2 merge=false
$P push sft-gemma-cot sft code/configs/sft-gemma-cot.json    # LoRA, ~2 h (same for sft-mamay-cot)
$P push test-sft-gemma-cot infer code/configs/test-sft-gemma-cot.json --src <kaggle-user>/hw4-sft-gemma-cot
$P push eval-sft-mamay-cot infer code/configs/eval-sft-mamay-cot.json --src <kaggle-user>/hw4-sft-mamay-cot
$P push route-mamay-pot2 infer code/configs/route-mamay-pot2.json   # MamayLM writes code for 6 skills
# pull all runs, then:
python code/route.py gemma-sft-cot mamay-pot2-route gemma-sft+pot2 AVG D-SUB G-VOL N-DIV-MULTI N-GCD N-LCM
```

`python code/vote3.py` makes `3_gemma-sft-vote3.csv`: on the same 6 skills the majority of Gemma+LoRA, MamayLM+LoRA and MamayLM code
(code answer when all three differ), Gemma+LoRA elsewhere.
