# HW4 experiment log

Validation: fixed split of train.csv, 30% of every skill (seed 2026) = 457 rows; the other 1069 rows ("pool")
are used for few-shot examples and as teacher/SFT data. All accuracies below are on these 457 rows unless noted.

## Infrastructure findings (2026-12-11 night)

| attempt | result |
|---|---|
| vLLM 0.35, Gemma-3 float32, tensor parallel over 2×T4, Triton attention | fails: kernel needs 80 KB shared memory, T4 has 64 KB (head size 256 in fp32) |
| same with FLEX_ATTENTION | fails the same way (inductor flex kernel, 84 KB) |
| same with Triton tiles clamped to 16 and 1 stage (patched) | still 80 KB, fails |
| vLLM float16 | refused by vLLM for gemma3 ("numerical instability"); with the check patched out the output is garbage (" our our our ..."): fp16 overflow, as the task warns |
| transformers, float32, weights split over 2×T4 (device_map, 9 GiB per GPU), batch 16-32 | works; Gemma CoT 81.0% on a 58-row smoke sample (reference 81.1%); ~1 min per batch |
| vLLM, Qwen3-8B float16 (teacher) | works, fast: 58 rows in 38 s, 98.3% CoT on the smoke sample |

Kaggle allows 2 GPU sessions at a time; `push.py` waits for a free slot.

## Experiments

(see results.md for the generated table)

### Baselines, prompting (457 val rows, transformers fp32, greedy)

| experiment | Gemma-3-4B | MamayLM-4B |
|---|---|---|
| direct (answer only) | 68.9 | 72.0 |
| CoT zero-shot | 80.3 | 84.5 |
| CoT + 3 same-skill train examples (statement, intermediate steps, answer) | 81.4 | 82.7 |
| plan-then-solve | **88.6** | OOM at batch 32 (not rerun) |
| PoT v1 (Python, Fraction everywhere) | 84.7* | 84.3* |
| PoT v2 (int for integers, Fraction for fractions, gcd/lcm available) | | 86.2* |
| PoT v2, CoT answer when the code gives none | | 88.6 |

\* after re-executing the generated code with the fixed runner (`compare.py --rerun`): models write the Python 2
`from fractions import gcd`, which fails in Python 3; the runner now provides `fractions.gcd/lcm`. Re-execution
changes no generation, only the tool environment.

Reference (organizers, test set): Gemma 81.1, MamayLM 84.3 — our CoT numbers match (80.3 / 84.5).

Observations:
- PoT and CoT fail on different skills; per-row oracle of MamayLM CoT vs PoT v1 is 95.0%.
- PoT is perfect on multi-digit arithmetic and decimals (N-ADD/SUB/MUL-MULTI, D-ADD, D-SUB: 100%), where CoT
  is 50-72%; CoT is better on F-MIXED, F-REDUCE, N-ROUND, N-DIVTEST, P-PCT.
- PoT v1 errors: the prompt pushed Fraction everywhere, so the model took `.numerator` of an auto-reduced
  fraction (F-REDUCE), checked `.denominator % 9` (N-DIVTEST), called `Fraction.quantize` (N-ROUND).
- CoT errors: wrong carries in long addition/subtraction; answering a different quantity than asked
  (F-MIXED: whole mixed number or decimal 7.25 instead of the fractional part 1/4; F-REDUCE: the reduced
  fraction instead of the numerator/denominator or the GCD); rounding down instead of up (N-ROUND).
- Few-shot with train examples did not help: the examples have only intermediate values, not worked solutions.
- Self-consistency (5 samples) ran out of GPU memory with the fp32 transformers engine at batch 12×5.

### Teacher (Qwen3-8B, non-thinking, vLLM fp16) — reference only, never used for test answers

| | val |
|---|---|
| CoT | 98.9 |
| PoT v1 | 94.7 |

SFT data: teacher completions on the 1069 pool rows (4 samples, T=0.7) and on 1740 synthetic problems from our own
generators (`src/synth.py`, 60 per skill, 2 samples), kept only if the final answer equals the known answer:
CoT 2133 (pool, ≤2 per problem) + 1727 (synthetic) = 3860 pairs; PoT 2055 + 1689 = 3744 pairs.

### SFT

| run | data | setup | time |
|---|---|---|---|
| sft-mamay-cot | 3860 CoT pairs | Unsloth, 4-bit base, LoRA r=16 α=16 on attention+MLP of the language model, lr 2e-4 cosine, 2 epochs, eff. batch 16, loss on responses only | 2 h 6 min on T4, final loss ~0.09 |
| sft-gemma-cot | same 3860 CoT pairs | same setup, base `unsloth/gemma-3-4b-it` | ~2 h on T4 |

Evaluation (adapter merged into fp32 base with peft, transformers, greedy, same CoT prompt as training):

| model | val acc | no answer | val time | test time |
|---|---|---|---|---|
| MamayLM + LoRA (CoT) | **96.06** (+11.6 over base CoT, +7.4 over best prompt) | 0 | 1544 s | 9489 s |

- Peft needs torchao ≥0.16 and Kaggle has 0.10 → uninstall torchao after installing peft (first eval crashed).
- Remaining errors (18/457): N-DIV-MULTI 7 (long division, 59% on this skill), AVG 3 (addition slips: 18+16+23+11 summed
  as 70 instead of 68), N-LCM 2 (took common instead of all prime factors),
  N-ROUND 2 (rounded to thousands instead of hundreds), N-GCD 1, D-ADD 1, D-SUB 1, G-VOL 1.

### Per-skill routing (SFT CoT + base PoT2)

`route.py`: take the SFT answer, but for skills where MamayLM PoT2 (base model, code executed) is better on val use
the PoT2 answer. Skills chosen on val: AVG, D-SUB, G-VOL, N-DIV-MULTI, N-GCD, N-LCM (732 of 3561 test rows).

| router | val acc |
|---|---|
| skills picked on the full val (optimistic, selection = evaluation) | 99.34 |
| 2-fold CV over val (pick on one half, score on other, 200 repeats) | **98.17** |
| fixed rule, only N-DIV-MULTI → PoT2 | 97.59 |
| fixed rule, N-DIV-MULTI + AVG → PoT2 | 98.25 |

Test PoT2 for those 6 skills: kernel `route-mamay-pot2` (config `skills` filter in infer.py).

Fresh PoT2 run (fixed runner) on the 6 routed skills: val 100% on those skills (85 s), test 732 rows in 629 s.
Routed submission `runs/routed/sft-cot+pot2/submission.csv`: 3561 rows, differs from pure SFT in 70 test answers;
val 99.34 with the fresh run (optimistic), 2-fold CV 98.29.

### Gemma + LoRA (same CoT data)

| model | val acc | val time |
|---|---|---|
| Gemma-3-4B-IT + LoRA (CoT) | **97.81** (+17.5 over base CoT 80.3) | 1437 s |

- Base Gemma was weaker than base MamayLM on CoT (80.3 vs 84.5), but after the same SFT it is stronger (97.8 vs 96.1).
- Errors 10/457: N-ROUND 3, one each in D-MUL10, N-ADD-MULTI, N-DIVREM, D-SUB, F-MIXED, D-ADD, N-DIV-MULTI.
  Long division is mostly fixed (1 error vs 7 for MamayLM+LoRA).
- Routing Gemma-SFT + PoT2 on the 6 skills: 98.25 on val (selection on val); gain is only 2 rows, within noise.
- Test run: kernel `test-sft-gemma-cot` (pushed 12:02, ~3 h).

### Candidate submissions (test), 2026-12-11 evening

| file | val | note |
|---|---|---|
| runs/routed/sft-cot+pot2/submission.csv | 99.34 (skills picked on val), 98.29 CV | MamayLM+LoRA CoT, PoT2 on 6 skills |
| runs/routed/gemma-sft+pot2/submission.csv | 98.25 | Gemma+LoRA CoT, PoT2 on same 6 skills (39 test answers changed) |
| runs/routed/vote3/submission.csv | 98.03 | Gemma+LoRA, on the 6 skills majority of Gemma-SFT / Mamay-SFT / PoT2 (PoT2 on 3-way tie) |
| runs/test-sft-gemma-cot/out/gemma-sft-cot/submission.csv | 97.81 | Gemma+LoRA alone, test 9386 s |
| runs/eval-sft-mamay-cot/out/mamay-sft-cot/submission.csv | 96.06 | MamayLM+LoRA alone |

Mamay+PoT2 and Gemma+PoT2 differ in 102 test answers.
