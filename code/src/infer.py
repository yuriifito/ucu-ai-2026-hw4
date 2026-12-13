# ==== infer.py: run prompting experiments with vLLM; config comes from CONFIG (set by kaggle/push.py) ====
# CONFIG = {"experiments": [{"name", "model", "strategy", "split": "val"|"test"|"both", "n": 1, "temperature": 0,
#            "max_tokens": 768, "k": 0, "demos": None|path, "lora": None|path, "vote_with": [...]}], "limit": None}
import gc
import time

MODELS = {
    "gemma": "unsloth/gemma-3-4b-it",  # ungated copy of google/gemma-3-4b-it (same weights)
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-4b": "Qwen/Qwen3-4B",
}
OUT = Path(os.environ.get("HW4_OUT", "/kaggle/working/out"))


def find_input(p):
    """'input:<kernel-slug>/<sub/dir>' -> the attached kernel output folder under /kaggle/input."""
    if not str(p).startswith("input:"):
        return p
    kernel, _, sub = p[6:].partition("/")
    for c in sorted(Path("/kaggle/input").glob(f"**/{sub}")):
        if kernel in str(c):
            return str(c)
    raise FileNotFoundError(f"{p}: " + str([str(x) for x in Path("/kaggle/input").glob("*/*")]))


def allow_gemma_fp16():
    """vLLM refuses float16 for gemma3 ('numerical instability'); T4 has no bf16 and fp32 attention kernels
    do not fit its shared memory. Patch the check out on disk (workers re-import vLLM) and verify outputs."""
    import importlib.util
    root = Path(importlib.util.find_spec("vllm").origin).parent
    for f in root.rglob("*.py"):
        t = f.read_text(errors="ignore")
        if "Numerical instability" in t and '"gemma3' in t:
            f.write_text(t.replace('"gemma3":', '"gemma3_fp16_blocked":').replace('"gemma3_text":', '"gemma3_text_fp16_blocked":'))
            print("patched", f, flush=True)


def patch_triton_fp32():
    """Triton unified attention in fp32 with Gemma's head size 256 needs ~80 KB of shared memory; a T4 has 64 KB.
    Clamp the KV tile to 16 and use one pipeline stage for fp32 on pre-Ampere GPUs (patched on disk)."""
    import importlib.util
    f = Path(importlib.util.find_spec("vllm").origin).parent / "v1/attention/ops/triton_unified_attention.py"
    t = f.read_text()
    anchor = "    launch_kwargs: dict[str, int] = {}\n"
    if "T4_FP32_PATCH" in t or anchor not in t:
        print("triton patch:", "already" if "T4_FP32_PATCH" in t else "anchor not found", flush=True)
        return
    fix = ("    if q.element_size() == 4 and torch.cuda.get_device_capability()[0] < 8:  # T4_FP32_PATCH\n"
           "        TILE_SIZE_PREFILL = min(TILE_SIZE_PREFILL, 16)\n"
           "        TILE_SIZE_DECODE = min(TILE_SIZE_DECODE, 16)\n"
           "        launch_num_stages = 1\n")
    f.write_text(t.replace(anchor, fix + anchor))
    print("patched", f, flush=True)


def make_llm(model, cfg):
    import torch
    path = find_input(MODELS.get(model, model))
    if cfg.get("engine") == "hf":
        return HFEngine(path, cfg)
    if cfg.get("force_fp16"):
        allow_gemma_fp16()
    from vllm import LLM
    ngpu = torch.cuda.device_count()
    is_gemma = "qwen" not in path.lower()
    dtype = cfg.get("dtype") or ("float16" if cfg.get("force_fp16") or not is_gemma else "float32")
    kw = dict(model=path, dtype=dtype, tensor_parallel_size=cfg.get("tp", ngpu), seed=SEED,
              max_model_len=cfg.get("max_model_len", 4096), gpu_memory_utilization=cfg.get("gpu_mem", 0.90),
              enforce_eager=cfg.get("eager", False), trust_remote_code=True)
    if is_gemma:
        kw["limit_mm_per_prompt"] = {"image": 0}
    if cfg.get("lora"):
        kw.update(enable_lora=True, max_lora_rank=cfg.get("lora_rank", 64))
    backend = cfg.get("attn")
    if dtype == "float32" and backend in (None, "TRITON_ATTN"):
        patch_triton_fp32()
    if backend:
        os.environ["VLLM_ATTENTION_BACKEND"] = backend
        kw["attention_config"] = {"backend": backend}
    print("LLM", kw, flush=True)
    try:
        return LLM(**kw)
    except TypeError as ex:  # older/newer vLLM without attention_config: the env variable is used instead
        print("retry without attention_config:", ex, flush=True)
        kw.pop("attention_config", None)
        return LLM(**kw)


class HFEngine:
    """Fallback when vLLM fails: plain transformers, fp32 weights split over both GPUs, batched generation."""

    def __init__(self, path, cfg):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        n = torch.cuda.device_count()
        self.model = AutoModelForImageTextToText.from_pretrained(
            path, torch_dtype=getattr(torch, cfg.get("dtype") or "float32"), device_map="auto",
            max_memory={i: cfg.get("hf_mem", "9GiB") for i in range(n)})
        if cfg.get("lora"):  # LoRA adapter from an SFT run, merged into the fp32 weights
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, find_input(cfg["lora"])).merge_and_unload()
            print("merged adapter", cfg["lora"], flush=True)
        self.model.eval()
        self.bs = cfg.get("hf_bs", 16)

    def generate(self, prompts, n, temperature, top_p, max_tokens):
        import torch
        texts = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
                 for p in prompts]
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        out, ntok = [None] * len(texts), 0
        for b in range(0, len(order), self.bs):
            idx = order[b:b + self.bs]
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(0)
            with torch.no_grad():
                g = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                        temperature=temperature or None, top_p=top_p, num_return_sequences=n,
                                        pad_token_id=self.tok.pad_token_id)
            g = g[:, enc["input_ids"].shape[1]:]
            dec = self.tok.batch_decode(g, skip_special_tokens=True)
            ntok += int((g != self.tok.pad_token_id).sum())
            for j, i in enumerate(idx):
                out[i] = dec[j * n:(j + 1) * n]
            print(f"hf batch {b // self.bs + 1}/{-(-len(order) // self.bs)}", flush=True)
        return out, ntok


def chat(llm, prompts, sp, lora=None, thinking=None):
    if isinstance(llm, HFEngine):  # an adapter is already merged into its weights
        return llm.generate(prompts, sp.n, sp.temperature, sp.top_p, sp.max_tokens)
    msgs = [[{"role": "user", "content": p}] for p in prompts]
    kw = {}
    if thinking is not None:
        kw["chat_template_kwargs"] = {"enable_thinking": thinking}
    if lora:
        from vllm.lora.request import LoRARequest
        kw["lora_request"] = LoRARequest("adapter", 1, find_input(lora))
    outs = llm.chat(msgs, sp, use_tqdm=False, **kw)
    return [[c.text for c in o.outputs] for o in outs], sum(len(c.token_ids) for o in outs for c in o.outputs)


def answers_from(texts, strategy, statement):
    """One value per sampled completion. PoT: execute the code; fall back to a 'Відповідь:' line if any."""
    if strategy.startswith("pot"):
        res = run_codes([extract_code(t) for t in texts])
        vals = []
        for t, (v, err) in zip(texts, res):
            vals.append(fmt_value(v, statement) if v is not None else None)
        return vals
    return [canon(t, statement) for t in texts]


def run_experiment(llm, exp, pool, data):
    from vllm import SamplingParams
    strategy = exp["strategy"]
    demos = None
    if exp.get("demos"):
        demos = json.load(open(exp["demos"]))
    prompts = []
    for r in data.to_dict("records"):
        d = None
        if demos is not None:  # same-skill worked demos
            d = [(x["q"], x["sol"]) for x in demos.get(r["skill"], [])][: exp.get("k", 2)]
        prompts.append(build_prompt(strategy, r, pool, exp.get("k", 0), demos=d))
    n = exp.get("n", 1)
    sp = SamplingParams(n=n, temperature=exp.get("temperature", 0.0), top_p=exp.get("top_p", 1.0),
                        max_tokens=exp.get("max_tokens", 768), seed=SEED)
    t0 = time.time()
    texts, ntok = chat(llm, prompts, sp, exp.get("lora"), exp.get("thinking"))
    dt = time.time() - t0
    rows = []
    for r, ts in zip(data.to_dict("records"), texts):
        vals = answers_from(ts, strategy, r["statement"])
        pred = majority(vals)
        rows.append({"id": r["id"], "skill": r["skill"], "answer": r.get("answer", ""), "pred": pred,
                     "votes": json.dumps(vals, ensure_ascii=False), "raw": ts[0], "prompt": None,
                     **({"raws": json.dumps(ts, ensure_ascii=False)} if exp.get("save_all") else {})})
    df = pd.DataFrame(rows)
    df.loc[:2, "prompt"] = prompts[:3]
    return df, dt, ntok


def main(cfg):
    train, test = load_data()
    pool, val = split_train(train)
    if cfg.get("limit"):
        val = val.groupby("skill").head(cfg["limit"]).reset_index(drop=True)
        test = test.head(cfg["limit"] * 10)
    if cfg.get("skills"):  # run only a subset of skills (for per-skill routing)
        val = val[val.skill.isin(cfg["skills"])].reset_index(drop=True)
        test = test[test.skill.isin(cfg["skills"])].reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    by_model = {}
    for e in cfg["experiments"]:
        by_model.setdefault((e["model"], e.get("lora"), e.get("dtype"), e.get("attn"), e.get("engine"),
                                e.get("force_fp16")), []).append(e)
    groups = list(by_model.items())
    only = os.environ.get("HW4_GROUP")
    if only is None and len(groups) > 1:
        for i in range(len(groups)):
            subprocess.run([sys.executable, sys.argv[0]], env={**os.environ, "HW4_GROUP": str(i)})
        return
    summary = []
    for (model, lora, *_), exps in (groups if only is None else [groups[int(only)]]):
        t0 = time.time()
        llm = make_llm(model, {**cfg, **exps[0], "lora": lora})
        print(f"loaded {model} in {time.time() - t0:.0f}s", flush=True)
        for e in exps:
            for split in (["val", "test"] if e.get("split") == "both" else [e.get("split", "val")]):
                data = {"val": val, "test": test, "pool": pool}.get(split)
                if split == "synth":  # synthetic problems passed in the config (src/synth.py)
                    data = pd.DataFrame(cfg["synth"]).astype(str)
                if split == "pool" and cfg.get("limit"):
                    data = pool.groupby("skill").head(cfg["limit"]).reset_index(drop=True)
                df, dt, ntok = run_experiment(llm, e, pool, data)
                d = OUT / e["name"]
                d.mkdir(parents=True, exist_ok=True)
                df.to_csv(d / f"preds_{split}.csv", index=False)
                m = {"name": e["name"], "split": split, "exp": e, "seconds": round(dt), "gen_tokens": ntok,
                     "n_rows": len(df), "no_answer": int(df["pred"].isna().sum())}
                if split in ("val", "pool", "synth"):
                    acc, per = score(df)
                    m.update(acc=round(acc, 4), per_skill=per)
                else:
                    sub = test[["id"]].merge(df[["id", "pred"]], on="id", how="left")
                    sub["answer"] = sub["pred"].fillna("0")
                    sub[["id", "answer"]].to_csv(d / "submission.csv", index=False)
                json.dump(m, open(d / f"metrics_{split}.json", "w"), ensure_ascii=False, indent=1)
                summary.append(m)
                print(f"RESULT {e['name']} {split} acc={m.get('acc')} no_answer={m['no_answer']} "
                      f"time={dt:.0f}s tokens={ntok}", flush=True)
        del llm
        gc.collect()
        try:
            import torch
            from vllm.distributed.parallel_state import destroy_model_parallel, destroy_distributed_environment
            destroy_model_parallel()
            destroy_distributed_environment()
            torch.cuda.empty_cache()
        except Exception as ex:  # noqa
            print("cleanup:", ex)
    json.dump(summary, open(OUT / f"summary{only or ''}.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(CONFIG)  # noqa: F821  (CONFIG is prepended by kaggle/push.py)
