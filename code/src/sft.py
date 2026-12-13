# ==== sft.py: LoRA SFT of Gemma-3-4B / MamayLM with Unsloth on (prompt, response) pairs ====
# CONFIG = {"model": "mamay", "data_b64": <gzip+base64 JSON list of {"prompt", "response"}>, "epochs": 2,
#           "lr": 2e-4, "r": 16, "alpha": 16, "bs": 8, "ga": 2, "max_len": 1536, "merge": true}
import base64
import gzip
import time

MODELS = {"gemma": "unsloth/gemma-3-4b-it", "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0"}
OUT = Path("/kaggle/working/out")


def main(cfg):
    from unsloth import FastModel
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    import torch

    t0 = time.time()
    pairs = json.loads(gzip.decompress(base64.b64decode(cfg["data_b64"])).decode())
    print("pairs", len(pairs), flush=True)
    model, tok = FastModel.from_pretrained(MODELS[cfg["model"]], max_seq_length=cfg.get("max_len", 1536),
                                           load_in_4bit=cfg.get("load_in_4bit", True), full_finetuning=False)
    model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                     finetune_attention_modules=True, finetune_mlp_modules=True,
                                     r=cfg.get("r", 16), lora_alpha=cfg.get("alpha", 16), lora_dropout=0,
                                     bias="none", random_state=SEED)
    tok = get_chat_template(tok, "gemma-3")
    texts = [tok.apply_chat_template([{"role": "user", "content": p["prompt"]},
                                      {"role": "assistant", "content": p["response"]}],
                                     tokenize=False).removeprefix("<bos>") for p in pairs]
    print(texts[0], flush=True)
    ds = Dataset.from_dict({"text": texts}).shuffle(seed=SEED)
    args = SFTConfig(dataset_text_field="text", per_device_train_batch_size=cfg.get("bs", 8),
                     gradient_accumulation_steps=cfg.get("ga", 2), num_train_epochs=cfg.get("epochs", 2),
                     learning_rate=cfg.get("lr", 2e-4), warmup_ratio=0.05, lr_scheduler_type="cosine",
                     logging_steps=10, optim="adamw_8bit", weight_decay=0.01, seed=SEED, output_dir="/tmp/ckpt",
                     report_to="none", save_strategy="no", max_length=cfg.get("max_len", 1536),
                     fp16=not torch.cuda.is_bf16_supported(), bf16=torch.cuda.is_bf16_supported())
    trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds, args=args)
    trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n",
                                      response_part="<start_of_turn>model\n")
    stats = trainer.train()
    print("train", stats, f"{time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUT / "adapter"))
    tok.save_pretrained(str(OUT / "adapter"))
    json.dump({"cfg": {k: v for k, v in cfg.items() if k != "data_b64"}, "n_pairs": len(pairs),
               "log": trainer.state.log_history, "seconds": round(time.time() - t0)},
              open(OUT / "train_log.json", "w"), indent=1)
    # quick sanity check: the fine-tuned model must still produce text in float16
    FastModel.for_inference(model)
    msg = tok.apply_chat_template([{"role": "user", "content": pairs[0]["prompt"]}], tokenize=False,
                                  add_generation_prompt=True)
    ids = tok(text=[msg], return_tensors="pt").to("cuda")
    print("SAMPLE:", tok.batch_decode(model.generate(**ids, max_new_tokens=200, do_sample=False))[0][-600:],
          flush=True)
    if cfg.get("merge", True):
        model.save_pretrained_merged(str(OUT / "merged"), tok, save_method="merged_16bit")
        print("merged saved", flush=True)


if __name__ == "__main__":
    main(CONFIG)  # noqa: F821
