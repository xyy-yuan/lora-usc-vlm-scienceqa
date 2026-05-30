"""Self-contained QLoRA fine-tuning for Qwen2.5-VL on ScienceQA SFT data.

This is the SECONDARY training path. The RECOMMENDED path is LLaMA-Factory
(see configs/llamafactory_lora.yaml + 程序运行说明.md), which is more robust for
multimodal LoRA. Use this script if you prefer a dependency-light local trainer.

Design notes:
  * Uses per_device_train_batch_size=1 + gradient accumulation (multimodal batch
    collation with mixed image/no-image samples is fragile; bs=1 keeps it correct).
  * QLoRA (4-bit) by default so it fits a single 48GB 4090.
  * Labels mask the prompt tokens; only the assistant answer contributes to loss.

Usage:
  python src/train_lora.py --config configs/lora.yaml
  python src/train_lora.py --config configs/lora.yaml --limit 64   # quick sanity run
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

from utils import cfg_get, ensure_dir, load_config, read_jsonl, save_json, set_seed


def build_dataset(path: str, limit: int = 0) -> List[Dict]:
    rows = read_jsonl(path)
    return rows[:limit] if limit else rows


class Collator:
    """Builds model inputs + masked labels for ONE example per step (bs=1)."""

    def __init__(self, processor, max_len: int):
        self.processor = processor
        self.max_len = max_len

    def __call__(self, features: List[Dict]):
        from qwen_vl_utils import process_vision_info

        assert len(features) == 1, "This trainer expects per_device_batch_size=1."
        ex = features[0]
        user_text = ex["messages"][0]["content"]
        asst_text = ex["messages"][1]["content"]
        img = ex.get("image")

        user_content = []
        if img and os.path.exists(img):
            user_content.append({"type": "image", "image": img})
        user_content.append({"type": "text", "text": user_text})

        prompt_msgs = [{"role": "user", "content": user_content}]
        full_msgs = prompt_msgs + [
            {"role": "assistant", "content": [{"type": "text", "text": asst_text}]}]

        prompt_text = self.processor.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_text = self.processor.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False)

        image_inputs, video_inputs = process_vision_info(full_msgs)
        full = self.processor(text=[full_text], images=image_inputs,
                              videos=video_inputs, return_tensors="pt",
                              truncation=True, max_length=self.max_len)
        prompt = self.processor(text=[prompt_text], images=image_inputs,
                                videos=video_inputs, return_tensors="pt",
                                truncation=True, max_length=self.max_len)

        labels = full["input_ids"].clone()
        plen = prompt["input_ids"].shape[1]
        labels[:, :plen] = -100                      # mask the prompt
        if "attention_mask" in full:
            labels[full["attention_mask"] == 0] = -100
        full["labels"] = labels
        return full


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/lora.yaml")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoProcessor, BitsAndBytesConfig, Trainer,
                              TrainingArguments)
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration as VLModel
    except Exception:
        from transformers import AutoModelForVision2Seq as VLModel

    cfg = load_config(args.config)
    set_seed(int(cfg_get(cfg, "seed", 2026)))
    base_model = cfg_get(cfg, "base_model")
    adapter_out = ensure_dir(cfg_get(cfg, "adapter_out", "outputs/lora_qwen25vl_scienceqa"))
    tcfg = cfg.get("train", {})
    dtype = torch.bfloat16 if tcfg.get("dtype", "bfloat16") == "bfloat16" else torch.float16

    quant = None
    if tcfg.get("load_in_4bit", True):
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
                                   bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")

    model = VLModel.from_pretrained(base_model, torch_dtype=dtype,
                                    quantization_config=quant, device_map="auto")
    if quant is not None:
        model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False

    lcfg = cfg.get("lora", {})
    model = get_peft_model(model, LoraConfig(
        r=int(lcfg.get("r", 8)), lora_alpha=int(lcfg.get("alpha", 16)),
        lora_dropout=float(lcfg.get("dropout", 0.05)),
        target_modules=lcfg.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
        task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    processor = AutoProcessor.from_pretrained(base_model)
    processor.tokenizer.padding_side = "right"

    train_rows = build_dataset(cfg_get(cfg, "sft_data.train", "data/processed/sft_train.jsonl"), args.limit)
    if not train_rows:
        raise SystemExit("No SFT train data; run build_sft_data.py first.")

    targs = TrainingArguments(
        output_dir=adapter_out,
        per_device_train_batch_size=int(tcfg.get("per_device_batch_size", 1)),
        gradient_accumulation_steps=int(tcfg.get("grad_accum", 16)),
        num_train_epochs=float(tcfg.get("epochs", 1)),
        learning_rate=float(tcfg.get("learning_rate", 1e-4)),
        warmup_ratio=float(tcfg.get("warmup_ratio", 0.03)),
        logging_steps=int(tcfg.get("logging_steps", 10)),
        save_steps=int(tcfg.get("save_steps", 200)),
        bf16=(dtype == torch.bfloat16), fp16=(dtype == torch.float16),
        gradient_checkpointing=True, report_to=[], remove_unused_columns=False)

    trainer = Trainer(model=model, args=targs, train_dataset=train_rows,
                      data_collator=Collator(processor, int(tcfg.get("max_seq_len", 1024))))
    trainer.train()

    trainer.save_model(adapter_out)
    processor.save_pretrained(adapter_out)

    log_dir = ensure_dir("results/training")
    with open(os.path.join(log_dir, "lora_train_log.jsonl"), "w", encoding="utf-8") as f:
        for rec in trainer.state.log_history:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    save_json(os.path.join(log_dir, "lora_eval_metrics.json"),
              {"final_log": trainer.state.log_history[-1] if trainer.state.log_history else {},
               "n_train": len(train_rows), "adapter_out": adapter_out})
    print(f"[lora] adapter saved to {adapter_out}")


if __name__ == "__main__":
    main()
