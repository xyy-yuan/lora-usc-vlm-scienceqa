"""Run a single inference strategy over a split and save raw predictions JSONL.

Backends
  hf    : real Qwen2.5-VL (base or + LoRA adapter). Run this on the GPU server.
  dummy : offline simulator. Produces format-valid outputs WITHOUT a model so the
          whole pipeline (eval / aggregation / plotting / report) can be smoke
          tested on CPU. Dummy outputs are clearly simulated and never used in the
          final report (the report reads CSVs produced by the hf backend).

Run IDs (see EXPERIMENT_PROTOCOL.md):
  text_only_base direct_base caption_base sc_base direct_lora sc_lora
  usc_base usc_lora
  ablations: usc_lora_no_verifier usc_lora_no_trigger usc_lora_no_caption
             usc_lora_no_image usc_lora_no_sc

Usage
  python src/infer_vlm.py --config configs/quick.yaml --run-id direct_base
  python src/infer_vlm.py --config configs/quick.yaml --run-id usc_lora --split valid
  python src/infer_vlm.py --config configs/quick.yaml --run-id direct_base --backend dummy --limit 20
"""
from __future__ import annotations

import argparse
import math
import os
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

from prompts import build_prompt, build_verifier_prompt, parse_answer
from utils import (
    append_jsonl,
    cfg_get,
    ensure_dir,
    load_config,
    option_letters,
    read_jsonl,
    set_seed,
)

# run_id -> behaviour flags
RUN_SPECS: Dict[str, Dict] = {
    "text_only_base": {"model": "base", "strategy": "text_only"},
    "direct_base": {"model": "base", "strategy": "direct"},
    "caption_base": {"model": "base", "strategy": "caption"},
    "sc_base": {"model": "base", "strategy": "sc"},
    "direct_lora": {"model": "lora", "strategy": "direct"},
    "sc_lora": {"model": "lora", "strategy": "sc"},
    "usc_base": {"model": "base", "strategy": "usc"},
    "usc_lora": {"model": "lora", "strategy": "usc"},
    # ablations: full USC on the LoRA model with one component disabled
    "usc_lora_no_verifier": {"model": "lora", "strategy": "usc", "no_verifier": True},
    "usc_lora_no_trigger": {"model": "lora", "strategy": "usc", "always_verify": True},
    "usc_lora_no_caption": {"model": "lora", "strategy": "usc", "no_caption": True},
    "usc_lora_no_image": {"model": "lora", "strategy": "usc", "no_image": True},
    "usc_lora_no_sc": {"model": "lora", "strategy": "usc", "no_sc": True},
}


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
class DummyBackend:
    """Offline simulator. Generates format-valid text without any model.

    To make downstream metrics realistic it simulates a model whose accuracy
    depends on the strategy/model (e.g. LoRA slightly better, text-only worse,
    self-consistency more stable). This is ONLY for code-path validation.
    """

    name = "dummy-sim"

    def __init__(self, model_kind: str, seed: int):
        self.model_kind = model_kind
        self.seed = seed

    def _p_correct(self, strategy: str) -> float:
        base = 0.62 if self.model_kind == "base" else 0.68  # LoRA a touch better
        bump = {"text_only": -0.10, "direct": 0.0, "caption": 0.02,
                "sc": 0.04, "usc": 0.06, "verifier": 0.05}.get(strategy, 0.0)
        return max(0.05, min(0.95, base + bump))

    def generate(self, rec: Dict, strategy: str, sample_idx: int = 0,
                 image_path: Optional[str] = None) -> Tuple[str, int, float]:
        import random as _r

        rng = _r.Random(f"{rec['id']}|{self.model_kind}|{strategy}|{sample_idx}|{self.seed}")
        n_opt = len(rec["choices"])
        letters = option_letters(n_opt)
        gold = rec.get("answer_letter") or letters[0]
        # ~3% unpar. outputs to exercise valid_answer_rate
        if rng.random() < 0.03:
            return ("I am not fully sure about this one.", 12, 0.01)
        pick = gold if rng.random() < self._p_correct(strategy) else rng.choice(letters)
        if strategy == "caption":
            txt = f"Evidence: the image shows relevant detail.\nAnswer: {pick}\nReason: simulated."
        elif strategy == "verifier":
            txt = f"Final Answer: {pick}\nVerifier Reason: simulated check."
        else:
            txt = f"Answer: {pick}\nReason: simulated."
        return txt, len(txt) // 4, 0.01


class HFBackend:
    """Real Qwen2.5-VL backend (base model, optionally + LoRA adapter)."""

    def __init__(self, cfg: Dict, model_kind: str):
        import torch
        from transformers import AutoProcessor

        self.torch = torch
        name = cfg_get(cfg, "model.name")
        self.name = name
        self.max_new = int(cfg_get(cfg, "model.max_new_tokens", 256))
        self.temperature = float(cfg_get(cfg, "inference.temperature", 0.7))
        self.top_p = float(cfg_get(cfg, "inference.top_p", 0.9))
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}.get(
            cfg_get(cfg, "model.dtype", "bfloat16"), torch.bfloat16)

        load_kwargs = {"torch_dtype": dtype, "device_map": cfg_get(cfg, "model.device_map", "auto")}
        if bool(cfg_get(cfg, "model.load_in_4bit", False)):
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")

        # Qwen2.5-VL specific model class
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as VLModel
        except Exception:
            from transformers import AutoModelForVision2Seq as VLModel

        self.model = VLModel.from_pretrained(name, **load_kwargs)
        if model_kind == "lora":
            from peft import PeftModel

            adapter = cfg_get(cfg, "lora.adapter_path", "outputs/lora_qwen25vl_scienceqa")
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(name)

    def generate(self, rec: Dict, strategy: str, sample_idx: int = 0,
                 image_path: Optional[str] = None) -> Tuple[str, int, float]:
        from qwen_vl_utils import process_vision_info

        prompt = (rec["_verifier_prompt"] if strategy == "verifier"
                  else build_prompt(rec, strategy))
        content = []
        if image_path and os.path.exists(image_path):
            content.append({"type": "image", "image": image_path})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                                padding=True, return_tensors="pt").to(self.model.device)

        do_sample = strategy == "sc" or sample_idx > 0
        t0 = time.time()
        with self.torch.no_grad():
            gen = self.model.generate(
                **inputs, max_new_tokens=self.max_new, do_sample=do_sample,
                temperature=self.temperature if do_sample else None,
                top_p=self.top_p if do_sample else None)
        dt = time.time() - t0
        trimmed = gen[:, inputs.input_ids.shape[1]:]
        out = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        return out, int(trimmed.shape[1]), dt


# --------------------------------------------------------------------------- #
# Uncertainty features
# --------------------------------------------------------------------------- #
def vote_entropy(votes: Dict[str, int]) -> float:
    total = sum(votes.values())
    if total == 0:
        return 0.0
    ent = 0.0
    for c in votes.values():
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return round(ent, 4)


def uncertainty_features(votes: Dict[str, int], K: int, direct_ans: str,
                         sc_ans: str, caption_ans: str, parse_fail: int) -> Dict:
    counts = sorted(votes.values(), reverse=True) or [0]
    top1 = counts[0]
    top2 = counts[1] if len(counts) > 1 else 0
    denom = max(1, sum(votes.values()))
    return {
        "vote_entropy": vote_entropy(votes),
        "top1_ratio": round(top1 / denom, 4),
        "vote_margin": round((top1 - top2) / denom, 4),
        "direct_sc_agree": bool(direct_ans and direct_ans == sc_ans),
        "caption_direct_agree": bool(caption_ans and caption_ans == direct_ans),
        "parse_fail_rate": round(parse_fail / max(1, K), 4),
    }


# --------------------------------------------------------------------------- #
# Per-record runners
# --------------------------------------------------------------------------- #
def run_single(backend, rec, strategy, image_path):
    raw, ntok, secs = backend.generate(rec, strategy, 0, image_path)
    letter, ok = parse_answer(raw, len(rec["choices"]))
    return raw, letter, ok, ntok, secs


def run_sc(backend, rec, image_path, K):
    votes: Counter = Counter()
    samples, parse_fail, ntok, secs = [], 0, 0, 0.0
    for k in range(K):
        raw, ntok_k, secs_k = backend.generate(rec, "sc", k, image_path)
        letter, ok = parse_answer(raw, len(rec["choices"]))
        samples.append({"raw": raw, "answer": letter, "parse_ok": ok})
        ntok += ntok_k
        secs += secs_k
        if ok:
            votes[letter] += 1
        else:
            parse_fail += 1
    sc_ans = votes.most_common(1)[0][0] if votes else ""
    return sc_ans, dict(votes), samples, parse_fail, ntok, secs


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", required=True, choices=list(RUN_SPECS))
    ap.add_argument("--split", default="test", choices=["test", "valid"])
    ap.add_argument("--backend", default=None, choices=["hf", "dummy"],
                    help="override model.backend in the config")
    ap.add_argument("--limit", type=int, default=0, help="limit #samples (0 = all)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg_get(cfg, "seed", 2026))
    set_seed(seed)
    spec = RUN_SPECS[args.run_id]
    strategy = spec["strategy"]
    K = 1 if spec.get("no_sc") else int(cfg_get(cfg, "inference.self_consistency_k", 3))

    processed_dir = cfg_get(cfg, "paths.processed_dir", "data/processed")
    split_file = os.path.join(processed_dir, f"{args.split}.jsonl")
    records = read_jsonl(split_file)
    if not records:
        raise SystemExit(f"No records in {split_file}; run prepare_scienceqa.py first.")
    if args.limit:
        records = records[: args.limit]

    backend_kind = args.backend or cfg_get(cfg, "model.backend", "hf")
    backend = (DummyBackend(spec["model"], seed) if backend_kind == "dummy"
               else HFBackend(cfg, spec["model"]))
    model_name = getattr(backend, "name", backend_kind)
    adapter = (cfg_get(cfg, "lora.adapter_path", "outputs/lora_qwen25vl_scienceqa")
               if spec["model"] == "lora" else None)

    raw_dir = ensure_dir(cfg_get(cfg, "paths.raw_pred_dir", "results/raw_predictions"))
    suffix = "" if args.split == "test" else ".valid"
    out_path = os.path.join(raw_dir, f"{args.run_id}{suffix}.jsonl")
    done_ids = {r["id"] for r in read_jsonl(out_path)}  # resume support
    print(f"[infer] run={args.run_id} split={args.split} backend={backend_kind} "
          f"K={K} total={len(records)} already_done={len(done_ids)}")

    verifier_thr_ent = float(cfg_get(cfg, "usc.verifier.entropy_threshold", 0.8))
    verifier_thr_margin = float(cfg_get(cfg, "usc.verifier.margin_threshold", 0.34))
    verifier_enabled = bool(cfg_get(cfg, "usc.verifier.enable", True)) and not spec.get("no_verifier")

    for i, rec in enumerate(records):
        if rec["id"] in done_ids:
            continue
        img = None if (strategy == "text_only" or spec.get("no_image")) else (rec.get("image_path") or None)
        n_opt = len(rec["choices"])

        verifier = {"triggered": False, "raw_output": None, "parsed_answer": None}
        unc: Dict = {}
        votes: Dict[str, int] = {}

        if strategy in ("text_only", "direct", "caption"):
            raw, letter, ok, ntok, secs = run_single(backend, rec, strategy, img)
            final, conf = letter, (1.0 if ok else 0.0)

        elif strategy == "sc":
            final, votes, samples, pf, ntok, secs = run_sc(backend, rec, img, K)
            raw = " || ".join(s["raw"] for s in samples)
            ok = bool(final)
            unc = uncertainty_features(votes, K, "", final, "", pf)
            conf = unc["top1_ratio"]

        else:  # usc: direct + (caption) + sc + (verifier)
            d_raw, d_ans, d_ok, d_tok, d_secs = run_single(backend, rec, "direct", img)
            c_ans, c_tok, c_secs = "", 0, 0.0
            if not spec.get("no_caption"):
                _, c_ans, _, c_tok, c_secs = run_single(backend, rec, "caption", img)
            sc_ans, votes, samples, pf, sc_tok, sc_secs = run_sc(backend, rec, img, K)
            unc = uncertainty_features(votes, K, d_ans, sc_ans, c_ans, pf)
            final = sc_ans or d_ans
            conf = unc["top1_ratio"]
            ntok = d_tok + c_tok + sc_tok
            secs = d_secs + c_secs + sc_secs

            trigger = spec.get("always_verify") or (
                unc["vote_entropy"] >= verifier_thr_ent or unc["vote_margin"] <= verifier_thr_margin)
            if verifier_enabled and trigger and votes:
                top2 = [c for c, _ in Counter(votes).most_common(2)]
                cand_a = top2[0]
                cand_b = top2[1] if len(top2) > 1 else (d_ans or cand_a)
                rec["_verifier_prompt"] = build_verifier_prompt(rec, cand_a, cand_b)
                v_raw, v_secs = "", 0.0
                v_raw, v_tok, v_secs = backend.generate(rec, "verifier", 0, img)
                v_ans, v_ok = parse_answer(v_raw, n_opt)
                verifier = {"triggered": True, "raw_output": v_raw, "parsed_answer": v_ans}
                ntok += v_tok
                secs += v_secs
                if v_ok:
                    final = v_ans            # verifier overrides on uncertain samples
            raw = d_raw
            ok = bool(final)

        gold = rec.get("answer_letter", "")
        row = {
            "id": rec["id"],
            "run_id": args.run_id,
            "model_name": model_name,
            "adapter": adapter,
            "prompt_version": "v1",
            "model_kind": spec["model"],
            "strategy": strategy,
            "has_image": bool(rec.get("has_image")) and not spec.get("no_image"),
            "subject": rec.get("subject", ""),
            "grade": rec.get("grade", ""),
            "raw_output": raw,
            "parsed_answer": final,
            "parse_ok": bool(ok),
            "gold_answer": gold,
            "is_correct": bool(final) and final == gold,
            "votes": votes,
            "confidence": round(float(conf), 4),
            "uncertainty": unc,
            "verifier": verifier,
            "timing": {"seconds": round(float(secs), 4), "generated_tokens": int(ntok)},
        }
        append_jsonl(out_path, row)
        if (i + 1) % 50 == 0:
            print(f"[infer] {i + 1}/{len(records)} done")

    print(f"[infer] wrote {out_path}")


if __name__ == "__main__":
    main()
