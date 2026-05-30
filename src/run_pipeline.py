"""Run the project pipeline and record every finished node.

This is the entrypoint for reproducing the experiment pipeline. It keeps a
Markdown node log and a machine-readable JSONL log under `results/`.

Examples:
  python src/run_pipeline.py --mode quick --backend dummy --limit 5 --skip-train
  python src/run_pipeline.py --mode full --backend hf
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List

from utils import cfg_get, ensure_dir, load_config, save_json

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


class NodeLogger:
    def __init__(self, mode: str):
        self.mode = mode
        self.work_log = ROOT / "results" / "pipeline_run_log.md"
        self.jsonl = ROOT / "results" / "run_nodes.jsonl"
        ensure_dir(str(self.work_log.parent))
        ensure_dir(str(self.jsonl.parent))
        if not self.work_log.exists():
            self.work_log.write_text(
                "# ScienceQA VLM 实验运行记录\n\n"
                "每个节点结束后追加一条记录，包含命令、状态、耗时与日志路径。\n\n",
                encoding="utf-8",
            )

    def record(self, node: str, status: str, seconds: float, command: List[str], log_path: Path) -> None:
        row = {
            "time": now(),
            "mode": self.mode,
            "node": node,
            "status": status,
            "seconds": round(seconds, 2),
            "command": command,
            "log_path": str(log_path),
        }
        with self.jsonl.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with self.work_log.open("a", encoding="utf-8") as f:
            f.write(
                f"## {row['time']} | {node} | {status}\n\n"
                f"- mode: `{self.mode}`\n"
                f"- elapsed: `{row['seconds']}s`\n"
                f"- log: `{log_path}`\n"
                f"- command: `{' '.join(command)}`\n\n"
            )


def run_node(logger: NodeLogger, node: str, command: List[str]) -> None:
    log_dir = ROOT / "results" / "node_logs"
    ensure_dir(str(log_dir))
    log_path = log_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{node}.log"
    t0 = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"[{now()}] node={node}\n")
        log.write(f"command={' '.join(command)}\n\n")
        log.flush()
        proc = subprocess.Popen(
            command,
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        code = proc.wait()
        log.write(f"\n[{now()}] exit_code={code}\n")
    status = "OK" if code == 0 else f"FAILED({code})"
    logger.record(node, status, time.time() - t0, command, log_path)
    if code != 0:
        raise SystemExit(f"Node {node} failed; see {log_path}")


def infer_command(config: str, run_id: str, split: str, backend: str) -> List[str]:
    return [PY, "src/infer_vlm.py", "--config", config, "--run-id", run_id, "--split", split, "--backend", backend]


def clean_generated_outputs(cfg: dict) -> None:
    """Remove run outputs that would otherwise make inference resume stale data."""
    patterns = [
        Path(cfg_get(cfg, "paths.raw_pred_dir", "results/raw_predictions")) / "*.jsonl",
        Path(cfg_get(cfg, "paths.results_dir", "results")) / "*.csv",
        Path(cfg_get(cfg, "paths.results_dir", "results")) / "calibration_report.json",
        Path(cfg_get(cfg, "paths.figures_dir", "figures")) / "*.png",
    ]
    for pattern in patterns:
        for path in (ROOT / pattern).parent.glob((ROOT / pattern).name):
            if path.is_file():
                path.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "quick", "full"], default="full")
    ap.add_argument("--backend", choices=["hf", "dummy"], default=None)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="reuse existing raw predictions instead of starting the run clean")
    ap.add_argument("--limit", type=int, default=0, help="debug limit for every inference run")
    args = ap.parse_args()

    config = f"configs/{args.mode}.yaml"
    cfg = load_config(str(ROOT / config))
    backend = args.backend or cfg_get(cfg, "model.backend", "hf")
    synthetic = args.mode == "smoke" or backend == "dummy"
    logger = NodeLogger(args.mode)
    if not args.resume:
        clean_generated_outputs(cfg)
        logger.record("clean_generated_outputs", "OK", 0.0, ["clean"], ROOT / "results" / "run_nodes.jsonl")

    run_node(logger, "prepare_data", [PY, "src/prepare_scienceqa.py", "--config", config] + (["--synthetic"] if synthetic else []))
    run_node(logger, "build_sft_data", [PY, "src/build_sft_data.py", "--config", "configs/lora.yaml"])

    if backend == "hf" and not args.skip_train:
        dataset_info = ROOT / "data" / "processed" / "dataset_info.json"
        shutil.copyfile(ROOT / "configs" / "llamafactory_dataset_info.json", dataset_info)
        if shutil.which("llamafactory-cli"):
            run_node(logger, "train_lora_llamafactory", ["llamafactory-cli", "train", "configs/llamafactory_lora.yaml"])
        else:
            run_node(logger, "train_lora_custom", [PY, "src/train_lora.py", "--config", "configs/lora.yaml"])
    else:
        save_json(str(ROOT / "results" / "training" / "training_skipped.json"),
                  {"time": now(), "reason": "backend=dummy or --skip-train"})
        logger.record("train_lora", "SKIPPED", 0.0, ["skip"], ROOT / "results" / "training" / "training_skipped.json")

    required = [
        "text_only_base",
        "direct_base",
        "caption_base",
        "sc_base",
        "direct_lora",
        "sc_lora",
        "usc_lora",
        "usc_lora_no_verifier",
        "usc_lora_no_trigger",
        "usc_lora_no_caption",
        "usc_lora_no_image",
        "usc_lora_no_sc",
    ]
    valid_needed = [r for r in required if r.startswith("sc") or r.startswith("usc")]
    for split, run_ids in [("valid", valid_needed), ("test", required)]:
        for run_id in run_ids:
            cmd = infer_command(config, run_id, split, backend)
            if args.limit:
                cmd += ["--limit", str(args.limit)]
            run_node(logger, f"infer_{split}_{run_id}", cmd)

    run_node(logger, "aggregate_usc", [PY, "src/aggregate_usc.py", "--config", config])
    run_node(logger, "evaluate", [PY, "src/evaluate.py", "--config", config])

    logger.record("pipeline_complete", "OK", 0.0, [PY, "src/run_pipeline.py", "--mode", args.mode], ROOT / "results" / "run_nodes.jsonl")


if __name__ == "__main__":
    main()
