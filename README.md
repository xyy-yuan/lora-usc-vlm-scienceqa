# 多模态 ScienceQA 视觉语言模型课程项目说明

## 项目题目

**基于 LoRA 微调与不确定性感知自一致性的视觉语言大模型多模态科学问答推理增强研究**

本项目围绕 ScienceQA 多模态科学问答任务，研究如何在视觉语言大模型基础上结合参数高效微调、自一致性推理、置信度校准和验证器复核，提高模型在图文科学选择题上的可靠性。

## 方法概述

- ScienceQA 是公开的多模态科学问答基准，包含图像、题干、选项、学科信息和解释信息，属于真实任务。
- 方法不是单次调用模型，而是在 `Qwen2.5-VL-7B-Instruct` 基座上加入 LoRA 微调、不确定性感知自一致性、验证器复核和校准机制。
- 实验包含文本基线、视觉语言模型基线、LoRA 方法、自一致性方法、完整 USC-VLM 方法和多组消融。
- 程序会保存原始预测、指标 CSV 和运行日志，便于复查实验过程。

## 项目材料

项目目录中包含以下材料：

- `src/`：数据处理、训练、推理、聚合和评估程序。
- `configs/`：快速实验、完整实验和 LoRA 训练配置。
- `results/`：汇总指标、消融指标、校准指标和分组指标；重新运行后会生成原始预测。
- `docs/`：方法设计、实验方案和复现说明。

## 主要结果

以下结果来自固定测试子集（n=1000）：

| 方法 | 准确率 | 宏 F1 | ECE | Brier |
|---|---:|---:|---:|---:|
| 文本基线（base） | 0.7820 | 0.6185 | 0.2180 | 0.2180 |
| 直接作答（base） | 0.8810 | 0.7086 | 0.1190 | 0.1190 |
| 自一致性（base） | 0.8840 | 0.7138 | 0.0275 | 0.0898 |
| 直接作答（LoRA） | 0.8850 | 0.7128 | 0.1150 | 0.1150 |
| 自一致性（LoRA） | 0.8770 | 0.7068 | 0.0282 | 0.0854 |
| **完整 USC-VLM（LoRA）** | **0.8820** | **0.7102** | **0.0366** | **0.0868** |

实验结果表明，完整 USC-VLM 与强基线在准确率上接近，主要改进体现在校准和选择性预测上。完整方法将直接作答基线的 ECE 从 0.1190 降到 0.0366，说明模型给出的置信度更接近真实正确率。

## 复现方式

完整实验入口：

```bash
cd multimodal_science_qa
bash scripts/run_full_server.sh
```

快速运行检查：

```bash
python src/run_pipeline.py --mode quick --backend dummy --limit 5 --skip-train
```

完整实验会产生原始预测和指标文件；快速运行检查只用于确认程序能否走通。

## 目录结构

```text
multimodal_science_qa/
  configs/
    quick.yaml
    full.yaml
    lora.yaml
  src/
    prepare_scienceqa.py
    build_sft_data.py
    train_lora.py
    infer_vlm.py
    aggregate_usc.py
    train_calibrator.py
    evaluate.py
    run_pipeline.py
  results/
    summary_metrics.csv
    ablation_metrics.csv
    calibration_metrics.csv
    group_metrics.csv
```

## 参考资料

- ScienceQA 项目主页：https://scienceqa.github.io/
- ScienceQA 论文：https://arxiv.org/abs/2209.09513
- Qwen2.5-VL 技术报告：https://arxiv.org/abs/2502.13923
- Qwen2.5-VL-7B 模型卡：https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct
- 自一致性论文：https://arxiv.org/abs/2203.11171
- LLaMA-Factory 调参文档：https://llamafactory.readthedocs.io/en/latest/advanced/tuning_algorithms.html
