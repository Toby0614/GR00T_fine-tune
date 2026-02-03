# SO101 VLM+DiT Repro Pack

This folder captures the exact fine-tuning setup used for the SO101 runs:

- N1.6 default-style partial VLM tuning (top LLM layers + DiT)
- Lower VLM layers frozen
- 5/10/15/20/25/30 episode subsets
- `max_steps=2000`, `save_steps=2000`, `save_total_limit=1`

It does not include training data or outputs.

## What you need

- A GR00T container or environment with the same package versions (see `pip_freeze.txt`)
- Base model: `nvidia/GR00T-N1.6-3B` (or the local checkpoint path)
- Dataset: the SO101 LeRobot v2 dataset:
  https://huggingface.co/datasets/Toby0614/LightWheel_leisaac_Orange_picking/tree/main

## How to run

This is the exact command used, parameterized:

```bash
export DATASET_ROOT=/workspace/data/so101_pick_orange_ablation
export OUTPUT_ROOT=/workspace/outputs
export BASE_MODEL=/workspace/model
export MODALITY_CONFIG=/workspace/gr00t/examples/SO101/so101_config.py

bash repro/so101_vlm_partial/run_finetune.sh
```

## Notes

- The GR00T repo was in a **dirty state** at run time (see `git_status.txt`).
- The command used `--tune-top-llm-layers 4`, which tunes the top 4 LLM layers while the
  lower VLM layers remain frozen. DiT, projector, and VLLN are also trainable.
- The dataset subsets used `train_05`, `train_10`, `train_15`, `train_20`, `train_25`, `train_30`.

If you re-run with the same dataset and environment, you should be able to reproduce the
results.
