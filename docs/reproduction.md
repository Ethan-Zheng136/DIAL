# Reproduction guide

## Environment

Use a CUDA-capable Linux environment for the provided training/evaluation entry points. They contain CUDA autocast and NCCL/DDP paths. The minimal setup is:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Additional dependencies for the relevant entry points:

```bash
# Evaluation and baseline tokenization
python -m pip install numpy jieba synonyms
# Dataset construction
python -m pip install datasets
# Existing test suite
python -m pip install pytest
```

Model downloads, external dataset access, and any dictionary assets used by `synonyms` must be available separately. The current synonym baseline catches lookup exceptions and can silently leave a word unchanged; verify that substitutions actually occur before interpreting this baseline. Dependency ranges in `requirements.txt` are not an exact historical environment lockfile.

## Required assets

| Asset | Expected location / configuration | Availability in this repository |
|---|---|---|
| DIAL checkpoint | `--ckpt /absolute/path/to/checkpoint.pt` | Not bundled; no download URL is currently provided |
| Chinese DiT pretraining checkpoint | `langflow_ckpt` in the training YAML | Not bundled |
| Qwen2.5-7B-Instruct | `qwen_model_path`; evaluation uses `models/Qwen2.5-7B-Instruct` | External model |
| BERT tokenizer | `bert-base-chinese` | Loaded through Transformers |
| Det-v3 | `models/AIGC_detector_zhv3` | Not bundled |
| Det-v2 | `models/AIGC_detector_zhv2` | Not bundled |
| ANX-BERT | `models/chinese-ai-detector-bert` | Not bundled |
| GPT2-Det | `models/AITextDetector` | Not bundled |
| PPL model | `models/gpt2-chinese-cluecorpussmall` | Not bundled |
| Training pairs | `data/train_pairs.jsonl` | Not bundled |
| Evaluation split | `data/test_set_1000.jsonl` | Not bundled |

A model directory must contain the appropriate weights, configuration, and tokenizer files. Directory names alone do not establish a model's origin or version. The release does not yet provide detector training-corpus provenance or human-text false-positive calibration.

For the default single-text CLI, place the detector at `models/AIGC_detector_zhv3` and make `Qwen/Qwen2.5-7B-Instruct` resolvable through Transformers. To use local paths, configure `qwen_model_path` and `detector_path` in [`src/config.py`](../src/config.py) before invoking this CLI. The evaluation script instead defines model paths in its module constants.

## Data format

Each training JSONL record contains:

```json
{"ai_text": "机器改写的源文本", "human_text": "对应的人类目标文本"}
```

Evaluation records may additionally contain `domain` for grouping. Keep validation/checkpoint-selection samples distinct from the final test set, and retain a split manifest when preparing a reproducible release. The checked-in files do not establish the final experiment's split identities.

## Training

Prepare the pretraining checkpoint and paired data, then make a local configuration:

```bash
cp configs/styleshield.yaml configs/local.yaml
# Edit local.yaml: model paths, data_path, save_dir, batch_size and total_steps.
# Example launch for one node with eight GPUs:
torchrun --standalone --nproc_per_node=8 scripts/train.py --config configs/local.yaml
```

The launch above illustrates the entry point; it does not reproduce the paper's compute setup by itself. Global batch size is

```text
per-rank batch_size × WORLD_SIZE × grad_accum_steps
```

The checked-in YAML specifies `batch_size: 8`; do not infer a global batch of 1,024 from its comment or the README. The manuscript reports 16 GPUs and a global batch of 1,024, so the exact run configuration must be recovered alongside the final checkpoint. The training budget and the selected checkpoint step are distinct quantities: a 100K-step run may select a 30K-step checkpoint.

## Inference

Run from the repository root after preparing the required assets:

```bash
python scripts/transfer.py \
  --ckpt /absolute/path/to/dial_checkpoint.pt \
  --input_file test_input.txt \
  --gamma 7.0 \
  --num_steps 64 \
  --output transfer_result.json
```

`--sweep` uses the script's predefined sweep (3.0 through 8.0 with selected intermediate values), which is broader than the five manuscript settings. See the [solver description](implementation.md#from-logits-to-a-continuous-update) for the 64-call convention.

## Evaluation

```bash
python scripts/eval_acl.py \
  --ckpt /absolute/path/to/dial_checkpoint.pt \
  --test_set data/test_set_1000.jsonl \
  --gammas 5.0 5.5 6.0 6.5 7.0 \
  --tag dial_evaluation

python scripts/eval_acl.py --baseline llm_rewrite --test_set data/test_set_1000.jsonl
python scripts/eval_acl.py --baseline backtrans --test_set data/test_set_1000.jsonl
python scripts/eval_acl.py --baseline synonym --test_set data/test_set_1000.jsonl
```

The evaluation also requires the Qwen semantic scorer and Chinese GPT-2 PPL model. These commands are documented from the argument parser; they have not been run here with the paper's weights and data.

## Checks

```bash
python -m compileall -q src scripts tests
python -m pytest tests/test_styleshield.py tests/test_allocator_sf.py -v
```

Most model tests use small random tensors on CPU. The dataset test downloads tokenizer assets. Passing these tests validates software behavior, not the reported research results. A full reproduction still requires the missing assets and final-run provenance.
