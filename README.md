# DIAL

## Does It Appear Less AI-Generated?
### Using Flow Matching to Test Detectors Across a Continuum of Rewrite Strengths

DIAL is a source-conditioned flow-matching framework for continuously controllable text style transfer. A single inference parameter, **γ**, controls the initial noise level in token embedding space. Varying γ lets us examine how detector judgments change as stylistic transformation becomes stronger, alongside the preservation of the source content.

A detector's percentage is not a measure of writing quality or the effort invested in a text. DIAL and **RateAudit**, its document-level scheduler, provide tools for investigating the sensitivity of these scores to style transfer.

[Preprint (original StyleShield version)](https://arxiv.org/abs/2605.00924) · [Implementation](docs/implementation.md) · [Reproduction guide](docs/reproduction.md) · [Prompts and evaluation](docs/evaluation.md)

<p align="center">
  <img src="assets/fig1_architecture.png" width="90%" alt="DIAL architecture: DiT backbone, frozen Qwen conditioning, and SDEdit-style inference">
</p>

## Results reported in the manuscript

On 1,000 held-out Chinese examples spanning social media, news, and academic abstracts, DIAL provides a controllable trade-off between detector evasion and semantic similarity.

| γ | Det-v3 evasion | Qwen embedding similarity | PPL |
|---|---:|---:|---:|
| 6.0 | 52.6% | 0.942 | 20.3 |
| 6.5 | 79.7% | 0.935 | 21.1 |
| 7.0 | 94.6% | 0.928 | 21.2 |

At γ = 7.0, the reported evasion rates on three detectors held out from training are **100.0% (Det-v2), 99.0% (ANX-BERT), and 99.1% (GPT2-Det)**. Evasion here means a detector score strictly below 0.5. These are manuscript results; the repository also contains historical evaluation runs, which should not be treated as an interchangeable source for the final tables. See [result provenance](docs/evaluation.md#result-provenance).

Four native Chinese raters evaluated outputs for 100 sampled inputs at γ = 6.5 and 7.0. The stronger setting increased perceived humanness while reducing content preservation and overall quality. Qwen embedding similarity is an automatic proxy; it does not establish factual preservation by itself.

<p align="center">
  <img src="assets/fig2_gamma_curve.png" width="47%" alt="DIAL detector-score and semantic-similarity curves across gamma">
  <img src="assets/fig3_pareto.png" width="47%" alt="Evasion and semantic similarity for DIAL and the evaluated baselines">
</p>

Left: detector confidence and semantic similarity across γ. Right: the evasion–similarity trade-off. At γ = 7.0, DIAL outperforms Backtranslation on both evasion and semantic similarity.

## Model

- **Backbone:** 12-block DiT with 768-dimensional token embeddings, pretrained on Chinese text and then trained for source-conditioned style transfer.
- **Source conditioning:** frozen Qwen2.5-7B-Instruct representations after the first 14 layers, projected into DiT space and read through cross-attention adapters with zero-initialized gates.
- **Control:** SDEdit-style corruption of the source embeddings at an initial noise level γ, followed by conditional denoising.
- **Scale:** approximately 113M trainable parameters (85M backbone + 28M adapters) and a frozen 7B Qwen encoder, as reported in the manuscript.

The DiT design follows Peebles and Xie, and the implementation builds on ideas and utilities from LangFlow. The Chinese pretraining checkpoint is the authors' own checkpoint. Historical identifiers such as `StyleShieldModel` and `langflow_ckpt` are retained for checkpoint and script compatibility; they do not identify the provenance of a supplied weight file.

The [implementation note](docs/implementation.md) traces the checked-in training path, the logits-to-embedding conversion, the Euler update, tokenization, and the meaning of `num_steps` directly to the source.

## Getting started

The repository contains source code, configurations, figures, and historical evaluation outputs. Trained DIAL weights, the full paired corpus, and detector weight directories are **not bundled**. No downloadable DIAL checkpoint is linked in this release. Prepare these assets before running inference; see the [asset checklist](docs/reproduction.md#required-assets).

```bash
git clone https://github.com/Ethan-Zheng136/DIAL.git
cd DIAL
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Use a CUDA environment for the provided training and evaluation scripts. Install a PyTorch build appropriate for that environment. Additional data-building and baseline dependencies are listed in the [reproduction guide](docs/reproduction.md#environment).

With a compatible checkpoint and the Qwen/detector directories prepared:

```bash
python scripts/transfer.py \
  --ckpt /absolute/path/to/dial_checkpoint.pt \
  --gamma 7.0 \
  --num_steps 64 \
  --input "需要评估检测器文体敏感性的中文文本。" \
  --output transfer_result.json
```

The current CLI loads a detector as well as the generator. Model paths are described in the [reproduction guide](docs/reproduction.md); the command above is not a checkpoint download command.

## RateAudit

RateAudit greedily applies style transfer to high-scoring document chunks to move a length-weighted detection score toward a chosen target. In the manuscript, 50 documents of 8,000–12,000 characters were evaluated at six targets from 10% to 60%; the 30% target yielded a mean achieved score of 30.5%.

```bash
python scripts/allocator_sf.py \
  --ckpt /absolute/path/to/dial_checkpoint.pt \
  --detector_path models/AIGC_detector_zhv3 \
  --text_file document.txt \
  --target_rate 30 \
  --gammas 6.0 6.5 7.0 7.5 \
  --num_steps 64 \
  --output_dir allocator_results
```

`--target_rate` is expressed as a percentage; `--tolerance` is expressed on the 0–1 score scale. The checked-in scheduler aggregates chunk scores using original character lengths. See [implementation details](docs/implementation.md#rateaudit).

## Repository guide

| Path | Purpose |
|---|---|
| [`src/model.py`](src/model.py) | DiT, adapters, noise schedule, continuous update, final token decoding |
| [`src/qwen_encoder.py`](src/qwen_encoder.py) | Frozen Qwen hidden-state extraction |
| [`src/dataset.py`](src/dataset.py) | Paired data loading and dual tokenization |
| [`scripts/train.py`](scripts/train.py) | Conditional denoising training and detector feedback |
| [`scripts/transfer.py`](scripts/transfer.py) | Inference and detector scoring |
| [`scripts/eval_acl.py`](scripts/eval_acl.py) | Multi-detector evaluation and three baselines |
| [`scripts/allocator_sf.py`](scripts/allocator_sf.py) | RateAudit scheduler |
| [`configs/`](configs/) | Full model and four ablation configurations |
| [`tests/`](tests/) | Model and scheduler tests |
| [`eval_results/`](eval_results/) | Historical evaluation artifacts |
| [`docs/`](docs/) | Implementation, reproduction, and evaluation documentation |

## Research use and scope

The reported evaluation uses Chinese paired texts and four specified detectors. It does not constitute a direct benchmark of every commercial detection service. Use DIAL to study detector robustness and the trade-offs of style transfer. Detector evasion should not be equated with improved writing quality, and neither a low detection score nor a high embedding similarity establishes academic integrity or factual accuracy.

## License

The repository code is distributed under [Apache-2.0](LICENSE). External models, datasets, and detector weights remain subject to their own licenses.
