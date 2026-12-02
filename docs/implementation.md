# Implementation guide

This note describes the code checked into this repository. It is not evidence that every historical experiment used the same revision. Runtime class names retain `StyleShield` for compatibility with existing checkpoints.

## Training path

The executable training loop is [`train`](../scripts/train.py), with the model defined in [`StyleShieldModel`](../src/model.py).

1. Encode the AI/source passage with the frozen Qwen encoder to obtain its conditioning states.
2. Embed the human/target tokens using the DiT vocabulary embedding.
3. Draw γ from the checkpoint-configured Gumbel proposal and corrupt the **human target embedding**:

   $$z_\gamma=\alpha(\gamma)e_{\mathrm{hu}}+\sigma(\gamma)\epsilon,\quad
   \alpha(\gamma)=\sqrt{\operatorname{sigmoid}(-\gamma)},\quad
   \sigma(\gamma)=\sqrt{\operatorname{sigmoid}(\gamma)}.$$

4. Predict the human target tokens, conditioned on γ and the Qwen source states. The cross-entropy ignores token ID 0, the BERT padding ID.
5. After the configured warmup, add the detector-feedback term when `det_weight > 0`.

The model class also exposes `flow_interpolate(x_ai, x_hu, t)`. The current `scripts/train.py` does **not** call this helper, sample an AI–human interpolation time, or use `fm_weight`/`ce_weight` to combine a velocity loss with CE. Those fields and the helper remain in the code; they should not be used to infer the active training algorithm. The Gumbel proposal parameters are frozen by the training entry point.

The detector term in this loop uses argmax-decoded predictions, gathers their token log-probabilities, averages non-padding predicted-token log-probabilities per sample, and weights them by the centered detector score. The baseline is the **current batch mean**. This describes the implemented surrogate; it should not be described as sampling from the model with a moving-average baseline.

## Tokenization and conditioning

[`PairDataset`](../src/dataset.py) tokenizes the AI and human texts separately with `bert-base-chinese`, truncating and padding each to `model_length` (512 by default). It also tokenizes the AI source with the Qwen tokenizer, with its own length and attention mask.

There is no token-by-token alignment between Qwen and BERT positions. The cross-attention queries come from the DiT sequence and its keys/values come from projected Qwen states, so their sequence lengths need not be equal. The current training path does not add AI and human embeddings elementwise: it corrupts the human target and predicts the corresponding human target token IDs.

[`QwenHiddenExtractor`](../src/qwen_encoder.py) freezes all Qwen parameters and runs the first `split_layer` transformer blocks. The Qwen causal mask incorporates padding. The DiT cross-attention adapter itself does not take a separate source padding-mask argument. The checkpoint configuration and tokenization convention therefore matter when reproducing results.

## From logits to a continuous update

[`transfer`](../src/model.py) initializes the state by noising the AI/source embedding at `gamma_start`. Each denoiser call produces vocabulary logits. Before the next continuous update, these logits are converted to probabilities and then to an expected embedding:

$$p_k=\operatorname{softmax}(\ell_\theta(z_k,\gamma_k,H)),\qquad
\hat x_k=p_k E,$$

where $E$ is `get_embedding_matrix()`, including its configured normalization. Intermediate predictions are **not** converted to argmax token IDs. When self-conditioning is enabled, the previous expected embedding is also passed to the next denoiser call.

The exact implemented `euler_edm_step(z, x_pred, t, s)` uses `t` and `s` as the current and next **γ values**. These names are local to the solver and do not denote an AI–human interpolation weight. Let

$$a=\exp((s-t)/2),\qquad
c=\exp((\operatorname{softplus}(t)-\operatorname{softplus}(s))/2).$$

The update is

$$z_{k+1}=(1-a)\sqrt{\operatorname{sigmoid}(-s)}\,\hat x_k+a\,c\,z_k.$$

This is the algebraic expansion of `end.lerp(cur, a)` in the source. The function performs intermediate arithmetic in double precision and returns the incoming state dtype.

The γ schedule is `torch.linspace(gamma_start, proposal.gamma_min, num_steps)`, where

$$\gamma_{\min}=\mu-\beta\log(-\log(\text{cutoff})).$$

`num_steps=64` creates **64 schedule points**: 63 state updates followed by a final denoiser evaluation and argmax decoding. Thus there are 64 denoiser calls, not 64 transitions. No sampler behavior has been changed to adjust that counting convention.

## Checkpoint compatibility

`from_langflow_ckpt` loads matching state-dictionary keys with matching shapes, including adapter keys when present, and prints the numbers loaded/skipped. The historical method name is a compatibility identifier. It does not establish that a checkpoint was downloaded from another project. The authors identify the paper's Chinese pretraining weights as their own pretraining checkpoint.

The loader deliberately excludes several fields from checkpoint-config restoration, including `qwen_model_path`, `qwen_split_layer`, `detector_path`, and training paths. The single-text CLI creates a default `StyleShieldConfig`; evaluation entry points restore configuration differently. Inspect the selected entry point before using an ablation checkpoint, particularly one with a different split layer.

## RateAudit

[`allocator_sf.py`](../scripts/allocator_sf.py) implements the released scheduler:

- Sentence/paragraph chunking is based on **characters** (`--chunk_size=500` by default), while the scoring and transfer tokenizers separately truncate inputs. A long indivisible sentence can exceed the character target; it is not a hard 512-token segmentation guarantee.
- The document statistic is a mean of chunk detector scores weighted by **original chunk character counts**, not the percentage of chunks classified as AI.
- Chunks are ranked once by their original scores. Candidate γ values and repeated stochastic generations are used to seek a suitable replacement.
- The loop stops when the current aggregate is at most `target + tolerance`. A separate heuristic rejects certain replacements that overshoot below the target. This is not a universal guarantee of an absolute-error tolerance.
- Each rewritten chunk is conditioned on its own source text. The script does not add cross-chunk conditioning or measure document-level discourse coherence.

Use these implementation details when reporting the behavior of this code revision; matching a paper experiment requires the corresponding checkpoint, data split, configuration, and run records.
