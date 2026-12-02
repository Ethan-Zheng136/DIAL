# Evaluation and prompt reference

## Metric definitions

The current [`eval_acl.py`](../scripts/eval_acl.py) evaluates detector scores, evasion rates, Qwen embedding cosine similarity, GPT-2 perplexity, and text-edit statistics.

- **P(AI):** detector probability at the configured AI class index.
- **Evade@0.5 / Evade@0.3:** fraction of sample scores strictly below 0.5 / 0.3. A lower mean P(AI) does not necessarily imply a higher evasion rate at a fixed threshold.
- **Semantic similarity:** cosine similarity between mean-pooled frozen Qwen hidden states of source and output. The current scorer averages all padded sequence positions; it does not perform a padding-masked pooling operation. This metric is not independent of the conditioning model.
- **PPL:** Chinese GPT-2 perplexity. The evaluation script prints medians for rewritten outputs and saves per-sample values. Record the aggregation used when constructing a results table; higher PPL alone does not demonstrate either better or worse writing.

| Manuscript label | Script key | Local directory | AI class index in `eval_acl.py` |
|---|---|---|---:|
| Det-v3 | `zhv3` | `models/AIGC_detector_zhv3` | 1 |
| Det-v2 | `zhv2` | `models/AIGC_detector_zhv2` | 1 |
| ANX-BERT | `anx-bert` | `models/chinese-ai-detector-bert` | 1 |
| GPT2-Det | `gpt2-det` | `models/AITextDetector` | 0 |

These mappings describe code configuration, not independently verified detector provenance. Check the checkpoint's class labels before applying the indices to replacement models. `transfer.py` discovers the AI label from `id2label`, with a fallback of 1; that is a different code path.

## LLM Rewrite baseline

Source: `LLMRewriteBaseline.rewrite` in [`eval_acl.py`](../scripts/eval_acl.py).

```text
请用更自然、更像人类写作的风格重写以下文本，保持原意不变，不要添加任何额外内容：

{text}
```

The prompt is passed as a single user message through the Qwen chat template. The code uses Qwen2.5-7B-Instruct, input truncation at 1,024 tokens, `max_new_tokens=512`, `do_sample=True`, `temperature=0.7`, and `top_p=0.9`. This is a prompted baseline, not an autoregressive model fine-tuned on DIAL's paired training corpus.

## Backtranslation and synonym substitution

Backtranslation uses `facebook/nllb-200-distilled-600M`, Chinese (`zho_Hans`) → English (`eng_Latn`) → Chinese, with a 512-token input limit and `max_new_tokens=512` at each stage.

Synonym substitution uses jieba POS tagging and attempts to replace eligible nouns, verbs, and adjectives of length at least two with probability 0.2. Candidates come from `synonyms.nearby(word, size=5)` with score > 0.7, excluding the original word. Its current exception handling can leave inputs unchanged when dictionary lookup fails; inspect actual edits when reproducing the baseline.

## Data-generation prompts

The following templates are taken verbatim from [`build_dataset.py`](../scripts/build_dataset.py), which implements the news and academic generation paths. They document that script; the complete corpus release still needs a manifest identifying the generator script/configuration used for each shard, including social media.

### News

```text
请用规范、正式的语言重写以下新闻报道，保持核心内容和事实不变，但使用标准的书面语体。

原文：
{text}

请直接输出重写后的文本，不要添加任何说明或标题：
```

### Academic abstracts

```text
请用标准的学术论文摘要格式重写以下研究摘要，保持研究内容和结论不变，使语言更加规范和专业。

原文：
{text}

请直接输出重写后的摘要，不要添加任何说明：
```

In `build_dataset.py`, source text is limited to 1,200 characters for news and 800 for academic abstracts. `generate_rewrite` defaults to 800 new tokens, temperature 0.3, top-p 0.85, and sampling. Parallel/distributed builders also exist; their launch arguments must be recorded rather than assumed identical.

## Result provenance

The README table is transcribed from the current manuscript. The [`eval_results/`](../eval_results/) and [`allocator_results/`](../allocator_results/) directories retain historical runs under their original names. They have not been relabeled as a verified final-paper release.

For example, `full_eval_v2_best_step30000.json` is not a sufficient identifier of the final table-producing run merely because its filename contains `best`. Match each reported table to:

1. the code commit and checkpoint filename/hash;
2. the actual checkpoint configuration and training budget;
3. the validation/test split identities and sample counts;
4. generation settings, seed, detector versions and class mappings;
5. per-sample outputs and the exact aggregation script.

No historical result values have been edited in this documentation update. Additional independent semantic metrics or new baseline comparisons should be identified as new evaluations, not presented as measurements that already exist.
