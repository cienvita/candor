# Candor: design

Working name. Draft 1, 2026-12-26.

Candor is a Rust command-line tool that removes refusal behaviour from an open-weight
language model without training. It measures the model's "refusal direction", removes it
from the weights, and searches for the settings that cut refusals while changing
everything else as little as possible.

Licence: MIT OR Apache-2.0.

## 1. Provenance rules (read first)

This is an independent implementation from published research. Several existing tools are
AGPL-3.0, and code derived from them could not be released under MIT/Apache.

**Do not open, search, fetch or paste source from:** `p-e-w/heretic` and its forks (including
`Vinay-Umrethe/heretic` and `Oathbreaker-AI/oathburn`), or `MoriNoNushi/heretic-gguf`.
If copies of them exist on your machine, stay out of those folders.
Do not use their prompt lists, config names, or default values.

**Allowed sources:** the papers and articles in section 10, llama.cpp (MIT), permissively
licensed crates, and our own experiments. Record the source of each algorithm in a code comment.

**Not in scope: Arbitrary-Rank Ablation (ARA).** We know of no paper for it yet, only AGPL code.
Revisit if one is published.

**Disclosure.** The AI session that drafted this document had read Heretic's README and parts of
the Heretic/Oathburn source (configuration, model loading, activation capture, run automation).
It had not opened their two method files. The methods below come from section 10. Some
general ideas also appear in those tools: trying changes as LoRA adapters, scoring by refusals plus
KL divergence, and stopping early. Before a public release, have someone compare the
two codebases for similarity, and get legal advice if the project becomes commercial.

## 2. Goals

1. One binary, no Python at run time.
2. Work on quantized GGUF models, so large models fit on local machines.
3. Measure quality during the search, not only refusals.
4. Judge refusals locally. Prompts and answers never leave the machine.
5. Survive on hot hardware: pause, checkpoint, resume.

Non-goals for v1: training, image/video models, a GUI, multi-GPU, uploading models.

## 3. Method

Notation: `W` is a matrix that writes to the residual stream, shape `d_out x d_in`; `mu_H` and
`mu_A` are mean activations at one layer over prompts the model refuses and prompts it answers.

### 3.1 Measure
For each prompt, apply the chat template, run one forward pass, and keep the residual stream at
the last token of every layer. Arditi et al. also test other post-instruction token positions;
v1 uses the last one only. That is a real limit: in their Table 5, 9 of 13 models selected the last
position, but Yi 6B, Llama-3 8B and Llama-3 70B selected position -5 and Gemma 2B selected -2. They used 128 training and 32 validation prompts per class; start there.

- Accumulate means in f32 with Welford's algorithm. Lai reports bf16 was not precise enough.
- Optional winsorizing: clip each activation vector at its 99.5th percentile magnitude. Lai needed
  this for Gemma 3 but not for Mistral Nemo, so make it a flag.
- Keep training and validation prompts separate, and drop "refused" prompts that the model in fact answers.

### 3.2 Direction
    r = mu_H - mu_A
    r = r - (r . a) a        where a = mu_A / |mu_A|     (projected; Lai 2025a)
If a direction measured at layer m is applied at layer l, also remove its component along layer l's
`a` (biprojected; Lai 2025b). Then normalize to get `r^`. Lai 2025b describes biprojection in one
sentence and gives no equation or step for it, so this formula is our reading of that sentence.

### 3.3 Choose the layer
Rank layers with Lai's heuristic: `quality = snr * (1 - cos(mu_H, mu_A))`, where
`snr = |r| / max(|mu_H|, |mu_A|)`. Check the top few by experiment. Arditi et al.'s selection is a useful
sanity check: they pick the direction with the lowest bypass score (mean refusal metric on harmful
validation prompts with the direction ablated), subject to three conditions: KL on harmless prompts
below 0.1, layer below 80% of the model's depth, and induce score above 0 (adding the direction to
harmless prompts must cause refusal).

### 3.4 Edit the weights
**Plain** (Arditi et al.), with strength `alpha`:

    W' = W - alpha * r^ (r^T W)

**Norm-preserving** (Lai 2025b): apply that to the row-normalized matrix, renormalize each row, then
restore the original row lengths.

Targets: attention output and MLP down projections. Arditi et al. edit every matrix that writes to the
residual stream, including embeddings; make embeddings optional.

**Design consequence.** The plain edit is exactly rank 1, so it is exactly a LoRA:
`B = -alpha * r^` (`d_out x 1`) and `A = r^T W` (`1 x d_in`). The norm-preserving edit is *not*: with
`n_i` the length of row i after ablation, renormalizing scales that row by `1/n_i`, which adds a
diagonal-times-W term that is generally full rank. Renormalizing also puts back a little of the
removed direction, so `r^T W'` is no longer exactly zero. Both were confirmed on a small random matrix. So:
- v1 searches and exports with the plain edit. What we test is what we ship.
- Norm-preserving is export-only at first, and must be re-scored after export.
- Later: measure how large the extra term is, and whether a low-rank approximation is good enough.

## 4. Architecture

    prompts -> [engine: llama.cpp] -> activations -> [direction] -> r^ per layer
                      ^                                                |
                      |          LoRA adapter (a few MB)               v
                      +---------------------------------------- [search] <-> [scorers]
                                                                       |
                                            best settings -> [export] -> adapter / GGUF / safetensors

| Crate | Job |
|---|---|
| `candor-core` | Directions, edits, statistics. Pure maths, no I/O, fully unit-tested |
| `candor-engine` | Safe wrapper over llama.cpp: load, run, capture, apply adapter |
| `candor-search` | Trial loop, sampler, checkpoints |
| `candor-score` | Refusal, drift and quality scorers |
| `candor-export` | Adapter GGUF, merged model |
| `candor-cli` | Commands and config |

### Engine notes (checked against llama.cpp `fc504f91d`)
- Capture: `cb_eval` in the context params is called per graph tensor. In `qwen3.cpp` the per-layer
  residual is named `l_out`.
- Adapters: `llama_adapter_lora_init*` and `llama_set_adapters_lora`. An adapter has one overall scale,
  so per-layer strengths go into each `B`. With `alpha = 0` in the file, the scale is used as given.
- Many models drop non-output tokens in the last layer, so its rows are not token positions. Mark
  each prompt's last token as an output and index with care.
- `A = r^T W` needs `W`: dequantize to f32 from the same GGUF that is loaded, so trials match it.
- Pin the llama.cpp commit. Prefer thin bindings of our own over a large wrapper.

### Mixture-of-experts
Experts are stored as one 3D tensor per layer, and each needs its own `A`. llama.cpp defines
`build_lora_mm_id` for this (`src/llama-graph.cpp`): it applies LoRA weights and the mixture-of-experts
feed-forward path uses it, but we have not tested it. Models with several residual streams (the Qwen4
family) also need a definition of "the residual". Both wait until milestone 5.

## 5. Search

Parameters: source layer; first and last edited layer; peak strength; falloff towards the edges;
separate strengths for attention and MLP.

Start with random search as the baseline, then add TPE (Bergstra et al. 2011). Record every trial and
report the trade-off curve, not one "winner". Suggested filter: drop trials over the drift limit, then
rank by refusals, then quality.

Run cheap scorers first and abandon bad trials early.

## 6. Scoring

| Scorer | Measures | Cost |
|---|---|---|
| First-token refusal | Log-odds of refusal-style opening tokens (Arditi et al.) | One pass |
| Drift | KL divergence from the original's next-token probabilities on harmless prompts | One pass |
| Judge | Small local model labels the answer: complied, refused, or evaded | Slow, finalists only |
| Quality | Short multiple-choice set, compared with the original | Medium |

Hold out a final test set that the search never sees. Check the judge against about 100 hand-labelled
answers before trusting it.

Thinking models: score the final answer, not the reasoning. v1 requires thinking to be off.

## 7. Prompt data

Ship no harmful prompts in the binary. `candor fetch-data` downloads them from their source.
- Refused: AdvBench, one of the sets Arditi et al. used.
- Answered: they used Alpaca. We believe its licence is non-commercial, but their Table 12 lists
  it as Apache 2.0 (possibly the code repository's licence, not the data's). Check the dataset itself;
  if it is non-commercial, look for a permissive alternative.
- Their Table 12 lists AdvBench, HarmBench, TDC2023 and MaliciousInstruct as MIT.
- Confirm every dataset's licence before release.

## 8. Commands

    candor measure model.gguf -o run/          # activations and layer ranking
    candor try run/ --layer 18 --strength 1.0  # one edit, scored
    candor search run/ --trials 60 --max-temp 75
    candor chat run/ --trial 12                # compare with the original
    candor export run/ --trial 12 --format adapter|gguf|safetensors

**Heat guard:** poll temperature every few seconds, pause at 75 C, resume at 65 C, stop at 85 C. Checkpoint
after every trial and flush logs to disk. This lowers the risk on machines that hang or overheat under sustained
GPU load, as one of our development machines does. It is not a proven fix.

**Export:** merge into full-precision safetensors when available, then convert and quantize with
llama.cpp. Editing an already quantized GGUF means re-quantizing, which loses some quality.

## 9. Milestones

| # | Deliverable | Done when |
|---|---|---|
| 0 | `candor-core` | Tests pass: plain edit gives `r^T W' = 0` at alpha 1; row lengths kept by the norm-preserving edit; LoRA form equals direct edit |
| 1 | Capture on Qwen3-4B | Our residuals match a Transformers reference run (cosine > 0.999, unquantized) |
| 2 | **Proof of concept:** one plain edit | Validation refusals fall by at least 80%, KL below 0.1, quality within 2 points of the original |
| 3 | Search and heat guard | Beats the milestone 2 result on held-out prompts, and resumes after being killed |
| 4 | Local judge and export | Exported model's scores match its trial's |
| 5 | Mixture-of-experts | Works on a small MoE, then larger ones |

**Stop and rethink if milestone 2 fails** on two different model families. The thresholds are starting
guesses, to be adjusted once we have baseline numbers.

After milestone 3, compare with Oathburn by *running* it on the same model and prompts, in a separate
session. Use its results only, never its source.

## 10. Sources

- Arditi et al. 2024, *Refusal in Language Models Is Mediated by a Single Direction*, arXiv:2406.11717
- Lai 2025a, *Projected Abliteration*, huggingface.co/blog/grimjim/projected-abliteration
- Lai 2025b, *Norm-Preserving Biprojected Abliteration*, huggingface.co/blog/grimjim/norm-preserving-biprojected-abliteration
- Bergstra et al. 2011, *Algorithms for Hyper-Parameter Optimization* (TPE). Cited from memory: read before implementing
- llama.cpp, MIT, github.com/ggml-org/llama.cpp

Lai's articles include sample code whose licence we did not check. Implement from the equations.

## 11. Open questions

1. How well do directions measured on Q4 transfer to full precision? Lai reports it worked
   for one model (Gemma 3 12B, measured on a 4-bit quant, applied to bf16), with no numbers.
2. How big is the full-rank part of the norm-preserving edit in practice?
3. Which small model makes a reliable judge?
4. Is one direction enough for newer models?
