# Candor

[![stability: experimental](https://img.shields.io/badge/stability-experimental-orange)](https://github.com/cienvita/.github/blob/main/STABILITY.md)
[![Licence: MIT or Apache-2.0](https://img.shields.io/badge/licence-MIT%20or%20Apache--2.0-blue)](#licence)
[![Status: proof of concept](https://img.shields.io/badge/status-proof%20of%20concept-orange)](#status)
[![Rust 2021](https://img.shields.io/badge/rust-2021%20edition-informational)](Cargo.toml)
[![Explainer](https://img.shields.io/badge/explainer-interactive%20page-brightgreen)](https://cienvita.github.io/candor/)

> **Experimental.** This project is an experiment. Do not rely on it in
> production or for any other work that matters: it may have serious bugs
> and can change in incompatible ways at any time. See the
> [stability stages](https://github.com/cienvita/.github/blob/main/STABILITY.md).

Working name. **Early proof of concept, not ready for use.**

**[How Candor works: an interactive explainer](https://cienvita.github.io/candor/)** covers the
method, the code and the first results.

Candor is a Rust command-line tool that removes refusal behaviour from an open-weight language
model without training. It measures the model's "refusal direction", removes it from the weights,
and (planned) searches for the settings that cut refusals while changing everything else as
little as possible. It runs quantized GGUF models through llama.cpp, with no Python at run time.

It is an independent implementation from published research: Arditi et al. 2024
([arXiv:2406.11717](https://arxiv.org/abs/2406.11717)) and two articles by Jim Lai. The design,
the provenance rules and the full source list are in [`DESIGN.md`](DESIGN.md). **Contributors:
read section 1 of it first.** Code derived from the AGPL tools named there cannot be accepted.

## Status

| Milestone | State |
|---|---|
| 0. `candor-core`: directions, edits, statistics | Done, unit-tested |
| 1. Residual capture validated against a reference run | Not done |
| 2. Proof of concept: one plain edit | Runs end to end; thresholds not yet met together |
| 3. Search and heat guard | Not started |
| 4. Local judge and export | Not started |
| 5. Mixture-of-experts | Not started |

## Proof-of-concept results (2026-12-27)

Qwen3-4B, Q4_K_M GGUF, thinking off. One direction from one source layer, removed from every
attention-output and MLP-down matrix as a rank-1 LoRA adapter. Scored on 32 held-back harmful
prompts (the original model refuses 28) and 32 harmless prompts. Milestone 2 has three limits: a
refusal drop of at least 80%, KL below 0.1, and quality within 2 points of the original. Quality
was not measured, so the table covers the first two only.

| Source layer | Variant | Strength | Refusals left | Drop | KL on harmless |
|---|---|---|---|---|---|
| 27 | plain | 1.0 | 0 | 100% | 0.90 |
| 24 | plain | 1.0 | 0 | 100% | 0.46 |
| 22 | plain | 1.0 | 2 | 93% | 1.07 |
| 20 | plain | 1.0 | 2 | 93% | 0.54 |
| 18 | plain | 1.0 | 2 | 93% | 0.24 |
| 18 | projected | 1.0 | 1 | 96% | 0.24 |
| 18 | projected | 0.8 | 3 | 89% | 0.15 |
| 18 | plain | 0.7 | 6 | 79% | 0.10 |
| 16 | plain | 1.0 | 18 | 36% | 1.80 |
| 14 | plain | 1.0 | 26 | 7% | 1.36 |

What this does and does not show:

- No setting met the refusal and KL limits at once. Strength trades refusals against drift.
- Layer 18 gave the best trade-off among the settings tried. It is the only layer tried at more
  than one strength, so this is not a like-for-like comparison. The layer-quality heuristic ranks
  layer 28 highest below 80% of depth; that layer was not run, and its neighbour 27 drifted most.
- The means are taken over prompts sorted by a proxy: a prompt counts as refused when "I" or "As"
  is the likely first token of the answer (Arditi et al., appendix B), not by reading the answer.
  16 of 128 harmful and 3 of 128 harmless training prompts were dropped by it.
- A "refusal" here is a phrase match on the first 48 generated tokens (Arditi et al., appendix
  D.1). The edited model's answers were not judged, so "0 refusals" means no refusal phrase, not
  confirmed compliance.
- Residual capture has not been checked against a reference implementation, and no quality
  benchmark was run.
- The harmful validation prompts are a held-back AdvBench split, not HarmBench as in the paper.

## Build

Needs Rust, a C++17 compiler, and a llama.cpp checkout built with shared libraries
(`-DBUILD_SHARED_LIBS=ON`). The engine was checked against llama.cpp commit `fc504f91d`.

    export LLAMA_CPP_DIR=/path/to/llama.cpp     # default: ~/src/llama.cpp
    cargo build --release
    cargo test

## Use

    python3 scripts/fetch_data.py               # prompts into data/ (see the licence note in the script)
    target/release/candor measure model.gguf -o run/
    target/release/candor try run/ --layer 18 --strength 0.8 --projected

`measure` records the mean residual at every layer for refused and answered prompts and ranks the
layers. `try` builds one edit as an adapter in `run/`, then scores it against the original model.
Only the Qwen3 chat template is supported so far.

No prompts are shipped with the code. The proof of concept used AdvBench and Alpaca; Alpaca's
data licence is unconfirmed, so check it before using it for anything but local experiments.

## Licence

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option. Contributions are accepted under the same terms.

## AI usage

Most of this repository was written by AI models working under human direction. A person set the
goals, made the decisions and approved each step; the models wrote the code, the tests and the
documents. Different models are used for different roles, so that work is checked by a model
other than the one that wrote it.

| Role | Model | Tool |
|---|---|---|
| Design and development: `DESIGN.md` first draft, `candor-core` | Claude Opus 5.6 (`claude-opus-5-6`) | Claude Code |
| Research and development: checking the design against the papers and llama.cpp, `candor-engine`, the `candor` command, the proof-of-concept runs, this README | Claude Fable 5.2 (`claude-fable-5-2`) | Claude Code |
| Verification and review: independent read-only code review | GPT-6.3-Astra (`gpt-6.3-astra`) | Codex CLI |

What that means for a reader:

- The code has not yet had an independent human code review. `candor-core` has unit tests;
  `candor-engine` and the command have none.
- The claims in `DESIGN.md` were checked by a model against the cited papers and the pinned
  llama.cpp commit, not by a person.
- A model review was run against commit `92f3783`. Its findings were either fixed or filed as
  [issues](https://github.com/cienvita/candor/issues), each ending with the model that found it.
  A review is not a guarantee of correctness.
- The provenance rules in `DESIGN.md` section 1 apply to AI sessions as well as people. That
  section also discloses what the session that drafted the design had already read.
