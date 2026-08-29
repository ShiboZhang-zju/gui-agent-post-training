# GUI Agent Post-Training

A **learning project**: build up GUI-agent post-training step by step, from the
simplest possible supervised task to agentic RL. Each milestone is implemented,
run, and documented before the next one is started.

## Goal

Learn how a general vision–language model is turned into a GUI agent:

```
screenshot + instruction  ->  action
```

The intended trajectory is

1. **M1 — GUI Grounding SFT**: teach the model *where* to click.
2. **M2 — GUI Action / Trajectory SFT**: full action space, multi-step trajectories.
3. **M3 — GRPO / rule-based RL**: optimize the reward that the parser makes possible.
4. **M4 — Reward engineering & ablations**: study what the reward actually encourages.
5. **M5 — Online agentic RL**: learn in a real GUI environment (AndroidWorld-style).

## Roadmap

- [x] **M1 GUI Grounding SFT**
  - [x] canonical `click(x, y)` action representation + unit tests
  - [x] Aguvis Stage-1 → canonical schema converter (bounded download)
  - [x] Qwen2.5-VL multimodal preprocessing (`dataset.py` / `collator.py`)
  - [x] assistant-only loss masking, verified token-by-token
  - [x] LoRA SFT trainer (`transformers.Trainer` + custom collator)
  - [x] smoke training config and a real run
  - [x] `scripts/inspect_sample.py` debugging tool
  - [x] grounding evaluator shared by base and SFT checkpoints
  - [x] `docs/m1_gui_grounding.md` explaining the whole chain
- [x] **M1.5 Grounding Evaluation & Ablation**
  - [x] `evaluation.parsing.extract_point_tolerant` — reads points a strict parser rejects
  - [x] two-layer metrics: protocol (`strict_parse_rate`) vs grounding (`tolerant_point_extract_rate`, accuracy)
  - [x] ScreenSpot-v2 benchmark wired in with **click-in-bbox** as the primary metric
  - [x] same split / prompt / pixel budget / decoding / coordinate conversion for Base and SFT
  - [x] error taxonomy (`FORMAT_ERROR`, `GROUNDING_ERROR`, `OUT_OF_RANGE`, `AMBIGUOUS_OUTPUT`, `OTHER`)
  - [x] `max_pixels` resolution ablation (low / mid / high)
  - [x] `docs/m1_5_grounding_evaluation.md`
- [ ] M2 GUI Action / Trajectory SFT
- [ ] M3 GRPO
- [ ] M4 Reward Engineering
- [ ] M5 Online Agentic RL

---

> **M1 vs M1.5.** M1 built the training pipeline and reported
> `parse_success_rate`. M1.5 showed that number conflates *formatting* with
> *grounding* and split it into two layers. The two result tables below are
> **not** interchangeable — one is our own Aguvis held-out slice (no bounding
> boxes, distance metrics only) and the other is the external ScreenSpot-v2
> benchmark (click-in-bbox). More detail in
> [`docs/m1_5_grounding_evaluation.md`](docs/m1_5_grounding_evaluation.md).

---

## Milestone 1: GUI Grounding SFT

```
input   a screenshot + "Click the search button"
output  click(x=0.7310, y=0.1240)
```

Coordinates are **normalized to `[0, 1]`**. Only `click` is modelled; the
action space is deliberately frozen at one operation.

**Why grounding first?** Everything else in a GUI agent depends on it. A
planner that decides *what* to do is useless if the model cannot point at the
thing it decided to interact with, and RL for GUI agents is impossible without
the verifiable reward that a parsed coordinate provides. Grounding is also the
cheapest task to get a real signal from: the target is ~20 tokens, evaluation
is deterministic, and mistakes are unambiguous.

Two design rules follow from that and hold for the whole repository:

* **One action representation, everywhere.** `src/gui_post_training/actions.py`
  is used by data prep, label construction, evaluation, and (later) rewards.
  It is never re-implemented inside a script.
* **Never trust the framework's default masking.** See
  `docs/m1_gui_grounding.md` §8.

---

## Environment

Verified on:

| package | version |
|---|---|
| Python | 3.10.19 |
| PyTorch | 2.5.1+cu118 |
| transformers | 4.57.1 |
| datasets | 4.0.0 |
| accelerate | 1.14.0 |
| peft | 0.19.1 |
| qwen-vl-utils | 0.0.14 |
| Pillow | 10.4.0 |

Install:

```bash
pip install -e ".[dev]"
```

> **Note on peft/torchao.** `peft >= 0.19` refuses to build a LoRA layer when a
> `torchao < 0.16` distribution is present in the environment (`peft` raises
> `ImportError` instead of falling back). On this machine `torchao 0.9.0` was
> preinstalled and `torchao >= 0.16` cannot be imported on torch 2.5.1, so
> `torchao` was uninstalled. If you hit the same error, either upgrade
> `torchao` to a version your torch supports or remove it.

---

## Data

Source: **[`smolagents/aguvis-stage-1`](https://huggingface.co/datasets/smolagents/aguvis-stage-1)**
(the community re-release of `xlangai/aguvis-stage1`), which is ~200 GB across
8 subsets and ships only a `train` split. We never download all of it.

`scripts/prepare_aguvis_subset.py`:

1. downloads only the **first parquet shard** per requested subset
   (`--max-shards-per-subset`) instead of streaming, so the subset is
   reproducible and the download is bounded (~1 GB by default);
2. keeps only rows whose action is a single `click` — `double_click`, `drag`,
   `right_click`, `scroll`, `type`, ... are dropped, because M1 models one
   operation only;
3. splits **by screenshot** before expanding a row's turns into samples, so the
   same image can never appear in both train and validation;
4. writes images to disk plus a JSONL manifest in the canonical schema.

Source row → canonical record:

```jsonc
// Aguvis row
{"images": [<screenshot>],
 "texts": [{"user": "Click on 'More'", "assistant": "click(x=0.337, y=0.6483)"}],
 "source": "omniact"}

// canonical record (data/aguvis_grounding/train.jsonl)
{"image": "images/000042.png",
 "instruction": "Click on 'More'",
 "action": {"type": "click", "x": 0.337, "y": 0.6483},
 "metadata": {"source": "aguvis:omniact", "original_id": "omniact-000042-0",
              "width": 1440, "height": 900, "has_bbox": false}}
```

`image` is relative to the directory containing the JSONL, so the subset stays
movable. Aguvis Stage-1 has **no bounding boxes**; `has_bbox: false` is
recorded explicitly.

Default command (1564 train / 309 validation samples from
`omniact,ricoig16k,ui_refexp`):

```bash
python scripts/prepare_aguvis_subset.py \
    --subset omniact,ricoig16k,ui_refexp \
    --max-samples 2000 --val-size 300 --seed 42 \
    --output-dir data/aguvis_grounding
```

| flag | meaning |
|---|---|
| `--subset` | comma-separated dataset configs |
| `--split` | source split to read (default `train`); the train/val split is made locally |
| `--max-samples` | target number of *training* samples |
| `--val-size` | target number of *validation* samples |
| `--seed` | sampling + split seed |
| `--output-dir` | where `train.jsonl`, `validation.jsonl`, `images/` go |

---

## Training

### 1. Inspect one sample end-to-end

Do this first. It prints the raw record, the image size, the rendered prompt,
the token counts, and a token-level table of what is masked vs. what is
supervised, ending with the supervised tokens decoded back to text:

```bash
python scripts/inspect_sample.py \
    --dataset-path data/aguvis_grounding/train.jsonl --index 0
```

The last section must read exactly:

```
decoded   : 'click(x=0.0681, y=0.0670)<|im_end|>\n'
```

If it contains the instruction or the system prompt, the masking is broken and
training will optimise the wrong tokens.

### 2. Smoke training

```bash
./scripts/train_sft.sh smoke
```

8 optimizer steps over 32 samples, ~15 s on this machine. It proves that
forward, backward, optimizer step and checkpoint saving all work.

Measured:

```
trainable params: 14,966,784 || all params: 3,769,589,760 || trainable%: 0.3970
{'loss': 1.3104, 'grad_norm': 4.0418, 'epoch': 0.06}
{'loss': 0.9271, 'grad_norm': 0.9519, 'epoch': 0.50}
{'train_runtime': 13.3, 'train_loss': 1.0090, 'epoch': 0.5}
```

Any extra argument is forwarded to the trainer, and config values can be
overridden without editing YAML:

```bash
./scripts/train_sft.sh smoke --set max_steps=3 --set max_samples=8
```

### 3. Full run

```bash
./scripts/train_sft.sh full
```

1 epoch over all 1564 samples (196 optimizer steps at
`per_device_train_batch_size=1 × gradient_accumulation_steps=8`).

Measured on one 103 GB CUDA device: **24 min**, `train_loss` 0.675
(first logged loss 1.029 → last 0.628), 0 samples dropped for exceeding
`max_length`.

### Config

All hyperparameters live in `configs/sft/*.yaml`; nothing important is
hard-coded in Python. The two files differ only in scale — the smoke config
uses fewer samples, fewer steps, a smaller pixel budget, and `bf16: false` so
it also runs without a GPU:

| | `..._smoke.yaml` | `..._grounding.yaml` |
|---|---|---|
| `max_samples` / `max_steps` | 32 / 8 | all / -1 (1 epoch) |
| `min_pixels` / `max_pixels` | 3136 / 401408 | 3136 / 1003520 |
| `max_length` | 1024 | 3072 |
| `bf16` | false | true |
| LoRA `r` / `alpha` | 8 / 16 | 16 / 32 |
| `learning_rate` | 1e-4 | 1e-4 |

`max_pixels` is the knob that matters most: it bounds how many tokens one
screenshot becomes, which drives memory, step time *and* grounding precision.
See `docs/m1_gui_grounding.md` §4.

### Outputs

Every run writes into its own experiment directory:

```
outputs/
├── exp001_grounding_sft_smoke/        smoke run
│   ├── config.yaml                    the exact config that produced the run
│   ├── train_metrics.json             loss history + summary
│   ├── checkpoint/                    final LoRA adapter + processor
│   ├── checkpoint-8/                  intermediate checkpoint
│   ├── eval_base/                     evaluator run on the base model
│   │   ├── eval_results.json
│   │   └── predictions.jsonl
│   └── eval_sft/                      evaluator run on the 8-step adapter
└── exp002_grounding_sft/              full run (1 epoch)
    ├── config.yaml
    ├── train_metrics.json
    ├── checkpoint/                    the adapter evaluated below
    ├── checkpoint-196/
    ├── eval_base/
    └── eval_sft/
```

`outputs/` and `data/` are gitignored; checkpoints are never committed.

---

## Evaluation

There are **two evaluators** and they answer different questions:

| | `eval_grounding.py` | `eval_screenspot.py` |
|---|---|---|
| data | Aguvis held-out | **ScreenSpot-v2** benchmark |
| ground truth | a single click point | a **bounding box** |
| primary metric | `point_accuracy@t` | `click_in_bbox_accuracy` |
| comparable to literature | no | yes |

```bash
# Aguvis held-out (distance metrics only - Aguvis ships no boxes)
python -m gui_post_training.eval_grounding \
    --model-name-or-path Qwen/Qwen2.5-VL-3B-Instruct \
    --adapter-path outputs/exp002_grounding_sft/checkpoint \
    --dataset-path data/aguvis_grounding/validation.jsonl \
    --output-dir outputs/eval_aguvis/m1_sft \
    --max-new-tokens 24 --min-pixels 3136 --max-pixels 1003520

# ScreenSpot-v2 (click-in-bbox)
python -m gui_post_training.eval_screenspot \
    --model-name-or-path Qwen/Qwen2.5-VL-3B-Instruct \
    --adapter-path outputs/exp002_grounding_sft/checkpoint \
    --dataset-path data/screenspot_v2/all.jsonl \
    --output-dir outputs/eval_screenspot/m1_sft \
    --max-new-tokens 24 --min-pixels 3136 --max-pixels 1003520
```

Drop `--adapter-path` to evaluate the raw base model. Everything else stays
identical, which is the point: the two models are compared through exactly the
same prompt, pixel budget, decoding and coordinate conversion.

### Two layers of metrics

Both evaluators report the same two bundles, because a single number cannot
separate *formatting* from *grounding*:

| layer | metric | question |
|---|---|---|
| **protocol** | `strict_parse_rate` | does the output obey `click(x=0.1234, y=0.5678)`? |
| **grounding** | `tolerant_point_extract_rate` | can any point be recovered at all? |
| | `point_accuracy@{0.05,0.10}`, `mean_coordinate_error` | how far off is it? |
| | `click_in_bbox_accuracy` | did it land on the element? |

The protocol layer uses `actions.try_parse_action` (strict — the whole string
must be one canonical action). The grounding layer uses
`evaluation.parsing.extract_point_tolerant`, which reads whatever point-like
output the model produced, in normalized / 0–1000 / pixel space, and **refuses**
when the output contains several disagreeing points.

### Results: Aguvis held-out (309 samples)

`max_new_tokens=24`, greedy, `min_pixels=3136 / max_pixels=1003520`. No
bounding boxes, so correctness is a distance to the annotated click point.

| model | `strict_parse_rate` | `tolerant_point_extract_rate` | `point_accuracy@0.05` | `point_accuracy@0.10` | `mean_coordinate_error` |
|---|---|---|---|---|---|
| base | 0.023 | 0.634 | 0.372 | 0.411 | 0.197 |
| M1 SFT (1 epoch) | **1.000** | **1.000** | **0.560** | **0.725** | **0.130** |

### Results: ScreenSpot-v2 (1272 samples — the benchmark)

Same decoding settings. Correctness is **click-in-bbox**.

| model | `strict_parse_rate` | `tolerant_point_extract_rate` | **`click_in_bbox_accuracy`** | `point_accuracy@0.05` | `point_accuracy@0.10` |
|---|---|---|---|---|---|
| base | 0.137 | 0.978 | **0.640** | 0.582 | 0.703 |
| M1 SFT (1 epoch) | **1.000** | **1.000** | 0.382 | 0.362 | 0.658 |

Split by platform, which is where the story is:

| model | mobile (501) | desktop (334) | web (437) |
|---|---|---|---|
| base | 0.661 | 0.611 | 0.638 |
| M1 SFT | 0.515 | 0.356 | 0.249 |

**These two tables do not agree, and that is the finding.** In-distribution
(Aguvis) SFT improves a lot; on the external benchmark it *regresses* by 26
points. See [`docs/m1_5_grounding_evaluation.md`](docs/m1_5_grounding_evaluation.md)
for the analysis — in short, the base model is already a strong grounder
(spiky: median error 0.027 when it is right), and SFT on 1564 mostly-mobile
Aguvis samples taught the output contract while smoothing away precision,
especially on the platforms least represented in the training data.

Reading the metrics honestly:

* `strict_parse_rate` saturates almost immediately — it measures format
  adoption only.
* `point_accuracy@t` / `click_in_bbox_accuracy` track real grounding, and they
  are what a longer or better-matched run has to move.
* `mean_coordinate_error` is **only comparable at equal extraction rates**. The
  base model's Aguvis error under M1's old strict-only evaluator was 0.985
  averaged over *one* parsed sample; with tolerant extraction it is 0.197 over
  196. Never quote it without the sample count.

---

## ScreenSpot-v2

Aguvis has no bounding boxes, so it can only be scored with distance
thresholds — a proxy that is not comparable to published results.
[ScreenSpot-v2](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) is the
standard single-step GUI grounding benchmark: 1272 instructions over mobile
(501), desktop (334) and web (437) screenshots, each with a ground-truth box.

```bash
python scripts/prepare_screenspot_v2.py --output-dir data/screenspot_v2
```

Produces `data/screenspot_v2/{all,mobile,desktop,web}.jsonl` in the same
canonical schema, with `metadata.bbox` normalized to
`[x_min, y_min, x_max, y_max]`.

**The source `bbox` is `[x, y, width, height]` in pixels** for all three splits
— easy to get wrong, because mobile rows like `[223, 78, 601, 593]` look like
they could be `[x1, y1, x2, y2]`. We verified it against the independent
FiftyOne release `Voxel51/ScreenSpot-v2` (whose boxes are normalized
`[x, y, w, h]`): 200/200 sampled rows match exactly, and every box is validated
against the real image dimensions. A wrong format would not crash — it would
silently report a low, plausible accuracy.

**Correctness is click-in-bbox**, not a distance threshold:

```
x_min <= x_pred <= x_max   and   y_min <= y_pred <= y_max
```

This is better than a threshold because it is semantic (any click on the
element counts), size-aware (a 30 px icon and a 600 px card are not held to the
same absolute tolerance) and comparable to the literature.

## Error taxonomy

Every failure in `error_cases.jsonl` carries one of five hand-checkable
categories, each decided by a single test on data already in
`predictions.jsonl`:

| category | condition |
|---|---|
| `FORMAT_ERROR` | no point could be recovered from the output |
| `OUT_OF_RANGE` | a point was found but its coordinates are not legal |
| `AMBIGUOUS_OUTPUT` | the output contains several disagreeing points |
| `GROUNDING_ERROR` | a point was recovered but missed the target |
| `OTHER` | unclassifiable (no box *and* no measurable distance) |

No LLM judge is involved. On box-free data (Aguvis) the distance criterion
stands in for the box test, so the taxonomy stays useful there instead of
dumping everything into `OTHER`.

ScreenSpot-v2 (1272) / Aguvis held-out (309):

| category | base SS | SFT SS | base Aguvis | SFT Aguvis |
|---|---|---|---|---|
| `FORMAT_ERROR` | 27 | 0 | 111 | 0 |
| `GROUNDING_ERROR` | 430 | 786 | 69 | 85 |
| `OUT_OF_RANGE` | 1 | 0 | 0 | 0 |
| `AMBIGUOUS_OUTPUT` | 0 | 0 | 2 | 0 |
| `OTHER` | 0 | 0 | 0 | 0 |
| correct | **814** | 486 | 127 | **224** |

## Resolution ablation

Only `max_pixels` changes between the three runs — dataset, seed, LoRA config,
learning rate, epochs and coordinate representation are identical, and each
config is diff-checked against the M1 config to prove it.

| tier | `max_pixels` | image tokens / sample | peak GPU | throughput | `train_loss` |
|---|---|---|---|---|---|
| `exp003_grounding_lowres` | 147 456 (384²) | 178 | 8.51 GB | 1.46 samples/s | 0.692 |
| `exp004_grounding_midres` | 589 824 (768²) | 702 | 9.21 GB | 1.23 samples/s | 0.640 |
| `exp005_grounding_highres` | 1 327 104 (1152²) | 1400 | 10.99 GB | 0.90 samples/s | 0.682 |

```bash
python -m gui_post_training.train_sft --config configs/sft/ablation_res_low.yaml
```

Qwen2.5-VL uses **dynamic resolution**, so these are pixel *budgets*, not
square resizes: each screenshot is smart-resized to fit the budget while
preserving aspect ratio, and the LLM consumes one token per 2×2 patch group
(`n_tokens = grid_h * grid_w / 4`).

ScreenSpot-v2 accuracy, all evaluated on the same stratified 450-sample subset
(150 per platform). `n=450` ⇒ SE ≈ 0.02, so gaps under ~0.045 are noise:

| tier | `max_pixels` | image tokens | **click-in-bbox** | `point_accuracy@0.05` |
|---|---|---|---|---|
| low | 147 456 | 178 | 0.231 | 0.216 |
| mid | 589 824 | 702 | 0.311 | 0.329 |
| high | 1 327 104 | 1400 | 0.349 | 0.349 |
| *M1 model (ref)* | *1 003 520* | *1066* | *0.373* | *0.364* |
| ***base model (ref)*** | *1 003 520* | *1066* | ***0.622*** | *0.558* |

**Resolution matters, but saturates.** low → mid is +0.080 (≈3.6 SE, clearly
real); mid → high is +0.038 (≈1.7 SE, within noise); and the 1 003 520 reference
sits slightly *above* the high tier, so there is no evidence that going past
~1000 image tokens helps. The cost keeps rising though — 7.9× the tokens,
1.3× the memory and 1.6× the wall-clock from low to high. See
`docs/m1_5_grounding_evaluation.md` §5.5.

Note that even the high tier stays well below the base model on this
benchmark — resolution is not what is holding the SFT models back.

---

## Tests

```bash
python -m pytest tests -q
```

85 tests, no model weights required (only the ~11 MB processor config, which is
cached after the first download).

| file | covers |
|---|---|
| `tests/test_actions.py` | parse/serialize round-trip, determinism, malformed input, `[0, 1]` validation, normalization, lenient extraction |
| `tests/test_dataset.py` | canonical schema load/save round-trip, malformed records, Aguvis row → canonical conversion, message construction, the `max_pixels` footgun |
| `tests/test_collator.py` | **assistant-only masking** (decoded supervised tokens, masked image tokens, masked instruction tokens), prompt-only encoding, batch padding, vision-tensor concatenation |
| `tests/test_parsing.py` | tolerant extraction across all supported formats and coordinate spaces; **refusals** (no candidate, out-of-range, ambiguous), Qwen box → centre, canonical output unchanged |
| `tests/test_metrics.py` | the two layers stay independent (well-grounded + badly-formatted scores 0 on protocol, 1.0 on grounding), error taxonomy mapping, distance-only fallback |

---

## References

These projects were read before writing any code. Nothing is vendored; only
ideas and small, well-understood techniques were borrowed.

**`huggingface/smol2operator`** — the closest structural ancestor.

* Two-phase GUI training recipe (Phase 1 = grounding, Phase 2 = agentic): M1
  here is our Phase 1, and the M2/M3 split follows their staging.
* Action normalization into `click(x=..., y=...)` with **normalized**
  coordinates — their ablation (normalized beat pixel coordinates) is why we
  did not experiment with the pixel system at all.
* Their collator's core idea — encode the assistant turns separately, then mask
  everything that is not an assistant turn. We use a different mechanism
  (prompt-length masking instead of subsequence search, which does not survive
  Qwen2.5-VL's dynamic `<|image_pad|>` expansion) but the objective is theirs.
* Their released `smolagents/aguvis-stage-1` is the dataset we consume.

**`xlang-ai/aguvis`** — the data.

* Stage-1 grounding structure: screenshot / instruction / action triples, with
  several grounding turns sharing one screenshot. We expand those rows into one
  canonical sample per turn.
* Coordinates already normalized to `[0, 1]`, which we keep as-is.
* Their stage-1 recipe uses full fine-tuning with DeepSpeed; we deliberately
  chose LoRA instead, because M1 is about understanding the pipeline, not
  training infrastructure.

**`GUI-Libra/GUI-Libra`** — Qwen2.5-VL / Qwen3-VL SFT structure.

* Illustrates building Qwen-VL multimodal messages per turn and masking
  per-turn. We took the *idea* of per-turn masking but implemented it with a
  single prompt/full-text difference, which is easier to verify by decoding the
  supervised tokens back to text.
* Confirms the practical hyperparameters for Qwen2.5-VL GUI SFT (LoRA on the
  language-model projections, lr ~1e-5..1e-4, cosine schedule).

**`ritzz-ai/GUI-R1`** — read for the future, not used in M1.

* Their reward functions are the reason `actions.py` exists as a standalone
  module: a rule-based reward is just `extract_action()` + a distance or
  point-in-box test. When M3/M4 arrive, the parser and the coordinate contract
  are already in place and do not need to change.
* Their GRPO setup (verl/EasyR1) is explicitly *not* adopted here — M1 stays
  on plain `transformers.Trainer`.

---

## Non-goals (for now)

Not implemented on purpose: DPO/PPO/GRPO, AndroidWorld or any emulator, GUI
execution/automation, planner/actor/observer frameworks, WebArena, vLLM
serving, Ray, verl, DeepSpeed/FSDP, multi-node training, large-scale data
downloads, and any re-implementation of `Trainer`.

If it is not needed for `screenshot -> click` grounding SFT, it is not here.
