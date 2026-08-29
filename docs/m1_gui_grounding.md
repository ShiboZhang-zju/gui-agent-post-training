# Milestone 1 — GUI Grounding SFT

**Task.** Given a screenshot and a short instruction, emit one click:

```
screenshot + "Click the search button"  ->  click(x=0.7310, y=0.1240)
```

This document explains *how* that is implemented in this repository and, more
importantly, *why each step looks the way it does*. It is written to be read
top-to-bottom next to the code.

Numbers quoted below were measured on this machine with
`Qwen/Qwen2.5-VL-3B-Instruct` and the subset produced by
`scripts/prepare_aguvis_subset.py` (1564 train / 309 validation samples).

---

## 0. The pipeline at a glance

```
data/aguvis_grounding/train.jsonl          canonical records
  -> GroundingSFTDataset.__getitem__       src/gui_post_training/dataset.py
       load_image()                        PIL screenshot, RGB
       build_messages()                    multimodal chat template messages
       encode_grounding_example()          src/gui_post_training/collator.py
         build_full_text()                 apply_chat_template over all turns
         build_prompt_text()               same, minus the assistant turn
         processor(text=..., images=...)   -> input_ids, pixel_values, image_grid_thw
         labels[:, :len(prompt)] = -100    assistant-only loss
  -> MultimodalSFTDataCollator             pad + concat vision tensors
  -> transformers.Trainer                  src/gui_post_training/train_sft.py
```

---

## 1. How GUI SFT differs from ordinary text SFT

| | text SFT | GUI grounding SFT (this repo) |
|---|---|---|
| input | a token string | a token string **plus an image tensor** |
| batch keys | `input_ids`, `labels` | + `pixel_values`, `image_grid_thw` |
| sequence length | bounded by the text | dominated by the **image**, and it varies per sample |
| target | free-form prose | a **fixed, machine-parsable** string |
| collator | generic padding | must additionally concat vision tensors *and* keep them aligned with `image_grid_thw` |
| truncation | safe | **not** safe (see §3) |

Three consequences drive most of the design:

1. **Padding cannot be delegated blindly.** `pixel_values` for Qwen2.5-VL is a
   flat `[total_patches, patch_dim]` tensor; `image_grid_thw` records how to
   split it per image. Padding is therefore *concatenation* for the vision
   tensors and *right-padding* for `input_ids`
   (`MultimodalSFTDataCollator.__call__`).
2. **Memory is dominated by the image**, not by the instruction. See §4.
3. **The target must be exactly reproducible**, because it is scored by a
   parser, not by a human or a BLEU score. See §6.

Most GUI SFT bugs are not "the model does not learn"; they are
"the loss is computed over the screenshot instead of the action". That is why
§8 exists and why it is covered by `tests/test_collator.py`.

---

## 2. How a screenshot reaches the VLM

`GroundingSFTDataset.__getitem__` (`src/gui_post_training/dataset.py`) performs
three steps per sample:

```python
image = load_image(example)                      # PIL, forced to RGB
messages = build_messages(example, image, system_prompt)
encoded = encode_grounding_example(self.processor, messages, image, self.max_length)
```

`build_messages` produces the *Qwen2.5-VL chat-template message list*, not a
string:

```python
[{"role": "system",    "content": [{"type": "text",  "text": system_prompt}]},
 {"role": "user",      "content": [{"type": "image", "image": <PIL.Image>},
                                   {"type": "text",  "text": instruction}]},
 {"role": "assistant", "content": "click(x=0.7310, y=0.1240)"}]
```

Two details that matter:

* **The image stays a PIL object inside the message list.** The processor is
  what converts it into tensors; we never hand-write the
  `<|vision_start|><|image_pad|><|vision_end|>` placeholder ourselves.
* **The assistant content is `serialize_action(example.action)`, never the raw
  dataset string.** Aguvis ships 2–4 decimals (`click(x=0.337, y=0.6483)`);
  training always targets the canonical 4-decimal form so the model sees one
  single formatting.

Then, inside `encode_grounding_example`
(`src/gui_post_training/collator.py`):

```python
full_text = build_full_text(processor, messages)      # includes the answer
inputs    = processor(text=[full_text], images=[image], return_tensors="pt")
```

`processor(...)` returns `input_ids` (with the `<|image_pad|>` placeholder
already expanded to the right number of tokens), `pixel_values` and
`image_grid_thw`.

---

## 3. What the Qwen2.5-VL processor actually does

`AutoProcessor` bundles three objects:

| part | role |
|---|---|
| `Qwen2VLImageProcessorFast` | **smart-resize** the screenshot to the pixel budget, split it into 14×14 patches, and flatten them into `pixel_values` |
| `Qwen2TokenizerFast` | turn the templated string into `input_ids` |
| chat template | turn the message list into the `<|im_start|>...` string |

Concretely, for the 1080×1920 screenshot `data/.../images/000000.png`:

```
max_pixels=401408   -> image_grid_thw [[1, 60, 32]] ->  480 image tokens
max_pixels=1003520  -> image_grid_thw [[1, 94, 52]] -> 1222 image tokens
no budget (default) -> image_grid_thw [[1,138, 78]] -> 2691 image tokens
```

**Patch → token conversion.** The processor reports a *grid* of 14×14 patches,
but the language model consumes one token per **2×2 group** of patches
(`merge_size = 2`):

```
n_image_tokens = grid_t * grid_h * grid_w / merge_size**2
```

This is exactly why `pixel_values.shape[0]` (1920 patches) is 4× the number of
`<|image_pad|>` tokens (480) — a discrepancy that looks like a bug the first
time you see it.

### Why we never use the processor's `truncation=True`

`processor(text=..., images=..., truncation=True, max_length=N)` truncates the
**token stream only**. `pixel_values` still describes the full image, so the
number of `<|image_pad|>` tokens implied by `image_grid_thw` no longer matches
what is in `input_ids`. The model then raises a confusing shape error deep in
the attention code.

Instead `encode_grounding_example` returns `None` for over-long samples:

```python
if max_length is not None and seq_len > max_length:
    return None
```

and `MultimodalSFTDataCollator` filters those out
(`train_sft.py` reports `num_skipped_samples`). Dropping one sample is cheap;
silently corrupting the batch is not.

### A real footgun we hit

`AutoProcessor.from_pretrained(model, min_pixels=None, max_pixels=401408)`
**ignores both values** in transformers 4.57 — the screenshot silently costs
2691 tokens instead of 480. `dataset.build_processor()` therefore only forwards
the keys that are actually set, and `tests/test_dataset.py::
test_processor_pixel_budget_is_actually_applied` asserts on the resulting
`image_grid_thw` (not on the attribute, which can look correct while the resize
config is not).

---

## 4. Why `max_pixels` is the main trade-off knob

`max_pixels` is a budget in **raw image pixels**, and it affects three things at
once:

* **Memory / step time.** Vision-tower activation and attention cost both scale
  with the number of image tokens. Going from `max_pixels=401408` to
  `1003520` multiplies image tokens by ~2.5×.
* **Grounding precision.** A small icon in a 1080×1920 screenshot occupies ~30
  px. Downscaling to 840×448 makes it ~12 px — still visible, but a 0.01 error
  in normalized coordinates is 4 px at that scale, so the resolution floor
  directly caps achievable accuracy.
* **Sequence length**, hence `max_length`, hence how many samples get dropped.

There is no universally correct value. This repo uses:

| config | `max_pixels` | `max_length` | intent |
|---|---|---|---|
| `..._grounding_smoke.yaml` | 401 408 (512·28²) | 1024 | prove the pipeline runs |
| `..._grounding.yaml` | 1 003 520 (1280·28²) | 3072 | quality-oriented run |

`min_pixels` matters in the opposite direction: it stops tiny crops from being
upscaled into a huge token count.

`scripts/inspect_sample.py` prints `image_grid_thw` and the resulting token
count for one sample, which is the fastest way to sanity-check a new budget.

---

## 5. Why coordinates are normalized to `[0, 1]`

Aguvis already ships normalized coordinates, and we keep them. Reasons:

1. **Resolution independence.** The same action is valid at 1080×1920,
   1440×900, or after any `max_pixels` resize. Pixel coordinates would have to
   be re-derived for every screenshot size — and would break the moment the
   processor resizes the image (which it always does).
2. **Compact tokenization.** `0.7310` tokenizes to a handful of digit tokens
   (`0`, `.`, `7`, `3`, `1`, `0`); `936` is the same order of magnitude, but
   larger magnitudes increase the chance of malformed outputs and of the model
   drifting outside the legal range.
3. **Range-checkable.** Any value outside `[0, 1]` is *definitionally* wrong,
   so the parser can reject it outright. This is exactly what catches the base
   model's pixel-coordinate outputs (§10).
4. **Comparable errors.** `mean_coordinate_error` and `point_accuracy@t` are
   meaningful across datasets with different screen sizes.

`actions.normalize_coordinate(value, size)` implements the pixel → normalized
conversion (quantized and clamped) for data sources that do *not* ship
normalized coordinates. It is not needed for Aguvis, but it is part of the
contract for later milestones and is unit-tested.

---

## 6. Why the action representation must be frozen

The model's output is not read by a human — it is read by
`actions.parse_action` / `actions.extract_action`, and later (M3/M4) by
rule-based reward functions. Those three consumers must agree byte-for-byte.

`src/gui_post_training/actions.py` fixes:

```
click(x=<4 decimals>, y=<4 decimals>)
```

and enforces:

* **Deterministic serialization.** `quantize_coordinate` uses
  `Decimal` + `ROUND_HALF_UP`, not `round()` or f-string formatting. Python's
  `round(0.00015, 4)` is `0.0001` (the double is just below the tie) while the
  decimal value is a tie; a parser and a serializer that disagree here produce
  training targets the model can never reproduce exactly.
* **Strict parsing for data** (`parse_action`, whole string must be one
  action) and **lenient extraction for model output** (`extract_action`, finds
  the first valid `click(...)` in free-form text). Conflating the two would
  either accept garbage labels or fail on chatty generations.
* **Range validation.** `validate_action` rejects anything outside `[0, 1]` and
  any non-`click` type, so `double_click` / `drag` / `right_click` rows from
  Aguvis are dropped during data prep rather than taught to a model that is
  only supposed to click.

The parser lives in its own module — never inside the evaluation script —
precisely so that "what we train on" and "what we score" cannot drift apart.

---

## 7. Building the multimodal chat template

`build_full_text` / `build_prompt_text` in `collator.py` call
`processor.apply_chat_template`. For our system prompt and sample #0 the two
strings are:

```
prompt (what the model sees at inference)
<|im_start|>system
You are a GUI grounding assistant. ... click(x=0.1234, y=0.5678).<|im_end|>
<|im_start|>user
<|vision_start|><|image_pad|><|vision_end|>Click on the arrow_backward icon<|im_end|>
<|im_start|>assistant

full text (what we train on) = prompt + "click(x=0.0681, y=0.0670)<|im_end|>\n"
```

Note that `build_prompt_text` takes the **whole** conversation and drops the
last turn, while `render_prompt_only` takes a list that must *not* contain an
assistant turn and raises if it does. That guard exists because accidentally
applying both truncations silently removes the user turn — a bug that produced
a prompt with no image and no instruction while still "working".

---

## 8. Assistant-only loss masking

This is the correctness-critical step.

Strategy: render **two** strings from the same messages and let their
*difference* define the supervised region.

```python
full_text   = apply_chat_template(messages,      add_generation_prompt=False)
prompt_text = apply_chat_template(messages[:-1], add_generation_prompt=True)

inputs     = processor(text=[full_text],   images=[image], return_tensors="pt")
prompt_len = processor(text=[prompt_text], images=[image], return_tensors="pt").input_ids.shape[1]

labels = inputs.input_ids.clone()
labels[:, :prompt_len] = -100
```

Why this is safe:

* Both strings contain the **same** image placeholder and are fed the **same**
  image, so both expand `<|image_pad|>` to the same token count. Hence
  `full_ids[:prompt_len] == prompt_ids` exactly.
* Everything before `prompt_len` — system prompt, instruction, *all* image/pad
  tokens — is masked.
* The supervised suffix is `click(x=0.0681, y=0.0670)<|im_end|>\n`. Training on
  the end-of-turn token is deliberate: it is what makes the model stop
  generating instead of rambling.

We verify rather than assume: `build_prompt_text` raises if `full_text` does
not start with `prompt_text`, and `tests/test_collator.py` asserts that the
decoded supervised tokens equal the canonical action, that all
`<|image_pad|>` positions are masked, and that the supervised count is small
(21 of 573 tokens for a real sample).

> The image is processed twice per sample to obtain `prompt_len`. Reusing the
> already-computed `pixel_values` would require re-deriving the merge-size
> arithmetic by hand; for this codebase we chose the version that is obviously
> correct over the one that is ~2× faster at preprocessing.

### Why not TRL's `DataCollatorForCompletionOnlyLM`

TRL's collator locates the answer by matching a **fixed token-id sequence** for
the response template. That does not survive Qwen2.5-VL: the number of
`<|image_pad|>` tokens changes per sample, and the response template's token
boundary depends on what precedes it.

More broadly, the installed TRL is **0.8.6**, which predates multimodal SFT
entirely:

* no `assistant_only_loss` / `completion_only_loss`;
* assumes a text-only dataset (`dataset_text_field` / `formatting_func`);
* would re-tokenize rows that already carry `pixel_values`.

So `train_sft.py` uses plain `transformers.Trainer` plus our own collator.
That is *not* a re-implementation of the training loop — it is
`Trainer(model, args, train_dataset, data_collator=...)`, with the only
non-default bits being `remove_unused_columns=False` (Trainer would otherwise
strip `pixel_values`) and `model.enable_input_require_grads()` (required for
LoRA + gradient checkpointing).

---

## 9. What LoRA actually trains

`train_sft.build_lora` uses PEFT with:

```yaml
target_modules: '^model\.language_model\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$'
```

The regex is anchored to `model.language_model` **on purpose**. Qwen2.5-VL's
vision tower has its own MLP named `gate_proj` / `up_proj` / `down_proj`, so a
plain suffix list like `["q_proj", "gate_proj", ...]` would silently attach
adapters to the vision encoder as well.

Measured on this repo (`r=8`, `alpha=16`):

```
trainable params: 14,966,784 || all params: 3,769,589,760 || trainable %: 0.3970
LoRA modules: 252  (= 36 layers x 7 projections)
adapters in the vision tower: 0
```

The vision tower and the embeddings stay frozen: Milestone 1 teaches a new
*output behaviour*, not a new visual representation.

A gradient-path check (run manually during development) confirms that after
`loss.backward()` all 252 `lora_B` matrices carry finite non-zero gradients
while `lora_A` gradients are exactly zero — the expected state at
initialization, since `B = 0` implies `dL/dA = 0`. Gradients do flow; the
`None of the inputs have requires_grad=True` warning emitted by
`torch.utils.checkpoint` on the first step refers to the embedding segment and
is benign here.

---

## 10. What Base → SFT is expected to learn

Run `scripts/inspect_sample.py` on a base model output and the failure mode is
immediately visible. On the validation subset the base `Qwen2.5-VL-3B-Instruct`
answers with **absolute pixel coordinates**:

```
gold=click(x=0.3142, y=0.1083)   raw='click(x=729, y=49)'      -> UNPARSED
gold=click(x=0.4997, y=0.4674)   raw='click(x=221, 392)'       -> UNPARSED
```

Those are rejected by `validate_action` because `729 > 1`. The base model is
not "bad at grounding" — it simply has not been told which coordinate system
or which function signature to use.

So the first thing SFT teaches is the **output contract**, and it does so fast.
Both runs below use the first 50 samples of
`data/aguvis_grounding/validation.jsonl`, greedy decoding,
`max_new_tokens=24`, `min_pixels=3136 / max_pixels=1003520`.

| model | `parse_success_rate` | `mean_coordinate_error` | `point_accuracy@0.05` | `point_accuracy@0.10` |
|---|---|---|---|---|
| base `Qwen2.5-VL-3B-Instruct` | 0.02 (1/50) | 0.985 (1 parsed) | 0.00 | 0.00 |
| SFT, 1 epoch (196 steps) | 1.00 (50/50) | 0.114 (50 parsed) | 0.60 | 0.78 |

Two further observations from the raw outputs:

* The base model returns the **same** point for different instructions on the
  same screenshot (`click(x=692, y=170)` for every "play icon" variant), i.e.
  it is not conditioning on the instruction at all.
* The 8-step smoke checkpoint already reached `parse_success_rate = 0.75` on an
  8-sample slice while `point_accuracy@0.05` was still 0.25 — format adoption
  is nearly free, spatial accuracy is what training time buys.

So read the two metric families separately:

* `parse_success_rate` measures *format* adoption and saturates almost
  immediately.
* `point_accuracy@t` measures *grounding* and is the number to optimise.
* `mean_coordinate_error` is only comparable **at equal `num_parsed`**. The
  base model's 0.985 is an average over one (wrong) parsed sample; the SFT
  model's 0.114 is over all 50. Never quote it without `num_parsed`.

Sample predictions from the trained model (`eval_sft/predictions.jsonl`):

```
Move to the duplicate order page   gold=(0.3142, 0.1083)  pred=(0.3092, 0.1000)  err=0.0097
click enter password text field    gold=(0.5000, 0.4042)  pred=(0.5000, 0.4092)  err=0.0050
Click on the play icon             gold=(0.4997, 0.4674)  pred=(0.5000, 0.4900)  err=0.0226
```

These are 50 held-out samples from our own Aguvis subset — **not** a standard
benchmark such as ScreenSpot. They are reported to show that the pipeline
yields a measurable, checkable improvement, nothing more.

`click_in_bbox_accuracy` is reported as `null` for this dataset: Aguvis
Stage-1 ships no bounding boxes, and fabricating a box around the click point
would make the metric trivially 100%. The evaluator only computes it when
every evaluated sample carries a real `metadata.bbox`.
