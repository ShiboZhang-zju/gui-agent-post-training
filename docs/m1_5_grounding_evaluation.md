# M1.5 — Grounding Evaluation & Ablation

**Question this milestone answers:** did the M1 SFT run teach the model to
*find* GUI elements, or only to *format* its answer?

M1 reported `parse_success_rate = 0.02` for the base model and `1.00` after SFT.
That number cannot be read as "the base model grounds 2% of elements", and this
document explains why, what we built to separate the two effects, and what the
measurements actually showed.

---

## 1. Why "Base = 2%" does not mean "Base grounds 2%"

`parse_success_rate` was computed with `actions.parse_action`, which requires the
whole output to be exactly one canonical action:

```
click(x=0.7310, y=0.1240)
```

For that to succeed, the model must do **two independent things**:

1. **Visual grounding** — locate the element the instruction refers to.
2. **Output protocol compliance** — emit the answer in our syntax, in
   normalized `[0, 1]` coordinates.

`parse_action` returns failure for a model that gets (1) perfectly right but
(2) wrong. And that is precisely what the base model does. Its actual outputs on
ScreenSpot-v2:

```
gold: click(x=0.3142, y=0.1083)
base: click(x=729, y=49)          <- absolute pixels, not normalized
base: click(x=692, y=170)
base: click(x=25,  y=169)
```

`729` is rejected by `validate_action` because it lies outside `[0, 1]`. So the
2% measured **format adoption**, and told us almost nothing about grounding.
Any conclusion of the form "SFT improved grounding from 2% to 100%" would have
been wrong.

The fix is not to loosen the parser — the strict parser is what a rule-based
reward will use in M3/M4 and must stay strict. The fix is to **measure the two
capabilities separately**.

---

## 2. Strict parser vs. tolerant extractor

Two different tools, two different questions. Both live in the repo and are
never mixed up:

| | `actions.parse_action` | `evaluation.parsing.extract_point_tolerant` |
|---|---|---|
| used for | training targets, rewards | **evaluation only**, never training |
| accepts | the whole string is one `click(x=.., y=..)` | any point-like fragment |
| rejects | prose, extra text, wrong action type, out-of-range | nothing point-like |
| reports | protocol compliance | where the model pointed |
| on ambiguity | failure (by design) | returns `AMBIGUOUS`, refuses to guess |

`extract_point_tolerant` handles the formats a VLM naturally produces:

```python
click(x=0.71, y=0.23)          # action call
(0.71, 0.23)                   # bare tuple
{"x": 0.71, "y": 0.23}         # JSON object
{"point": [710, 230]}          # JSON point
[710, 230]                     # bare list
<|box_start|>(100,200),(300,400)<|box_end|>   # Qwen2.5-VL box -> centre
```

across three coordinate spaces — `normalized [0,1]`, `normalized [0,1000]` and
`pixel` — and returns a normalized `(x, y)` plus the space it chose, so every
number can be audited.

### Two design constraints

**No ground truth is consulted.** The extractor's only inputs are the model
output and the screenshot's width/height. Deciding "these numbers must be
pixels" by looking at the gold point would make the metric circular.

**No guessing on ambiguity.** If the output contains several points that
disagree, it returns `AMBIGUOUS` rather than picking one. Reporting "we could
not decide" is an honest measurement; silently choosing flattering data is not.

### The coordinate-frame calibration (a real trap)

"Pixel coordinates" raises the question: pixels of *which* image? The model
never sees the original screenshot — the processor smart-resizes it first, so a
2360×1640 screenshot may be fed to the vision tower at 840×448.

We settled it with a pilot run (base model, 60 ScreenSpot-v2 samples) instead of
guessing, resolving every pixel answer twice:

| reference frame for pixel answers | click-in-bbox |
|---|---|
| original screenshot size | 1/60 = **1.7%** |
| **processed (post-resize) size** | 38/60 = **63.3%** |

A 37× difference. The model emits coordinates in the frame of the image it was
actually shown, which is the only thing it *could* do — the original resolution
is never presented to it. `evaluation/runner.py` therefore returns the processed
size from `image_grid_thw`, and both evaluators resolve pixel answers against it.

This single calibration is the reason the base model's grounding ability became
visible at all.

---

## 3. ScreenSpot-v2 and why click-in-bbox is the right metric

Aguvis Stage-1 has **no bounding boxes**, so it can only be scored with a
distance threshold against a single gold point. That is a proxy, and a
threshold-dependent one: "within 0.05 of the annotated click" is not the same
claim as "clicked the button".

ScreenSpot-v2 is the standard single-step GUI grounding benchmark: 1272
instructions over mobile (501), desktop (334) and web (437) screenshots, each
with a ground-truth bounding box. Correctness is unambiguous:

```
x_min <= x_pred <= x_max   and   y_min <= y_pred <= y_max
```

This is strictly better than a distance threshold because:

* it is **semantic** — any click on the target element counts, which is what
  actually matters for an agent;
* it is **size-aware** — hitting a 30 px icon and a 600 px card are not held to
  the same absolute tolerance;
* it is **comparable** — it is the number the literature reports, so our results
  can be checked against published ones.

We keep `point_accuracy@0.05/0.10` and `mean_coordinate_error` as *secondary*
diagnostics (on ScreenSpot the "gold point" is the bbox centre, which is only a
representative point). They are reported, never as the headline.

### Data preparation gotcha

`scripts/prepare_screenspot_v2.py` reads `OS-Copilot/ScreenSpot-v2`, where
`bbox` is **`[x, y, width, height]` in pixels** for all three splits. This is
easy to get wrong: mobile rows like `[223, 78, 601, 593]` look like they could
be `[x1, y1, x2, y2]`, and only the desktop/web rows (`[910, 78, 44, 34]`) give
it away.

We verified it against an independent release, `Voxel51/ScreenSpot-v2`, whose
FiftyOne `action_detection.bounding_box` is `[x, y, w, h]` in *normalized*
units:

```
pixel bbox [223, 78, 601, 593] on a 2360x1640 screenshot
  -> [223/2360, 78/1640, 601/2360, 593/1640]
  == [0.0944915, 0.0475610, 0.2546610, 0.3615854]
  == Voxel51's bounding_box, exactly
```

We additionally cross-checked 200 mobile samples programmatically (200/200
match) and validate every box against the real image size, clamping the handful
of annotations that overshoot by a pixel or two.

A wrong bbox format would not crash — it would silently report a low, plausible
accuracy. That is exactly the kind of bug worth spending an hour on.

---

## 4. Resolution: how `max_pixels` drives everything

Qwen2.5-VL uses **dynamic resolution**. It does not resize every screenshot to
one fixed square; it *smart-resizes* each one so that

* the total pixel count lands inside `[min_pixels, max_pixels]`,
* the aspect ratio is preserved,
* height and width are multiples of 28 (`patch_size=14` × `merge_size=2`).

The image then becomes a grid of 14×14 patches, and the language model consumes
one token per **2×2 group** of patches:

```
n_image_tokens = grid_h * grid_w / merge_size**2
```

So the token cost per sample is governed almost entirely by `max_pixels`, which
cascades into four things at once:

| | effect of raising `max_pixels` |
|---|---|
| visual tokens | grows ~linearly → longer sequences |
| GPU memory | vision-tower activations + attention grow with token count |
| training throughput | falls roughly linearly in the token count |
| grounding precision | improves, especially for **small targets** |

The last row is why this is not a free choice. A 30 px icon in a 2360×1640
screenshot becomes ~13 px at a 1000×700 rendering and ~5 px at a 400×280 one.
At 5 px the element barely survives the patch grid, and no amount of training
will recover it. Conversely, paying for full resolution on a task whose targets
are large is wasted compute.

Measured token cost for the three ablation tiers (mean over 120 samples):

| tier | `max_pixels` | Aguvis tokens | ScreenSpot tokens |
|---|---|---|---|
| low | 147 456 = 384² | 178 | 179 |
| mid | 589 824 = 768² | 698 | 716 |
| high | 1 327 104 = 1152² | 1346 | 1632 |
| *(M1 config)* | *1 003 520* | *1066* | *1240* |

These correspond roughly to the ~384 / ~768 / ~1152 visual sizes, but expressed
as a *pixel budget* rather than a hard square resize, so aspect ratio is
preserved and mobile/desktop/web screenshots are all handled sensibly.

---

## 5. Results

All numbers below were actually measured. Decoding is greedy,
`max_new_tokens=24`, `min_pixels=3136`, and `max_pixels` matches each model's
training budget.

### 5.1 What the two layers say

**Aguvis held-out (309 samples, no bounding boxes):**

| model | `strict_parse_rate` | `tolerant_point_extract_rate` | `point_accuracy@0.05` | `point_accuracy@0.10` | `mean_coordinate_error` |
|---|---|---|---|---|---|
| base | 0.023 | 0.634 | 0.372 | 0.411 | 0.197 |
| M1 SFT | **1.000** | **1.000** | **0.560** | **0.725** | **0.130** |

**ScreenSpot-v2 (1272 samples, click-in-bbox):**

| model | `strict_parse_rate` | `tolerant_point_extract_rate` | **`click_in_bbox_accuracy`** | `point_accuracy@0.05` | `mean_coordinate_error` |
|---|---|---|---|---|---|
| base | 0.137 | 0.978 | **0.640** | 0.582 | 0.122 |
| M1 SFT | **1.000** | **1.000** | 0.382 | 0.362 | 0.122 |

The headline of M1 was "parse rate 0.02 → 1.00". The tolerant layer shows what
that number was hiding: **the base model was already recovering a usable point
in 97.8% of ScreenSpot samples and landing it inside the target box 64% of the
time.** It was never a 2% grounder.

### 5.2 Did SFT improve grounding, or only formatting?

**Both — but on different data, and not in the direction M1 implied.**

*Formatting: unambiguously yes, and it is essentially free.*
`strict_parse_rate` goes 0.137 → 1.000 on ScreenSpot and 0.023 → 1.000 on
Aguvis. This is what the training signal actually optimises, since the loss
only ever sees canonical `click(x=..., y=...)` strings.

*Grounding, in-distribution: yes.* Aguvis held-out `point_accuracy@0.05`
improves 0.372 → 0.560.

*Grounding, external benchmark: no — it got worse.* ScreenSpot click-in-bbox
drops 0.640 → 0.382.

So the honest decomposition is:

> **SFT bought complete protocol compliance and a large in-distribution gain,
> but it did not transfer: on the external benchmark it cost 26 points of
> grounding accuracy.**

### 5.3 Why the regression, and why it is not a measurement artefact

Three checks say this is real:

**1. It tracks the training distribution.** Split by platform on ScreenSpot:

| model | mobile (501) | desktop (334) | web (437) |
|---|---|---|---|
| base | 0.661 | 0.611 | 0.638 |
| M1 SFT | 0.515 | 0.356 | 0.249 |

The base model is uniform. The SFT model is best on mobile and worst on web —
and Aguvis Stage-1 is overwhelmingly *mobile* screenshots (1080×1920). The
damage is largest exactly where the training data is thinnest.

**2. It is not a coordinate-space bug.** The SFT model emits normalized
coordinates, which are frame-independent, so no conversion can be blamed. Both
models were evaluated by the same code path, and the pixel-frame calibration
that the base model depends on was validated at 63.3% vs 1.7%.

**3. The error distributions differ in kind, not just in mean.** Mean
coordinate error is nearly identical (0.122 vs 0.122), but the shapes are not:

| | base | M1 SFT |
|---|---|---|
| median error | **0.027** | 0.068 |
| p90 error | 0.406 | 0.287 |
| mean error when correct | 0.026 | 0.058 |
| mean error when wrong | 0.306 | 0.162 |
| hits / misses | 814 / 430 | 486 / 786 |

The base model is **spiky**: when it works it is very precise (median 0.027),
and when it fails it fails completely (0.31). The SFT model is **smoothed**:
its median is worse (0.068) but its failures are less catastrophic (0.16). That
is the classic signature of fitting a small dataset — the model has partly
replaced "look at this specific screenshot" with "predict where such things
usually are". It also carries a larger horizontal bias (mean dx +0.027 vs
+0.009).

**Caveat, stated plainly:** this is one training run on 1564 Aguvis samples
with one LoRA configuration. It shows that *this* SFT run did not transfer. It
does not show that GUI grounding SFT cannot transfer — a larger and more
platform-diverse training set is the obvious next experiment, and the fact that
in-distribution accuracy rose a lot says the pipeline learns.

### 5.4 Error taxonomy

ScreenSpot-v2 (1272) / Aguvis held-out (309):

| category | base SS | SFT SS | base Aguvis | SFT Aguvis |
|---|---|---|---|---|
| `FORMAT_ERROR` | 27 | 0 | 111 | 0 |
| `GROUNDING_ERROR` | 430 | 786 | 69 | 85 |
| `OUT_OF_RANGE` | 1 | 0 | 0 | 0 |
| `AMBIGUOUS_OUTPUT` | 0 | 0 | 2 | 0 |
| `OTHER` | 0 | 0 | 0 | 0 |
| correct | **814** | 486 | 127 | **224** |

The base model's 111 Aguvis `FORMAT_ERROR`s are the entire M1 story — outputs
that were correct-but-unreadable. After SFT that category goes to zero and
every remaining failure is a genuine grounding miss, which is a much healthier
failure mode to iterate on.

Two things worth noting about the base model's ScreenSpot outputs:

* 1068 of 1244 extracted points were pixel-space, 174 normalized. A further 2
  were read as 0–1000 — the only samples where both readings were impossible
  for the image size.
* 6 outputs in the 60-sample pilot were literally `click(x=0.1234, y=0.5678)`,
  i.e. the model **copied the example out of the system prompt**. Those parse
  perfectly and score zero on grounding. A protocol-only metric rewards them.

### 5.5 Resolution ablation

Only `max_pixels` varies. Dataset, seed, LoRA, learning rate, epochs and
coordinate representation are identical; each config is diff-checked against the
M1 config to prove it.

| tier | `max_pixels` | image tokens | peak GPU | throughput | `train_loss` | **click-in-bbox** | SE |
|---|---|---|---|---|---|---|---|
| low | 147 456 (384²) | 178 | 8.51 GB | 1.46 /s | 0.692 | 0.231 | 0.020 |
| mid | 589 824 (768²) | 702 | 9.21 GB | 1.23 /s | 0.640 | 0.311 | 0.022 |
| high | 1 327 104 (1152²) | 1400 | 10.99 GB | 0.90 /s | 0.682 | 0.349 | 0.022 |
| *M1 model* | *1 003 520* | *1066* | *—* | *—* | *0.675* | *0.373* | *0.023* |
| *base (no SFT)* | *1 003 520* | *1066* | *—* | *—* | *—* | ***0.622*** | *0.023* |

Evaluated on the same stratified 450-sample ScreenSpot subset (150 per
platform); `n=450`, so SE ≈ 0.02 and differences below ~0.045 are not
meaningful.

**Resolution matters, but with diminishing returns.**

* low → mid is +0.080 (≈3.6 SE): **clearly real**. At 178 image tokens a 30 px
  icon survives as a handful of patches; the model cannot resolve it.
* mid → high is +0.038 (≈1.7 SE): suggestive but within noise.
* The M1 model (1 003 520) scores 0.373, slightly above high (0.349) — a
  0.024 gap, ~1 SE, i.e. **no evidence that pushing past ~1000 tokens helps**.
* Cost keeps rising: 178 → 1400 tokens is **7.9× the tokens, 1.3× the memory
  and 1.6× the wall-clock**, for a gain that is mostly realised by the mid tier.

Per-platform, even the high tier keeps the Aguvis fingerprint
(mobile 0.480, desktop 0.360, web 0.207), reinforcing §5.3: resolution is not
what is holding the SFT models back on this benchmark.

### 5.6 What we would conclude

1. **The M1 "2% → 100%" result measured format adoption, not grounding.** The
   base model grounds at 64% on ScreenSpot-v2.
2. **SFT taught the protocol completely and improved in-distribution
   grounding, but degraded out-of-distribution grounding** on this one run.
3. **Resolution is a real but saturating factor**; ~700–1100 image tokens is
   the useful range here, and the low tier is clearly too coarse.
4. **The next experiment is data, not resolution or more steps** — the
   regression is concentrated on the platforms Aguvis under-represents.

None of this was visible before the two-layer split, which is the whole point
of the milestone.
