# XAI visualization, quantitative evaluation, and grounded reports

This package explains the **already trained** DINOv3 BRISC2025 classifier in `artifacts/models/four_class_primary_full.pt`: the validation-selected conservative four-class model (`A3_partial_finetune_conservative_mri`, seed 123, epoch 11, full `complete_model_state_v2` checkpoint, never the compact delta). It does not retrain the model or change weights, splits, augmentation, or the classification head.

**Gate.** `python -m xai verify-checkpoint` must reproduce the notebook's held-out test result on the fixed 990-image cleaned test set: accuracy 0.955556, macro F1 0.952511, the same predictions with eager attention. Every quantitative command refuses to run without a passing `checkpoint_verification.json` for the SHA-256 of the checkpoint loaded now. Images, the validation partition and the pHash components come from the cleaned cohort (`xai/cohort.py`). The code refuses to continue if the manifest or split fingerprint differs from the training notebook's.

Classes: `glioma_tumor`, `meningioma_tumor`, `no_tumor`, `pituitary_tumor`.

## What was implemented

| Method | Name in code | Role |
|--------|----------------|------|
| ViT Grad-CAM | `gradcam` | Primary. Configurable transformer block. CLS and register tokens removed. Patch grid from model config. |
| Chefer Transformer Attribution | `chefer_attribution` | Primary relevance method. **AttnLRP is not implemented** on HuggingFace DINOv3 (fused attention, no LRP rules). |
| Integrated Gradients | `integrated_gradients` | Primary input attribution. Zero / mean / blur baselines. Saves convergence delta, steps, positive and negative maps. Combined map is **positive evidence only**. |
| Occlusion sensitivity | `occlusion` | Signed ΔP. Positive = masking **decreases** target probability (supportive region). |
| Attention rollout | `attention_rollout` | Supplementary. Residual identity + row normalization. **Not class-specific, not causal.** |
| Last-layer attention | `last_layer_attention` | Supplementary only. Per-head, mean, max. |
| Vanilla input gradient | `vanilla_gradient` | The former salience / saliency maps are this algorithm. Not a second major method. |
| Random attribution | `random_baseline` | Reference floor. Uniform i.i.d. on the 14×14 patch grid, seeded by crc32 of the input. |
| Center bias | `center_bias_baseline` | Reference floor. Image-independent Gaussian at the image center, σ = 0.25 × 224 px. |

Method lists live in one place, `xai/methods/__init__.py`: `PRIMARY_METHODS`, `SUPPLEMENTARY_METHODS`, `REFERENCE_BASELINES`, and `REPORTER_METHODS` (= `PRIMARY_METHODS`). The paper tables, CLI, explainer server, `run_pipeline.py` and the reporter all read these lists.

## Evaluation protocol (values to quote in the paper)

**Input and masks.** The DINOv3 processor resizes each image straight to 224×224 (no center crop) and applies ImageNet mean/std. BRISC masks are resized to 224×224 with nearest-neighbour interpolation, so mask pixels and input pixels are aligned. Attribution maps are bilinearly upsampled to 224×224 and min-max normalized per map.

**Grad-CAM.** It uses the output hidden states of encoder block 10 (0-indexed), the 11th of 12 blocks, which feeds the final block. Patch tokens of the last block receive no gradient because the head reads only the CLS token. The DINOv3 token order is [CLS, 4 registers, 196 patches]. Indices 0–4 are dropped and the 196 remaining tokens are reshaped row-major to 14×14. The code raises an error if the token count is not 1 + registers + 14×14. Channel weights are the target-logit gradient averaged over patch tokens, followed by ReLU. `relu_applied` is recorded, and `variant: hirescam` (token-wise gradient × activation) is available.

**Occlusion.** Patch and stride are chosen on validation (`occlusion_settings.json`). Edge windows are added so every pixel is covered. With the `zero` fill, the patch is set to 0.0 in normalized space, which is the ImageNet mean colour (0.485, 0.456, 0.406), not black. With the `blur` fill, the patch is replaced by the same region of a Gaussian-blurred copy of the input (11×11 kernel, σ = 5, reflect padding, in normalized space; the kernel of the RISE reference code). The score is the target-class softmax probability. Overlapping windows are averaged. Patch, stride and fill are chosen on a class-stratified validation subset and frozen in `occlusion_settings.json` before test.

**Insertion / deletion.** Describe this in the paper as a *Petsiuk-style protocol with an explicitly defined mean-colour substrate*. Do not describe it as an exact reproduction of Petsiuk et al. The protocol below was fixed before any results were viewed. The CLI has no switch for the score or the substrates.
- Pixels are ranked by attribution in descending order, with a stable raster tie-break, and split into 20 nearly equal steps covering all 50,176 pixels.
- Deletion replaces pixels with 0.0 in normalized space, which is the processor mean colour (0.485, 0.456, 0.406), not black. Insertion starts from the Gaussian-blurred input (11×11, σ = 5).
- The score is the target-class **softmax probability**.
- AUC is the trapezoid over the fraction of pixels changed, from 0 to 1. All three RGB channels are replaced together.
- The full protocol, including `prespecified: true`, the kernel size and σ, is written to `{split}_summary.json → insertion_deletion_protocol`.
- **Step sensitivity.** `python -m xai idel-steps` recomputes both AUCs at 20, 50 and 100 steps on a fixed class-stratified subset: the first 25 validation images per class, sorted by filename. It reports per-method means, rankings, Kendall τ against 20 steps, and the per-image Spearman correlation. The main tables use 20 steps either way. If the rankings change, report the sensitivity next to them.

**Pointing Game expectation vs. center baseline.** `pointing_game_chance` is the fraction of the image covered by the mask. That is the *expected Pointing Game hit rate of a peak placed uniformly at random*. It is not the chance level for the center-bias baseline, which is evaluated as its own method row (`center_bias_baseline`). Rows also include `pointing_game_minus_chance`.

**Random reference.** Each image gets 20 independent random maps (seeds 0–19, combined with the input's crc32). Every metric is averaged over the 20 maps, and the per-image SD is stored (`*_sd_over_seeds`, `random_repeats`).

**Dice / IoU threshold.** For each method, candidates {0.1, …, 0.9} are applied after min-max normalization (binarize at ≥ t). The threshold with the highest mean Dice is kept (ties go to the lower threshold). Selection uses the first 20 tumor images per class that have a non-empty mask in the **validation partition used for model selection**. Test masks are never read. `threshold_selection.json` stores the checkpoint SHA, and a file selected with another checkpoint is refused. This paper uses one fixed development split. Under cross-validation, thresholds must be re-selected inside each training fold and applied only to that fold's held-out data.

**Statistics (`xai/stats.py`).** Images are not independent, because near-duplicate slices share a pHash component.
- `{split}_method_ci.csv` and `{split}_per_class_ci.csv`: class-stratified **pHash-component cluster bootstrap**. Within each class, whole components are resampled with replacement (2000 resamples, seed 0, 95% percentile interval). A component spanning classes counts once, under its majority class.
- `{split}_paired_tests.csv`: all pairs among the four primary methods and the two reference baselines (15 pairs).
  - Continuous metrics (Dice, IoU, relevance mass, insertion/deletion AUC, tumor-region drop): per-image differences are averaged within each component, then tested with a two-sided Wilcoxon signed-rank test on the component means.
  - Pointing Game (hit/miss): cluster-aware paired sign-flip permutation on component sums. It is exact for ≤ 16 non-zero components, otherwise 20,000 Monte Carlo draws with seed 0. Discordant counts are reported, plus an exact McNemar p that ignores clusters, for reference only.
  - Holm correction is applied within a family defined as *all method pairs for one metric on one split*. It is named in the `holm_family` column.
  - Each row also has the cluster-bootstrap CI of the mean difference.
- Localization metrics use only tumor images with a valid mask. `{split}_summary.json → mask_counts` gives the number of such images and components, so do not assume a count.
- **Wording for the paper:** the intervals capture variation across image-similarity groups. Patient identifiers are not available, so they are not patient-level uncertainty.

**Sanity checks.** `python -m xai sanity` runs Adebayo et al. cascading model-parameter randomization with the verified checkpoint:
- The sample is prespecified: the first 3 validation images per class, sorted by filename, including no_tumor (12 images).
- Randomization seeds are fixed at 0, 1 and 2.
- All four primary methods are tested with the same configs as the evaluation (frozen occlusion settings, IG with 32 steps).
- Stages: classifier head, then blocks 11 down to 0. Spearman rank correlation and SSIM against the trained-model map are reported at every stage, overall (`aggregate`) and per class (`aggregate_by_class`), with every image × seed run in `per_run`.
- The target-class change, noise, and intensity checks run on the first image.
- Runtime is about 1.5–2 h on an RTX 3050 Ti, mostly occlusion.

**Reproducibility.** Every evaluation writes `{split}_run_manifest.json`, which is also embedded in `{split}_summary.json`. It records:
- the model id and revision, checkpoint path, SHA-256 and metadata
- the class mapping and the full processor config
- the cohort manifest and split fingerprints, with partition and component counts
- package versions, CUDA, GPU and the code commit
- every seed
- the insertion/deletion and statistics protocols, thresholds, and method configs

`python -m xai run-manifest` writes the same record on its own.

**Lucent / Deep Dream (supplementary only).** These belong in the supplementary material. They show what maximally activates a unit; they are not anatomical or clinical evidence, so the manuscript must not attribute anatomical structures or diagnostic features to them.
- Lucent uses Lucent's FFT parameterization: 1/f scaling, ImageNet colour decorrelation, sigmoid, standard transformations, Adam lr 0.05, and **512 steps**. Each target is run with ≥ 3 random restarts.
- `*_stability.json` reports:
  - pixel Spearman and SSIM across restarts
  - DINOv3 CLS-embedding cosine across restarts
  - activation mean, std, and coefficient of variation
  - target probability
  - a convergence flag, set when the activation changes by less than 2% over the last 10% of steps
- `paper_ready` is true only with ≥ 3 restarts, ≥ 512 steps, and every restart converged. Smoke runs, which use 16 steps, are never paper-ready.

## Shared interface

Every method accepts `(model, pixel_values, target_class, checkpoint_info, config, optional mask)` and returns an `ExplanationResult` with raw attribution, min-max normalized map, classes, probabilities, dimensions, config, runtime, and warnings. Empty, constant, or non-finite maps raise.

## Masks and localization

Official BRISC masks live under `segmentation_task/{train,test}/masks/` with the same basename and a `.png` suffix. Set `BRISC_MASK_ROOT` if they are elsewhere.

If masks are absent, Dice / IoU / pointing game / relevance mass are recorded as `MASK_UNAVAILABLE`. They are **not invented**. Insertion / deletion AUC and sanity tests still run.

Thresholds are selected on the **validation partition** of the cleaned cohort and frozen before official test evaluation. `python -m xai mask-audit` counts the test images with a valid mask (file present, non-empty, same size as the image). The cleaned test set has 851 tumor images. Report the audited count, not an assumed one.

No-tumor images never receive tumor Dice or IoU.

## LLM report modes

1. **structured** — class probabilities, metrics, method names. No images in the payload.
2. **multimodal** — original MRI + selected XAI overlays + the same structured fields.

Do not claim the model received images unless `request_manifest.json` lists those files in `images_in_actual_payload`.

Outputs are **model explanation summaries**, not clinical radiology reports. Clinician evaluation is not available; see `reports/clinician_form.md`.

Automated tests **never** call the real API. Offline generation uses a deterministic template labeled `offline_template_not_llm`.

## Commands

```text
python -m xai verify-checkpoint
python -m xai mask-audit --split test
python -m xai run-manifest
python -m xai explain-one --image PATH
python -m xai explain-method --image PATH --method gradcam
python -m xai explain-all --image PATH
python -m xai evaluate-subset --limit 8
python -m xai evaluate-test --primary-only
python -m xai occlusion-sensitivity --limit 8
python -m xai idel-steps --split validation --per-class 25
python -m xai sanity --per-class 3
python -m xai lucent --iters 512 --restarts 3
python -m xai deepdream --restarts 3
python -m xai figures
python -m xai tables
python -m xai report-structured --image PATH
python -m xai report-multimodal --image PATH
python -m xai evaluate-reports
python -m xai regenerate-tables
python -m xai smoke
```

Real LLM generation (requires `OPENAI_API_KEY` from the existing environment setup):

```text
python -m xai report-structured --image PATH --real
python -m xai report-multimodal --image PATH --real
```

Official test evaluation (after validation threshold freeze):

```text
python -m xai evaluate-subset --split validation --primary-only
python -m xai evaluate-test --primary-only
```

The cleaned cohort is read from `BRISC_CLEAN_ROOT` (default `C:\Users\darji\Downloads\BRISC_2025_classification_cleaned`). Setting `BRISC_DATA_ROOT` switches back to the legacy uncleaned folders. Do not do that for paper numbers.

## Tests

```text
python -m pytest tests
```
