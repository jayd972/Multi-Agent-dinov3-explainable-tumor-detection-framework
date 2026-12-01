# XAI v2 audit

Status: **implemented and unit-tested; not yet run on the real cohort.** No v2 metric exists yet, and this
document reports none. Nothing here claims that any score changed. The legacy results in
`artifacts/reviewer_experiments/xai_full` are kept read-only as evidence. `xai.paper_config.guard_output`
refuses any write inside that tree. Every v2 output goes to `artifacts/reviewer_experiments/xai_v2`.

## Pipeline

```
verify-checkpoint  ->  v2-integrity  ->  v2-validate (IG steps, occlusion, LeGrad layers, thresholds)  ->  v2-test
                                          validation partition only             frozen settings, gated
```

| Stage | Module | Output under `xai_v2/` |
| --- | --- | --- |
| Checkpoint verification | `xai/verify.py` | `checkpoint_verification.json` |
| Image/mask integrity | `xai/integrity.py` | `integrity/integrity_{validation,test}.json`, `*_records.csv` |
| Validation selection | `xai/selection.py` | `selection/{ig_steps,occlusion_settings,legrad_layers,thresholds}.json` + per-image CSVs |
| Fingerprinted map cache, scoring | `xai/runner.py`, `xai/fingerprint.py` | `maps/<split>/<image>/<method>/fingerprint.json`, `<split>_checkpoint.csv` |
| Completeness gate | `xai/completeness.py` | `<split>_completeness_report.json` (written before any summary) |
| Summaries and statistics | `xai/summaries.py`, `xai/stats.py` | `<split>_overall.csv`, `_per_class.csv`, `_method_ci.csv`, `_paired_tests.csv`, `_image_level_ci.csv`, `_summary.json` |
| Orchestration | `xai/v2.py`, `xai/cli.py`, `scripts/run_xai_v2.py` | |

## 1. Mask and cohort integrity (`xai/integrity.py`)

The only pairing source is `cleaning_metadata/segmentation_manifest.csv`. No directory is searched. Each
of the following stops the run with `IntegrityError`:

- a duplicate `split+stem`, `stem`, mask path or classification path in the manifest;
- a tumor image with no manifest row, or a `no_tumor` image with one;
- a manifest split, stem, class or classification path that differs from the cohort row;
- a binarized mask whose foreground count differs from the manifest. The BRISC mask PNGs are 8-bit greyscale
  with soft, anti-aliased edges: all 3600 have intermediate values. The manifest describes the binarized mask:
  its `mask_foreground_pixels` equals the number of pixels >= 128 for 3600/3600 masks, and the number of
  pixels > 0 for none of them. Foreground is therefore `value >= 128` at native resolution, followed by a
  nearest-neighbour resize of the binary mask (`xai.integrity.binarize_mask`);
- a segmentation image path other than `segmentation_task/<split>/images/<stem>.*`, or a mask path other
  than `segmentation_task/<split>/masks/<stem>.png`;
- a classification image SHA-256 that differs from either manifest (`clean_manifest`, `segmentation_manifest`);
- a segmentation image SHA-256 that differs from the manifest, or manifest flags reporting a non-identical image;
- decoded pixels that differ between the classification image and the segmentation image. The arrays are
  compared directly, because the manifest's pixel-hash definition could not be reproduced. The two manifest
  pixel hashes must also be equal to each other;
- a mask SHA-256, mode or size that differs from the manifest, or an image size that differs from the mask size;
- a mask that is not 8-bit, binarized values that differ from the manifest, or an empty foreground;
- a missing or non-`phash_` component id. Images are never treated as their own component;
- a pHash component that spans classes;
- paper counts other than 990/851 (test) and 515/372 (validation), or a set of test manifest rows that is not
  exactly the set of test tumor images.

`load_image` and `load_mask` recheck the SHA-256 every time a file is read. The legacy display-only
`xai.masks.find_mask_for_image` now raises `AmbiguousMaskError` when more than one distinct file matches a stem.

## 2. Fingerprints and cache safety (`xai/fingerprint.py`, `xai/runner.py`)

A map's identity is the SHA-256 of the canonical JSON of these fields:

- checkpoint SHA-256;
- image SHA-256;
- target class;
- model id and revision;
- processor settings;
- method name;
- the complete resolved method config (defaults merged with the selection);
- code version, as the SHA-256 of every `xai/**/*.py`;
- cohort fingerprint (clean manifest, split, and `segmentation_manifest` SHA-256);
- threshold-file fingerprint.

A metric row adds the mask SHA-256 and the metric protocol to that identity.

- A saved map is reused only if its stored identity equals the recomputed one, field by field. A checkpoint
  SHA match alone is never enough.
- A resumed run (including `--only-missing-maps`) recomputes every row's fingerprint. It skips an image only
  if every method's `run_fingerprint` matches, and otherwise recomputes it.
- Rejected maps are cached together with their status. `METHOD_FAILED` is never cached.
- Changing any `xai/*.py` file invalidates every cached map and every selection file, by design.

## 3. Completeness gate (`xai/completeness.py`)

The gate is evaluated after the loop. Its report is written before any table, and the run raises
`CompletenessError` unless every check passes:

- the expected 990 images and 851 tumor images are present;
- every tumor record has a verified mask;
- the image set matches the cohort exactly;
- there are no duplicate image/method rows;
- every evaluated method has exactly one row per image;
- no row is `METHOD_FAILED`;
- every status is known;
- every rejected map carries an explicit reason (`status`, plus a non-empty `status_detail`);
- **rejection cap:** no required method rejects more than `MAX_REJECTION_RATE` = 5% of images. The cap is
  declared in `xai/paper_config.py` and recorded in `FROZEN_SETTINGS.json` before the test run. Rejections
  of supplementary methods are reported but not capped;
- every OK row has a finite, non-constant map;
- no required metric is missing or non-finite on OK rows (`deletion_auc` and `insertion_auc` for all images;
  `dice`, `iou`, `pointing_game` and `mass_inside` for tumor images);
- no image failure is left unresolved.

A CUDA failure appends to `<split>_failures.jsonl` and stops the run. Rerunning the same command resumes it.
`REJECTED_ZERO_GRADIENT` stops the run at once, because it points to a structural fault. Rejected maps are
never scored. Each method's metrics use its OK maps, and the tables state `n_valid_maps` and the rejection
counts. Paired tests use the images where both maps are OK, and report the number of excluded images per pair.
Every rejection is listed in `<split>_rejected_maps.csv`. Methods are never dropped from the saved
comparison. Integrated Gradients becomes a supplementary method only by the validation rule in section 7.

## 4. Chefer correction (`xai/methods/rollout.py`; `xai/methods/chefer.py` deleted)

Comparison with the official code (`hila-chefer/Transformer-Explainability`):

- `baselines/ViT/ViT_LRP.py::compute_rollout_attention` adds the identity, leaves row normalization commented
  out, and computes `joint = all_layer_matrices[i].bmm(joint)`. Later layers therefore multiply on the left.
- The CVPR 2021 `transformer_attribution` method uses `cam = grad * attn_cam`, where `attn_cam` is the
  **LRP relevance** of each attention map from `relprop`. It then takes `clamp(min=0).mean(heads)`.
- HuggingFace DINOv3 has no LRP rules, so exact CVPR 2021 Chefer attribution (and AttnLRP) cannot be
  implemented here.

The method is renamed `gradient_weighted_attention_rollout`, and its config sets `exact_chefer_cvpr2021: false`
and `attnlrp: false`. Formula (raw softmax attention instead of LRP relevance, no row normalization, later
layers on the left):

```
Abar_l = mean_heads( clamp_min( dS/dA_l * A_l , 0 ) );  M_l = Abar_l + I;  R = M_{L-1} @ ... @ M_0
map = R[CLS, patch tokens],  S = target logit
```

This update equals the self-attention rule `R <- R + Abar R` of Chefer, Gur & Wolf (ICCV 2021) with raw
attention. The old implementation multiplied in the reversed order and row-normalized. `attention_rollout`
(Abnar & Zuidema) now uses the same left-multiplication and keeps its row normalization, as the official
baseline does.

Tests: `test_rollout_product_multiplies_later_layers_on_the_left` uses non-commuting 2x2 matrices that tell the
two orders apart. `test_gradient_weighted_rollout_matches_formula` checks the method against an independent
computation on a toy ViT.

## 5. LeGrad (`xai/methods/legrad.py`)

The implementation follows the paper (Bousselham et al., ICCV 2025, Eqs. 3-9) and the official
`LeWrapper.compute_legrad_clip`. For each included layer l:

```
s_l = head(final_norm(mean over all tokens of block-l output))[target]
E_l = mean_heads mean_query_rows ReLU(ds_l / dA_l)
```

The CLS column and the 4 register columns are dropped, leaving 196 = 14x14 patches. The layer signals are
averaged, upsampled bilinearly and min-max normalized. The official code sums over layers; min-max makes
the sum and the mean identical.

Adaptation to DINOv3:

- the CLIP read-out `ln_post(.) @ proj` is replaced by the model's own read-out, `classifier(backbone.norm(.))`;
- token means and query rows cover all 201 tokens.

The target is the predicted class. The start layer is chosen on validation from {11, 10, 9, 8, 6, 4, 0}
(last 1, 2, 3, 4, 6, 8 and 12 blocks). The official default is -2 (start layer 10). Every included layer is
recorded in `layers_included`.

Tests:

- an independent re-implementation of the definition matches the method's output;
- token-column removal, 4x4 and 14x14 grids, finiteness and determinism are checked;
- on the real checkpoint, `layers_included == [10, 11]`, 196 patches, a 14x14 grid and 201 query rows.

## 6. Grad-CAM (`xai/methods/gradcam.py`)

- The block is always 10. There is no block fallback: an out-of-range block raises. Zero patch gradients raise
  `REJECTED_ZERO_GRADIENT` and stop the run.
- The ReLU is always applied (`relu=False` is refused), and there is no signed-CAM fallback. An all-zero
  ReLU map is `REJECTED_CONSTANT_MAP`.
- The token layout must be 1 CLS + 4 registers + 196 patches on a 14x14 grid. `load_context` asserts the
  paper layout on the real model before any run.
- HiResCAM is a separate optional method (`hirescam`), included with `--with-optional`.

## 7. Integrated Gradients (`xai/methods/integrated_gradients.py`)

- Path points are alpha_k = (k/m)^p, with p = 1 (`uniform`) or p = 3 (`power3`, denser near the baseline,
  where the pilot found the logit changes fastest). The trapezoidal rule uses the actual unequal intervals:
  w_0 = (alpha_1 - alpha_0)/2, w_k = (alpha_{k+1} - alpha_{k-1})/2, w_m = (alpha_m - alpha_{m-1})/2.
  The weights sum to 1, and for p = 1 they reduce to 1/2m at the ends and 1/m inside. The score is the
  target logit.
- Baselines: `zero` (0 in normalized space, i.e. the processor mean colour), `mean` (the image's per-channel
  mean) and `blur` (Gaussian blur of the image).
- **Completeness is checked first, on the full signed (C, H, W) tensor**, before channel aggregation or
  clipping. It passes when `|sum IG - (F(x) - F(x'))| <= 0.01 + 0.05 * |F(x) - F(x')|`, following the 5%
  guidance of Sundararajan et al. For each image the record saves:
  - the absolute residual;
  - the normalized residual `|residual| / (|F(x) - F(x')| + atol/rtol)`, whose denominator is protected
    when F(x) = F(x'); the rule is equivalently normalized residual <= rtol;
  - the plain relative residual (None when F(x) = F(x')).

  A map outside the tolerance is `REJECTED_IG_COMPLETENESS`.
- Only after completeness passes is the main map extracted: the positive part of the per-pixel sum over
  channels. Negative evidence is saved separately as `negative_map`. A map with no positive evidence is
  `REJECTED_NO_POSITIVE_SUPPORT`.
- **Validation selection** uses 25 pHash components per class (100 validation images) and the grid
  baseline ∈ {zero, mean, blur} × schedule ∈ {uniform, power3} × m ∈ {32, 64, 128, 256}. Gradients are
  computed once on the finest grid (256), and coarser grids reuse its nested points, giving exactly the
  same result as a separate run. For each image and each grid point the record saves:
  - completeness (absolute and normalized residual);
  - positive support;
  - the Spearman correlation of the positive map at m against m/2, as a measure of map stability.
- **Rule** (`IG_CRITERION`): validity (completeness passes and positive support exists) must be at least
  95% of selection images, and the median Spearman correlation against m/2 must be at least 0.98. Among
  qualifying (baseline, schedule, m), choose the smallest m; break ties by higher validity, then lower median
  normalized residual. **If no configuration qualifies, Integrated Gradients is moved to supplementary
  results** (`ig_role: supplementary`, `criterion_met: false`) and evaluated with the highest-validity
  configuration. The validity rule is not weakened. As a supplementary method, its rejections do not count
  towards the gate cap.

## 8. Occlusion (`xai/methods/occlusion.py`)

- The score is the target **logit**. Probability saturates at P ≈ 1 in float32, which caused 184/990 constant
  maps in `xai_full` (88 glioma, 48 no_tumor, 32 pituitary, 16 meningioma).
- Edge windows guarantee that every pixel is covered; `coverage_min` is recorded and must be at least 1.
- The scored map is the positive part of the signed map; negative evidence is saved separately. An all-negative
  signed map is `REJECTED_NO_POSITIVE_SUPPORT` and is never min-max-normalized into positive evidence.
- Selection grid: patch sizes 8, 16, 24 and 32, stride = patch/2, and fills "zero" (the processor mean colour,
  0 in normalized space) and Gaussian blur. That is 8 candidates on 25 pHash components per class.
- Criterion: the largest validation mean of (insertion AUC − deletion AUC). It needs no mask. A candidate
  whose validation rejection rate exceeds the 5% cap is ineligible (the same rule applies to the LeGrad start
  layer). `load_selection` verifies the checkpoint, cohort, code and processor
  fingerprints and the selection-set hash.

## 9. Validation selection (`xai/selection.py`)

- **Thresholds:** all 372 validation tumor masks, from `segmentation_task/train/masks`. The grid is 0.05–0.95
  in steps of 0.05; the rule is the largest mean Dice per method, ties to the lowest threshold. The random
  baseline's Dice is averaged over 20 seeds.
- **IG steps, occlusion and LeGrad:** a deterministic component-balanced sample. Per class, components are
  ordered by `sha256("xai_v2_selection:" + component)`, the first K = 25 are taken,
  and the first image id of each.
- Every file stores the exact selection set (ids, partition, label, component, image SHA, mask path, mask
  SHA), all candidate scores, the criterion and the choice.
- `thresholds.json` also stores the digest of each method config and the SHA-256 of the three upstream
  selection files. The final run refuses thresholds selected under different configs.
- Any record that is not from the validation partition, or any mask under `segmentation_task/test`, raises
  `LeakageError` before computation starts.
- A missing selection file, or a missing threshold for any method, stops the final run. The silent 0.5
  default is gone. The `smoke` command uses an explicit `SMOKE_ONLY_THRESHOLD` and is labelled as not a paper
  result.
- `v2-integrity` hashes the test masks only to verify them; they take no part in any selection.

## 10. Statistics (`xai/stats.py`)

- **Estimand:** θ = the mean over images of the paired per-image difference (A − B). The effect size is the
  sample θ.
- **CI:** a class-stratified cluster bootstrap of θ, resampling pHash components (2000 resamples, seed 0).
- **Test:** a two-sided sign-flip permutation of component sums of d. The statistic is |Σd| = n|θ|; the test is exact
  for up to 16 non-zero components and otherwise uses 20000 Monte Carlo draws, with p = (hits+1)/(draws+1).
- The Wilcoxon test on component means and the majority-class assignment are removed.
- Holm correction is applied within each metric family (all method pairs of one metric on one split).
- `tumor_region_confidence_drop` and `pointing_game_chance` are method-independent. They are reported once per
  image (`<split>_image_level_ci.csv`) and are refused as comparison metrics.
- Missing components, `image:` ids, mixed-class components and non-finite values raise `StatsInputError`.
  In the final summaries, the rows of rejected maps are removed first. Each pair is then compared on the
  images where both maps are valid (estimand: "mean over images where both maps are valid of (A − B)"),
  with `n_pairs` and `n_excluded_rejected_maps` reported. Outside this explicit complete-case mode, pairs
  evaluated on different images still raise.
- pHash components are image-similarity groups, not patients, so the intervals are not patient-level uncertainty.

## 11. Tests

`tests/test_xai_v2.py` (34 tests, synthetic data and toy models only) covers:

- manifest pairing, including duplicate, missing and wrong-path rejection;
- image, mask and pixel hash validation;
- binary and empty masks;
- missing and mixed pHash components;
- ambiguous legacy masks;
- that every fingerprint field and every cache variant invalidates the cache;
- rejection caching;
- the exact-cohort completeness gate;
- constant, NaN and empty map rejection;
- rollout multiplication order;
- the DINOv3 token layout;
- the LeGrad definition;
- the fixed Grad-CAM block and the absence of a signed fallback;
- trapezoidal IG and completeness;
- occlusion border coverage and the no-positive-support rejection;
- threshold leakage;
- the full selection chain with strict loading;
- the legacy output guard;
- the shared estimand and Holm correction;
- bad statistical inputs;
- three end-to-end synthetic runs (gate pass with resume and re-fingerprinting, CUDA failure then resume, and
  zero-gradient and completeness stops).

Later additions cover:

- soft-edge mask binarization at 128;
- the fixed class- and component-balanced pilot sample;
- localization restricted to tumor images;
- archive-not-delete outputs;
- unequal-interval trapezoid weights for `power3`, and nested IG matching separate runs;
- the protected normalized residual;
- the IG baseline/schedule comparison and the move to supplementary when nothing qualifies;
- the 5% cap and explicit rejection reasons;
- complete-case paired tests;
- reporting of a supplementary method's rejections;
- the freeze, which blocks reselection and allows only one test run.

Existing tests were updated for the renamed method, the strict thresholds, the strict components and the IG
completeness record. The full suite passes: 99 tests, 0 failures, 0 skipped. The real-checkpoint tests in
`tests/test_checkpoint_and_devices.py` also ran.

## 12. Development pilot (validation only; not for the paper)

`artifacts/reviewer_experiments/xai_v2/pilot_validation_200/` contains a fixed sample of 200 validation
images: 50 per class, one per pHash component, seed 0, salt `xai_v2_pilot_seed0`. The exact ids are in
`pilot_sample_ids.csv` and `pilot_sample.json`. Localization uses only the 150 tumor images, and
insertion/deletion uses all 200. Default settings were used with a development threshold of 0.5. Every
output carries `PILOT_NOT_FOR_PAPER.txt`. The pilot was used only to find pipeline faults:

- **IG:** 160/200 maps failed completeness with the zero baseline on a uniform 32-step path. The logit jumps
  near alpha = 0. This led to the baseline/schedule/step selection in section 7. In a 12-image quadrature
  study (`pilot_ig_quadrature_study.csv`), blur with 256 steps passed 11/12 under both schedules; the zero
  baseline passed at most 6/12.
- **Masks:** the soft-edge halo finding in section 1.
- **Gate:** an all-or-nothing rejection gate would have stopped on 1 occlusion map out of 200. This was
  replaced by the declared 5% cap.

No pilot number is a result, and no setting was taken from pilot metrics.

## 13. Freeze, run-once test and no-delete outputs

- `v2-freeze` writes `FROZEN_SETTINGS.json` and makes it and the selection files read-only. The file holds:
  - the checkpoint, code, processor, cohort and validation fingerprints;
  - the SHA-256 of every selection file;
  - the method configs and thresholds;
  - the method plan (required and supplementary);
  - the rejection cap.
- After the freeze, `v2-validate` refuses to run. `v2-test` refuses to run without a freeze, or when the
  current settings differ from it. It also refuses once `test_summary.json` exists, so the 990 test images
  are evaluated once. Every invocation is appended to `test_invocations.jsonl`.
- No output is deleted. A file that would be overwritten is moved to `_superseded/<timestamp>_<name>`, and
  replaced checkpoint rows are appended to `<name>_superseded.csv`.
- The final run writes only to `artifacts/reviewer_experiments/xai_v2/final/`.

## Previous `xai_full` metrics invalidated by this audit

- **`chefer_attribution`: every metric.** The multiplication order was reversed, rows were normalized, and the
  method was mislabelled as Chefer.
- **Occlusion: every metric.** 184/990 maps were constant because of probability saturation, and signed maps
  were min-max-normalized, so negative evidence became positive.
- **Integrated Gradients: every metric.** It used a Riemann-sum approximation instead of the trapezoidal rule,
  had no enforced completeness tolerance, and had a different channel aggregation.
- **Grad-CAM: the 7 test images scored with the signed-CAM fallback.** These are
  brisc2025_test_00261/00273/00314/00321/00359_me_ax_t1, 00452_me_co_t1 and 00525_me_sa_t1. The Grad-CAM
  aggregates that include them are invalid.
- **Every localization metric (Dice, IoU, pointing game, mass inside).** The legacy loader treated every
  mask pixel > 0 as tumor, after resizing. That included the soft edge halo: per mask a median of about 13%
  more foreground than the manifest's mask (up to 56% on test; 3.7x more, i.e. about 4.7x the size, on one
  train mask).
- **Thresholds and Dice/IoU.** Thresholds came from the first 20 masked validation images per class (60 total),
  on a 0.1–0.9 grid, and the loader had a silent 0.5 fallback. Every Dice and IoU value depends on them.
- **All paired tests and CIs.** They used mixed estimands (Wilcoxon on component means next to an
  image-weighted bootstrap CI), included the method-independent confidence drop, and assigned mixed
  components to their majority class.
- **The occlusion settings.** They were chosen on 8 images by insertion AUC alone.

Insertion/deletion AUCs for the random and center baselines followed the unchanged protocol, but they are
superseded because the v2 comparison is rebuilt as a whole.

## Unresolved blockers and open decisions

1. **Grad-CAM may exceed the cap.** In `xai_full`, 7 meningioma test images (0.7%) had an all-zero ReLU CAM;
   on the validation pilot there were none. Rejections are explicit and capped at 5% per required method,
   and Grad-CAM zero gradients stop the run. The Grad-CAM block and policy are not changed because of test
   images.
2. **IG and occlusion rejections on test are unknown until the single test run.** If a required method
   rejects more than 5% of test images, the gate fails, and that failure is reported as the result.
3. **LeGrad is an adaptation.** It uses the classifier head in place of CLIP `ln_post`/`proj`, and a
   validation-selected start layer. The token handling and layer formula match the official code. It is
   enabled and reported as "LeGrad (DINOv3 adaptation)"; disable it if reviewers require the unmodified
   CLIP read-out.
4. **Exact CVPR Chefer and AttnLRP are not available** without LRP-compatible DINOv3 layers.
5. **Integrity** has been run on the real validation and test cohorts (all 3600 masks match the manifest
   after binarizing at 128).
6. **Runtime.** Per selection image, the occlusion grid needs 2 × (3025 + 729 + 324 + 169) =
   8494 forward passes; with 100 images that is about 0.85 M passes. Per test image, the 20 random-baseline
   repeats each need a full 20-step insertion and deletion curve.
7. **Code changes invalidate selections and caches.** Any edit to `xai/*.py` after `v2-validate` invalidates
   the selection files and cache entries, and the run must be repeated.

## Commands

Development pilot (validation only, not for the paper):

```
python -m xai v2-pilot --per-class 50 --seed 0
```

Final sequence, run once into a new directory with one GPU job at a time
(`artifacts/reviewer_experiments/xai_v2/final/run_final.ps1`, console log `final_console.log`):

```
python -m xai verify-checkpoint --out artifacts/reviewer_experiments/xai_v2/final
python -m xai v2-integrity --partitions validation,test --out artifacts/reviewer_experiments/xai_v2/final
python -m xai v2-validate --out artifacts/reviewer_experiments/xai_v2/final
python -m xai v2-freeze --out artifacts/reviewer_experiments/xai_v2/final
python -m xai v2-test --out artifacts/reviewer_experiments/xai_v2/final
```

The integrity step reads test masks only to verify their hashes. Add `--with-optional` to validate, freeze
and test to include HiResCAM, attention rollout, last-layer attention and vanilla gradient.
