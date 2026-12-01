# Reviewer evidence checklist (XAI, Lucent/Deep Dream, LLM reports)

Status values:
- `IMPLEMENTED`: code and tests exist.
- `EXECUTED`: this run wrote the result file.
- `BLOCKED`: data is missing; nothing is invented to fill the gap.
- `REMAINING`: needs a longer official-test or real-API run.

**None of the XAI numbers from the earlier 995-image run can be reused.** That run used a different checkpoint and the uncleaned test set. Every number below has to be regenerated with the verified checkpoint on the cleaned 990-image test set.

## Blockers before any paper number

| Blocker | Implementation | Result file | Status |
|---------|----------------|-------------|--------|
| Reporter text said "This is a medical diagnosis" | Fixed in `servers/reporter_server.py`, `experiments/run_reporter_batch_evaluation.py` and `experiments/test_reporter.py`, which now say "This is NOT a medical diagnosis". The `run_pipeline.py` reporter is now a model-explanation summary instead of a radiologist / formal radiology report. | prompt text | IMPLEMENTED |
| Failing `test_comprehensive_eval` | The test writes its own temporary manifest (`MANIFEST_PATH` is monkeypatched). Nothing is written under `artifacts/explain/`. | `tests/test_comprehensive_eval.py` | IMPLEMENTED |
| Correct checkpoint | `artifacts/models/four_class_primary_full.pt` (`complete_model_state_v2`, seed 123, epoch 11, `A3_partial_finetune_conservative_mri`). The loader rejects the compact `trainable_parameter_delta_v1`. | `checkpoint_verification.json` | EXECUTED |
| Reproduce 990-image test metrics | `python -m xai verify-checkpoint`: accuracy 0.9555556, macro F1 0.9525112, eager-attention predictions identical. All quantitative XAI commands are gated on this file and the checkpoint SHA. | `checkpoint_verification.json`, `checkpoint_test_predictions.csv` | EXECUTED (passed) |
| Recompute every XAI number; count valid masks | `python -m xai mask-audit` gives 990 test images, 851 tumor images, 0 valid masks found locally. | `mask_audit_test.json/.csv` | BLOCKED until the official BRISC `segmentation_task` masks are placed under `BRISC_MASK_ROOT` |
| Reproducibility record | `xai/repro.py`: model id and revision, checkpoint SHA and metadata, processor config, cohort fingerprints, class mapping, package versions, seeds, evaluation config | `run_manifest.json`, `{split}_run_manifest.json` | EXECUTED (standalone), written by every evaluation |

## Reviewer 1 rebuttal: XAI rigor (comments 3, 4, 6)

| Rebuttal item | Implementation | Result file | Status | Paper wording / limitation |
|---------------|----------------|-------------|--------|----------------------------|
| 3a Insertion/deletion protocol | `xai/metrics.py::insertion_deletion_auc`. Prespecified: deletion uses 0.0 normalized (processor mean colour); insertion starts from a Gaussian blur (11×11, σ = 5); 20 steps; softmax probability. The CLI has no score or substrate switch. | `{split}_summary.json → insertion_deletion_protocol` | IMPLEMENTED | Call it a "Petsiuk-style protocol with an explicitly defined mean-colour substrate", not exact Petsiuk. |
| 3a Step sensitivity | `python -m xai idel-steps` runs 20/50/100 steps on the first 25 validation images per class, reporting rankings, Kendall τ and per-image Spearman | `idel_step_sensitivity/validation_idel_step_sensitivity.json` | REMAINING | Main tables use 20 steps either way. If the rankings change, report the sensitivity. |
| 3b Random / center-bias baselines | `xai/methods/reference.py`; the random reference averages 20 maps per image (seeds 0–19) and stores the per-image SD | rows with `role = reference`, `random_repeats`, `*_sd_over_seeds` | IMPLEMENTED | — |
| 3b Pointing Game expectation | `pointing_game_chance` = mask area fraction = expected hit rate of a uniformly random peak | `{split}_per_image.csv`, `{split}_summary.json → pointing_game_chance` | IMPLEMENTED | This is not the center-baseline chance level. Report the center baseline as its own row. |
| 3c Grad-CAM token alignment | `xai/methods/gradcam.py` raises unless tokens = 1 + 4 + 14×14 and drops indices 0–4 | `config.json → tokens_dropped_before_reshape` | IMPLEMENTED | — |
| 3c Adebayo randomization | `python -m xai sanity`: prespecified first 3 validation images per class including no_tumor, seeds 0/1/2, all four primary methods with evaluation configs, Spearman and SSIM per stage, overall and per class | `sanity_tests.json → cascading_randomization` | REMAINING (about 1.5–2 h) | A 4-image × 1-seed check with Grad-CAM and occlusion ran successfully. |
| 3d Dice threshold | Per method, the best mean Dice over {0.1…0.9} on the validation partition used for model selection; frozen; tied to the checkpoint SHA | `threshold_selection.json` | IMPLEMENTED (needs validation masks) | Under cross-validation, select inside each training fold. |
| 3e/3f Uncertainty and paired tests | `xai/stats.py` covers the following. The family is all 15 pairs among the primary + reference methods. | `{split}_method_ci.csv`, `{split}_per_class_ci.csv`, `{split}_paired_tests.csv` | IMPLEMENTED | Intervals reflect image-similarity groups, not patients (no patient IDs). |
| | • class-stratified pHash-component cluster bootstrap | | | |
| | • Wilcoxon on component means for continuous metrics | | | |
| | • cluster sign-flip permutation and discordant counts for the Pointing Game | | | |
| | • Holm correction per metric and split | | | |
| 3f Per-class localization table | `write_metric_summaries` | `{split}_per_class.csv/.tex`, `{split}_per_class_ci.csv` | IMPLEMENTED | — |
| 3g Occlusion patch value | `FILL_DESCRIPTIONS`, `BLUR_SPEC`, `occluded_patch_value` in every occlusion config; settings chosen on a stratified validation subset | `occlusion_settings.json` | IMPLEMENTED | — |
| 4 Lucent | FFT + decorrelation, 512 steps, ≥ 3 restarts, convergence flag | `feature_viz/lucent/*/*_stability.json` | IMPLEMENTED | Supplementary material only. Remove strong anatomical or clinical claims. |
| 6 Consistent method list | `PRIMARY_METHODS` = Grad-CAM, Chefer attribution, Integrated Gradients, Occlusion; `REPORTER_METHODS = PRIMARY_METHODS` | `reporter_images`, `reporter_labels` | IMPLEMENTED in code | The manuscript, figures, abstract, reporter description and appendices must list the same four methods. `experiments/run_reporter_batch_evaluation.py` still sends rollout + saliency and must be switched to the primary maps before the 100-report batch is regenerated (LLM revision). |

## Earlier reviewer items

| Reviewer concern | Implementation | Result / figure | Status | Remaining limitation |
|------------------|----------------|-----------------|--------|----------------------|
| XAI only on selected images | `xai/evaluate.py`, `python -m xai evaluate-test` | `artifacts/reviewer_experiments/xai_full/*_per_image.csv` | IMPLEMENTED | Full official-test metrics require the evaluate-test command. |
| Missing Grad-CAM | `xai/methods/gradcam.py` | `maps/*/gradcam/` | IMPLEMENTED | Block 10 (0-indexed); the last block's patch tokens get no gradient. |
| Missing attention rollout | `xai/methods/attention.py` | `maps/*/attention_rollout/`, `figures/attention.pdf` | IMPLEMENTED | Rollout is not class-specific and is not causal proof. |
| Unclear Lucent layer/neuron | `xai/lucent_dream.py` | `feature_viz/lucent/*/*.json` | IMPLEMENTED | Hidden-neuron images are labeled as hidden, not class images. |
| Blurred Lucent / Deep Dream | metadata `limitation` fields | same JSON + PNG | IMPLEMENTED | Blur is documented as a method limitation, not a medical feature. |
| No localization measurements | `xai/metrics.py` Dice/IoU/pointing/mass/insertion/deletion | `*_per_image.csv`, `*_per_class.csv` | IMPLEMENTED / BLOCKED (masks) | Recorded as missing until `BRISC_MASK_ROOT` is set; never invented. |
| Unclear LLM input modality | `reports/generator.py` request manifest | `reports_full/**/request_manifest.json` | IMPLEMENTED | — |
| Missing complete LLM prompts | `reports/prompts.py` | `system_prompt.txt`, `user_prompt.txt` | IMPLEMENTED | — |
| Unsupported anatomical statements | `reports/factual.py` + system prompt | `factual_consistency.json` | IMPLEMENTED | Clinician review is not available (`reports/clinician_form.md`). |
| Missing reproducibility details | `xai/repro.py`, checkpoint verification, cohort fingerprints | `run_manifest.json`, `checkpoint_verification.json` | IMPLEMENTED | Credentials are never saved. |
| AttnLRP requested | Fallback documented in `xai/methods/chefer.py` | `ATTLRP_FALLBACK_REASON` | IMPLEMENTED | Named `chefer_attribution` everywhere. |
| Salience vs saliency | Consolidated to `vanilla_gradient` | method config | IMPLEMENTED | Supplementary only. |
| Sanity tests | `xai/sanity.py`, `run_sanity_suite` | `sanity_tests.json` | IMPLEMENTED | Cross-training-seed map stability: `INSUFFICIENT EVIDENCE` (one checkpoint). |

## Output tree

```text
artifacts/reviewer_experiments/xai_full/
  checkpoint_verification.json, checkpoint_test_predictions.csv
  mask_audit_test.json / .csv
  run_manifest.json
  occlusion_settings.json
  threshold_selection.json
  maps/<image_id>/<method>/{attribution.npy,normalized.npy,overlay.png,heatmap.png,config.json}
  {split}_per_image.csv
  {split}_overall.csv / .tex, {split}_per_class.csv / .tex
  {split}_method_ci.csv, {split}_per_class_ci.csv
  {split}_paired_tests.csv
  {split}_summary.json, {split}_run_manifest.json
  idel_step_sensitivity/validation_idel_step_sensitivity.json
  sanity_tests.json
  figures/
```

## Run order

```text
python -m xai verify-checkpoint                     # must pass; stops otherwise
python -m xai mask-audit --split test               # after setting BRISC_MASK_ROOT
python -m xai occlusion-sensitivity --limit 8       # validation, frozen
python -m xai evaluate-subset --split validation --primary-only --limit 0   # selects + freezes thresholds
python -m xai idel-steps --split validation --per-class 25
python -m xai evaluate-test --primary-only
python -m xai sanity --per-class 3
python -m xai lucent --iters 512 --restarts 3       # supplementary
```

Do not generate the 100 LLM reports until the reporter batch script uses the primary maps.
