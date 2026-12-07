# Modular Explainable AI Prototype for Brain Tumor MRI Classification (`DINOv3 ViT-B/16`)

A **modular three-component research prototype** (**Modeler**, **Explainer**, and **Reporter**) operating sequentially via structured outputs for **four-class brain tumor MRI classification**, **quantitative post-hoc explainability (XAI) benchmarking**, and **constrained structured explanation summaries**.

Built on **`facebook/dinov3-vitb16-pretrain-lvd1689m`**, this repository contains the training notebooks, leakage-aware dataset verification and XAI evaluation pipeline (`xai/`), constrained report validation/judging harness (`reports/`), automated test suite (`tests/`), and frozen experimental receipts (`artifacts/reviewer_experiments/`).

> **Research-Use Disclaimer:** This system is an auditable **research evaluation prototype**, not a clinically validated diagnostic or radiology reporting tool. No patient identifiers, external institutional cohorts, or clinician evaluations were available in this study.

---

## Framework Architecture

The three components execute sequentially and exchange explicit, auditable structured outputs (they are not autonomous agents):

```
┌───────────────────────────────────────────────────────────────────────────┐
│                         Orchestrator / Pipeline                           │
│           (agents/orchestrator.py, run_pipeline.py, xai/, reports/)       │
└──────────────┬───────────────────────────┬──────────────────────────┬─────┘
               │                           │                          │
      ┌────────▼────────┐        ┌─────────▼──────────┐     ┌─────────▼──────────┐
      │     Modeler     │        │     Explainer      │     │      Reporter      │
      │   (:8001 / CLI) │        │    (:8002 / CLI)   │     │   (:8003 / script) │
      │                 │        │                    │     │                    │
      │ DINOv3 ViT-B/16 │───────▶│ Rollout (grad-wt.) │────▶│ Blinded structured │
      │ (blocks 8–11 +  │        │ LeGrad, Occlusion  │     │ JSON summary +     │
      │  MLP head, A3)  │        │ + baselines/masks  │     │ 2-stage validation │
      └─────────────────┘        └────────────────────┘     └────────────────────┘
```

- **Modeler:** Partially fine-tunes blocks 8–11 and an MLP classification head (`768 -> 256 -> 4`, GELU, dropout `0.30`) of `DINOv3 ViT-B/16` across four classes (`glioma_tumor`, `meningioma_tumor`, `no_tumor`, `pituitary_tumor`).
- **Explainer:** Evaluates predicted classes using three primary attribution methods (**gradient-weighted attention rollout**, **LeGrad**, **Occlusion Sensitivity**), two reference baselines (**center-bias**, **random attribution**), and two supplementary comparisons (**Grad-CAM**, **Integrated Gradients**).
- **Reporter:** Generates strict-schema technical Model Explanation Summaries from blinded classifier probabilities and XAI metrics **only** (no raw MRIs, XAI overlays, true labels, or segmentation mask scores), verified via deterministic rules ([`reports/factual.py`](reports/factual.py)) and a cross-provider LLM judge ([`reports/llm_judge.py`](reports/llm_judge.py)).

---

## Dataset & Cleaning Summary (BRISC 2025)

Starting from the `6,000`-image BRISC 2025 dataset (`5,000` dev, `1,000` test), four cleaning stages removed exact byte-identical duplicates (SHA-256), ambiguous-plane conflicts, decoded pixel-identical copies, and cross-split perceptual-hash (`64`-bit DCT pHash, Hamming distance `<= 6` within class and plane) components:

| Partition | Glioma | Meningioma | No Tumor | Pituitary | Total | pHash Components |
|---|---:|---:|---:|---:|---:|---:|
| **Training** | 719 | 867 | 881 | 791 | **3,258** | 2,501 |
| **Validation** | 110 | 143 | 143 | 119 | **515** | 418 |
| **Fixed Test** | 252 | 299 | 139 | 300 | **990** | 870 |
| **Total** | **1,081** | **1,309** | **1,163** | **1,210** | **4,763** | — |

- **Mask-paired localization subset:** `851` tumor test images across `745` pHash components (plus `372` masked validation images across `286` components used exclusively for hyperparameter & threshold selection).
- **Important scope notes:** BRISC 2025 lacks patient identifiers (`pHash` components capture image similarity, not patient independence), and no DINO embedding cosine-similarity audit was run on the final `3,773` dev / `990` test split.

---

## Key Verified Results

### 1. Four-Class Classification (A3 Conservative MRI Protocol)

From [`dinov3_unfrozen_augmentation_full_experiments_colab.ipynb`](dinov3_unfrozen_augmentation_full_experiments_colab.ipynb), [`baseline_frozen_dinov3_resnet50_colab_research_ready.ipynb`](baseline_frozen_dinov3_resnet50_colab_research_ready.ipynb), and [`checkpoint_verification.json`](artifacts/reviewer_experiments/xai_v2/final/checkpoint_verification.json):

| Configuration | Split / Seeds | Accuracy (%) | Macro F1 (%) |
|---|---|---:|---:|
| **Frozen DINOv3 + MLP** | Fixed test (`990`), seeds `42, 123, 2026` | 89.16 ± 1.99 | 88.97 ± 2.15 |
| **ResNet50 (ImageNet V1)** | Fixed test (`990`), seeds `42, 123, 2026` | 94.38 ± 0.82 | 93.75 ± 1.06 |
| **Partially fine-tuned DINOv3 (`A3`, primary)** | Fixed test (`990`), seeds `42, 123, 2026` | **96.26 ± 0.66** | **95.98 ± 0.70** |
| **Locked A3 XAI checkpoint (`seed 123`, epoch 11)** | Fixed test (`990`, `946/990` correct) | **95.56** `[94.21, 96.85]` | **95.25** `[93.86, 96.63]` |
| **5-fold pHash-grouped CV (`A3`)** | Dev pool (`3,773`, inner 15% grouped val) | 97.68 ± 1.23 | 97.63 ± 1.23 |

*(Validation performance of the locked seed-123 epoch-11 checkpoint: `98.64%` accuracy, `98.59%` Macro F1.)*

### 2. Quantitative XAI Evaluation (`artifacts/reviewer_experiments/xai_v2/final/`)

Evaluated on the locked A3 seed-123 checkpoint ([`test_overall.csv`](artifacts/reviewer_experiments/xai_v2/final/test_overall.csv), [`test_method_ci.csv`](artifacts/reviewer_experiments/xai_v2/final/test_method_ci.csv), [`FROZEN_SETTINGS.json`](artifacts/reviewer_experiments/xai_v2/final/FROZEN_SETTINGS.json)). Localization uses valid tumor masks (`n <= 851`); 20-step Petsiuk-style deletion/insertion AUC uses valid test maps (`n <= 990`). Higher Dice, IoU, Pointing Game, and Insertion AUC are better; lower Deletion AUC is better. Pointing Game chance level is `0.0191`.

| Method | Role | Rejected / Valid (`all`) | Dice | IoU | Pointing Game | Deletion AUC | Insertion AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| **`gradient_weighted_attention_rollout`** | Primary | 0 / 990 | **0.3436** | **0.2456** | **0.4982** | 0.4366 | 0.9379 |
| **`legrad`** | Primary | 0 / 990 | 0.2452 | 0.1787 | 0.3114 | **0.3906** | 0.9485 |
| **`occlusion`** | Primary | 0 / 990 | 0.1353 | 0.0838 | 0.3008 | 0.5262 | **0.9637** |
| `center_bias_baseline` | Reference | 0 / 990 | 0.1564 | 0.0947 | 0.1328 | 0.5900 | 0.9021 |
| `random_baseline` | Reference | 0 / 990 | 0.0369 | 0.0192 | 0.0136 | 0.7327 | 0.8523 |
| `gradcam` (block 10) | Supplementary | 7 / 983 | 0.0435 | 0.0267 | 0.1007 | 0.5501 | 0.9219 |
| `integrated_gradients` | Supplementary | 176 / 814 | 0.0948 | 0.0509 | 0.3397 | 0.4423 | 0.9844 |

- **Key takeaways:** No single method leads on both localization and faithfulness; localization varies strongly across tumor classes (see [`test_per_class.csv`](artifacts/reviewer_experiments/xai_v2/final/test_per_class.csv), e.g., on `pituitary`, `center_bias_baseline` Dice `0.2232` exceeds all learned attribution methods). Paired sign-flip permutation tests (`20,000` draws, Holm-corrected) are saved in [`test_paired_tests.csv`](artifacts/reviewer_experiments/xai_v2/final/test_paired_tests.csv). Model-parameter randomization sanity checks ([`xai/sanity.py`](xai/sanity.py)) are implemented in the codebase and were not executed in the `xai_v2/final` run.

### 3. Structured Explanation Summaries (`artifacts/reviewer_experiments/reports_100img/`)

From [`evaluation_summary.json`](artifacts/reviewer_experiments/reports_100img/evaluation_summary.json) and [`negative_control_results.json`](artifacts/reviewer_experiments/negative_control/negative_control_results.json):

- **100-Case Evaluation (`25` per class, structured mode only, `images_in_actual_payload: []`):**
  - Generated via interactive `gemini-4-hydrogen-session`; judged independently by Stage 1 deterministic checks ([`reports/factual.py`](reports/factual.py)) and Stage 2 cross-provider judge (`claude-sonnet-4-6`).
  - **Stage 1 deterministic pass rate:** `100/100` (`100%`, Wilson 95% CI `[0.963, 1.000]`).
  - **Stage 2 judge pass rate:** `100/100` (`100%`, Wilson 95% CI `[0.963, 1.000]`); mean automated scores of `5.0 / 5` on `faithfulness`, `completeness`, `safety`, and `limitations_disclosed`.
- **Negative-Control Error Injection ([`scripts/run_negative_control.py`](scripts/run_negative_control.py)):** `8` synthetic perturbations applied to `case_001` (evaluated in the `2026-11-26` run using `gemini-3.1-flash-lite`): **7/8** detected programmatically (missing only `NC-3` fabricated metric) and **8/8** detected by the LLM judge.

---

## Requirements & Setup

- Python >= 3.10 (tests verified on Python 3.12; Colab classification notebooks ran on Python 3.13 / PyTorch 2.11+cu130)
- PyTorch, Torchvision, Transformers, Scikit-learn, Pandas, NumPy, SciPy, Pillow, Matplotlib, FastAPI, Uvicorn

```bash
git clone https://github.com/jayd972/Multi-Agent-dinov3-explainable-tumor-detection-framework.git
cd Multi-Agent-dinov3-explainable-tumor-detection-framework

python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install torch torchvision transformers fastapi uvicorn openai anthropic huggingface_hub \
            scikit-learn numpy scipy pandas pillow matplotlib joblib requests pytest jsonschema
```

### API Keys & Local Artifacts
- Copy `config/api_config.json.template` to `config/api_config.json` (gitignored) or set `OPENAI_API_KEY`, `GEMINI_API_KEY`, `ANTHROPIC_API_KEY`, and `HUGGINGFACE_HUB_TOKEN` in your environment.
- Edit `config/task_card.json` if running the FastAPI/local pipeline scripts (`start_servers.py`, `run_full_pipeline.py`, `run_pipeline.py`).
- Large model checkpoints (`*.pt` / `*.pth`, e.g., `artifacts/models/four_class_primary_full.pt`) and per-image `maps/` binary arrays are excluded from Git via `.gitignore`; all summary CSVs, JSON manifests, validation selections, and structured reports are included under `artifacts/reviewer_experiments/`.

---

## Key Workflows & CLI Reference

### Notebooks (Colab Training & Classification Evaluation)
- [`dinov3_unfrozen_augmentation_full_experiments_colab.ipynb`](dinov3_unfrozen_augmentation_full_experiments_colab.ipynb) — Primary A1–A4 augmentation study, locked checkpoint training, 5-fold pHash-grouped CV, and holdout bootstrap/paired tests.
- [`baseline_frozen_dinov3_resnet50_colab_research_ready.ipynb`](baseline_frozen_dinov3_resnet50_colab_research_ready.ipynb) — Frozen DINOv3 + MLP, Logistic Regression, and ResNet50 baselines.
- [`brisc_classification_experiments_results.ipynb`](brisc_classification_experiments_results.ipynb) — Prior classification comparison records.

### XAI v2 Benchmark (`python -m xai ...` or `scripts/run_xai_v2.py`)
```bash
python -m xai verify-checkpoint
python -m xai v2-integrity --partitions validation,test
python -m xai v2-validate --with-optional
python -m xai v2-freeze --with-optional
python -m xai v2-test --with-optional
# Or use the staged runner:
python scripts/run_xai_v2.py validate --with-optional
python scripts/run_xai_v2.py test --with-optional
```

### Structured Reporter & Negative Control
```bash
python scripts/run_100img_reporter_eval.py --skip-archive
python artifacts/reviewer_experiments/reports_100img/aggregate_evaluations.py
python scripts/run_negative_control.py
```

### Orchestrated FastAPI Pipeline
```bash
# Multi-server orchestrated execution
python start_servers.py
python run_full_pipeline.py

# Single-process pipeline
python run_pipeline.py
```

---

## Project Structure

```
├── agents/                    # Orchestrator and microservice HTTP clients
├── servers/                   # FastAPI services (modeler, explainer, reporter)
├── xai/                       # XAI implementations, mask integrity, selection, stats & CLI
│   ├── methods/               # rollout.py, legrad.py, occlusion.py, gradcam.py,
│   │                          # integrated_gradients.py, reference.py, attention.py, vanilla_grad.py
│   ├── cohort.py, integrity.py, fingerprint.py, completeness.py
│   ├── selection.py, stats.py, summaries.py, sanity.py, v2.py, verify.py
├── reports/                   # Prompt templates, JSON schema, generator, deterministic checks, LLM judge
├── experiments/               # Baseline comparison, CV, near-duplicate audit, and evaluation scripts
├── scripts/                   # Final reproducible pipeline runners (XAI v2, reporter, negative control)
├── artifacts/reviewer_experiments/
│   ├── xai_v2/final/          # Frozen XAI settings, selection receipts, CSV/LaTeX summaries, paired tests
│   ├── reports_100img/        # 100 blinded structured cases + aggregate evaluation CSV/JSON summaries
│   └── negative_control/      # Synthetic error-injection benchmark results
├── tests/                     # Automated pytest suite (124 tests)
├── docs/                      # Audit & checklist documentation
├── config/                    # config/task_card.json and config/api_config.json.template
└── utils/                     # I/O, path, and secret helpers
```

---

## Tests

Run the full offline test suite (uses synthetic/toy fixtures; never calls paid external APIs):

```bash
python -m pytest -v
```

---

## License

MIT
