"""Command-line interface for local XAI, figures, grounded reports and the v2 paper pipeline."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from PIL import Image

from xai.data_paths import first_image_per_class, official_test_images, smoke_images, validation_images
from xai.evaluate import OUT, display_method_configs, explain_image, run_sanity_suite
from xai.methods import METHOD_REGISTRY, PRIMARY_METHODS, SUPPLEMENTARY_METHODS
from xai.model_io import CLASS_NAMES, checkpoint_sha256, get_processor, load_trained_model, predict, preprocess_pil

ALL_LOCAL = PRIMARY_METHODS + SUPPLEMENTARY_METHODS
# Smoke runs check that code executes; this threshold is never used for a paper number.
SMOKE_ONLY_THRESHOLD = 0.5


def _strip_private(meta: dict) -> dict:
    return {k: v for k, v in meta.items() if not k.startswith("_")}


def _load():
    model, info = load_trained_model()
    processor = get_processor()
    device = next(model.parameters()).device
    return model, info, processor, device


def _prepare_image(path: Path, processor, device):
    pil = Image.open(path).convert("RGB")
    pv = preprocess_pil(pil, processor, device)
    return pil, pv


def cmd_explain_one(args):
    model, info, processor, device = _load()
    pil, pv = _prepare_image(Path(args.image), processor, device)
    pred, probs = predict(model, pv)
    methods = [args.method] if args.method else ALL_LOCAL
    dest = Path(args.out or OUT / "single")
    target = pred if args.target is None else args.target
    results = explain_image(model, info, pil, pv, target, methods, dest, Path(args.image).stem)
    print(json.dumps({
        "predicted_class": CLASS_NAMES[pred],
        "probabilities": {CLASS_NAMES[i]: float(p) for i, p in enumerate(probs)},
        "methods": {m: (r is not None) for m, r in results.items()},
        "out": str(dest),
        "checkpoint_sha256": info["checkpoint_sha256"],
        "note": "display configuration; not a paper result",
    }, indent=2))


# ---------------------------------------------------------------- v2 paper pipeline


def cmd_v2_integrity(args):
    from xai.v2 import integrity

    for part in args.partitions.split(","):
        integrity(part, Path(args.out or OUT), verify_files=not args.manifest_only)


def cmd_v2_select(args):
    from xai.v2 import validate

    validate(Path(args.out or OUT), steps=(args.step,), with_optional=args.with_optional)


def cmd_v2_validate(args):
    from xai.v2 import SELECTION_STEPS, validate

    steps = tuple(args.steps.split(",")) if args.steps else SELECTION_STEPS
    validate(Path(args.out or OUT), steps=steps, with_optional=args.with_optional,
             evaluate_partition=args.evaluate_partition)


def cmd_v2_test(args):
    from xai.v2 import test

    res = test(Path(args.out or OUT), with_optional=args.with_optional)
    print(json.dumps({"completeness_passed": res["completeness"]["passed"], "out": str(args.out or OUT)}, indent=2))


def cmd_v2_freeze(args):
    from xai.v2 import freeze

    rec = freeze(Path(args.out or OUT), with_optional=args.with_optional)
    print(json.dumps({k: rec[k] for k in ("frozen_digest", "frozen_at", "thresholds", "selection_files_sha256")},
                     indent=2))


def cmd_v2_pilot(args):
    from xai.paper_config import PILOT_OUT
    from xai.pilot import run_pilot

    res = run_pilot(Path(args.out or PILOT_OUT), per_class=args.per_class, seed=args.seed,
                    with_optional=args.with_optional)
    s = res["summary"]
    print(json.dumps({k: s[k] for k in ("label", "n_images", "n_tumor_images_localization", "completeness_gate",
                                        "failed_gate_checks", "status_counts", "wall_time_s")}, indent=2, default=str))


def _validation_context_and_settings(out: Path, methods):
    from xai.integrity import build_partition_records
    from xai.paper_config import selection_dir
    from xai.runner import load_context
    from xai.selection import frozen_run_settings

    ctx = load_context(out)
    records, _ = build_partition_records("validation")
    settings = frozen_run_settings(ctx, selection_dir(out), list(methods))
    return ctx, records, settings


def cmd_sanity(args):
    """Sanity suite + Adebayo cascading randomization on a component-balanced validation sample."""
    from xai.evaluate import SANITY_METHODS, SANITY_SEEDS
    from xai.integrity import load_image
    from xai.paper_config import REQUIRED_METHODS
    from xai.selection import component_balanced_sample

    out = Path(args.out or OUT)
    methods = args.methods.split(",") if args.methods else list(SANITY_METHODS)
    ctx, records, settings = _validation_context_and_settings(out, REQUIRED_METHODS)
    items = component_balanced_sample(records, int(args.per_class))
    pvs = [ctx.preprocess(load_image(r)) for r in items]
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else SANITY_SEEDS
    report = run_sanity_suite(
        ctx.model, ctx.info, pvs[0], out / "sanity", settings["method_configs"], extra_pixel_values=pvs[1:],
        labels=[r.true_label for r in items], image_ids=[r.image_id for r in items], methods=methods, seeds=seeds,
    )
    print(json.dumps({"gradcam_block": report.get("gradcam_block"),
                      "cascading_randomization": report["cascading_randomization"].get("aggregate"),
                      "out": str(out / "sanity" / "sanity_tests.json")}, indent=2, default=str))


def cmd_idel_steps(args):
    from xai.evaluate import idel_step_sensitivity
    from xai.paper_config import REQUIRED_METHODS
    from xai.selection import component_balanced_sample

    out = Path(args.out or OUT)
    ctx, records, settings = _validation_context_and_settings(out, REQUIRED_METHODS)
    subset = component_balanced_sample(records, int(args.per_class))
    payload = idel_step_sensitivity(ctx, subset, settings["method_configs"], out / "idel_step_sensitivity",
                                    "validation", methods=REQUIRED_METHODS)
    print(json.dumps({"rankings_stable": payload["rankings_stable"]}, indent=2))


def cmd_verify_checkpoint(args):
    from xai.verify import verify_checkpoint

    rep = verify_checkpoint(Path(args.out or OUT), batch_size=args.batch_size)
    print(json.dumps({k: rep[k] for k in ("passed", "n_images", "accuracy", "macro_f1", "confusion_matrix")}, indent=2))


def cmd_run_manifest(args):
    from xai.repro import write_run_manifest

    _model, info = load_trained_model()
    out = Path(args.out or OUT)
    write_run_manifest(out, info)
    print(f"Wrote {out / 'run_manifest.json'}")


# ---------------------------------------------------------------- figures and reports (qualitative)


def _main_example(res, pil, mask, cls, pred, probs):
    ex = {"mri": pil.resize((224, 224)), "mask": mask, "true": cls, "pred": CLASS_NAMES[pred], "prob": float(probs[pred])}
    for m in PRIMARY_METHODS:
        ex[m] = res[m].normalized_map if res.get(m) is not None else None
    return ex


def _attention_example(res, pil, cls, pred, probs):
    last = res.get("last_layer_attention")
    heads = last.extras.get("per_head") if last is not None else None
    return {
        "mri": pil.resize((224, 224)),
        "rollout": res["attention_rollout"].normalized_map if res.get("attention_rollout") is not None else None,
        "last_mean": last.normalized_map if last is not None else None,
        "heads": list(heads[:3]) if heads is not None else [],
        "true": cls, "pred": CLASS_NAMES[pred], "prob": float(probs[pred]),
    }


def cmd_figures(args):
    from xai.figures import make_attention_figure, make_gallery, make_main_figure

    model, info, processor, device = _load()
    chosen = first_image_per_class(official_test_images() or validation_images())
    fig_dir = Path(args.out or OUT / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    main_ex, attn_ex, loc_items = {}, {}, []
    for cls, (_l, path) in chosen.items():
        pil, pv = _prepare_image(path, processor, device)
        pred, probs = predict(model, pv)
        res = explain_image(model, info, pil, pv, pred, ALL_LOCAL, fig_dir / "maps", path.stem)
        main_ex[cls] = _main_example(res, pil, None, cls, pred, probs)
        attn_ex[cls] = _attention_example(res, pil, cls, pred, probs)
        if res.get("gradcam") is not None:
            loc_items.append({"image": res["gradcam"].normalized_map, "mri": pil.resize((224, 224)), "overlay": True,
                              "caption": f"{cls} true={cls} pred={CLASS_NAMES[pred]} P={probs[pred]:.2f} Grad-CAM"})
    make_main_figure(main_ex, fig_dir / "main_xai.png", fig_dir / "main_xai.pdf")
    make_attention_figure(attn_ex, fig_dir / "attention.png", fig_dir / "attention.pdf")
    make_gallery("Deterministic one-per-class Grad-CAM (not cherry-picked)", loc_items,
                 fig_dir / "per_class_gradcam.png", fig_dir / "per_class_gradcam.pdf")
    print(f"Wrote figures to {fig_dir}")


def cmd_tables(args):
    import pandas as pd
    from xai.figures import write_latex_table

    out = Path(args.out or OUT)
    for csv in out.glob("*_overall.csv"):
        df = pd.read_csv(csv)
        write_latex_table(df, csv.with_suffix(".tex"), caption=csv.stem, label=f"tab:{csv.stem}")
        print(f"regenerated {csv.with_suffix('.tex')}")


def _per_method_localization(results: dict, mask, is_tumor: bool, thresholds: dict) -> dict:
    """Grad-CAM keys at top level (report schema) plus every primary method under `per_method`."""
    from xai.metrics import localization_bundle
    from xai.runner import threshold_for

    per = {
        m: localization_bundle(results[m].normalized_map, mask, threshold_for(thresholds, m), is_tumor)
        for m in PRIMARY_METHODS if results.get(m) is not None
    }
    top = dict(per.get("gradcam") or next(iter(per.values()), {}))
    top["per_method"] = per
    return top


def _paper_thresholds(out: Path) -> dict:
    """Validation-selected thresholds; refuses to run without them (no default threshold)."""
    from xai.paper_config import SELECTION_FILES, selection_dir

    p = selection_dir(out) / SELECTION_FILES["thresholds"]
    if not p.is_file():
        raise SystemExit(f"No validation thresholds at {p}. Run `python -m xai v2-validate` first.")
    return json.loads(p.read_text(encoding="utf-8"))["selected"]


def cmd_report(args):
    from reports.generator import build_evidence, generate_report
    from xai.masks import load_mask

    model, info, processor, device = _load()
    path = Path(args.image)
    pil, pv = _prepare_image(path, processor, device)
    pred, probs = predict(model, pv)
    dest = OUT / "maps_reports"
    res = explain_image(model, info, pil, pv, pred, PRIMARY_METHODS, dest, path.stem)
    mask = load_mask(path, size=(224, 224))
    is_tumor = "no" not in path.parent.name.lower()
    metrics = _per_method_localization(res, mask, is_tumor, _paper_thresholds(OUT))
    xai_imgs = {n: dest / path.stem / n / "overlay.png" for n in PRIMARY_METHODS}
    evidence = build_evidence(
        image_id=path.stem, predicted_class=CLASS_NAMES[pred], probabilities=list(probs), methods=PRIMARY_METHODS,
        metrics=metrics, mode=args.mode, mri_path=path if args.mode == "multimodal" else None,
        xai_image_paths=xai_imgs if args.mode == "multimodal" else None, true_class=args.true_class,
    )
    out = Path(args.out or OUT.parent / "reports_v2" / args.mode / path.stem)
    result = generate_report(evidence, out, real=args.real)
    print(json.dumps({"out": result["out_dir"], "factual": result["factual"]}, indent=2))


def cmd_evaluate_reports(args):
    import pandas as pd

    from reports.factual import evaluate_report

    root = Path(args.dir or OUT.parent / "reports_v2")
    rows = []
    for man in root.rglob("request_manifest.json"):
        case = man.parent
        evidence = json.loads(man.read_text(encoding="utf-8"))
        ev = {
            "predicted_class": evidence.get("predicted_class"),
            "class_probabilities": evidence.get("class_probabilities"),
            "xai_methods": evidence.get("exact_xai_methods_included"),
            "metrics": evidence.get("quantitative_localization_metrics"),
        }
        report = json.loads((case / "generated_report.json").read_text(encoding="utf-8"))
        fac = evaluate_report(report, ev)
        (case / "factual_consistency.json").write_text(json.dumps(fac, indent=2), encoding="utf-8")
        rows.append({"case": str(case), **fac})
    df = pd.DataFrame(rows)
    out = root / "report_evaluation.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out} n={len(df)}")


def _seeds(args) -> list[int]:
    return [args.seed + k for k in range(max(1, int(args.restarts)))]


def _stability_digest(s: dict) -> dict:
    keys = ("kind", "n_restarts", "seeds", "final_activation", "target_class_probability",
            "all_converged", "cross_restart_similarity", "paper_ready", "grid")
    return {k: s.get(k) for k in keys}


def cmd_lucent(args):
    from xai.lucent_dream import lucent_stability

    model, info, _, _ = _load()
    out = []
    for i in range(4):
        out.append(_stability_digest(lucent_stability(model, i, info, seeds=_seeds(args), mode="class_logit", iters=args.iters)))
        out.append(_stability_digest(lucent_stability(
            model, i, info, seeds=_seeds(args), mode="hidden_neuron", iters=args.iters, hidden_unit=i,
        )))
    print(json.dumps(out, indent=2, default=str))


def cmd_deepdream(args):
    from xai.lucent_dream import deepdream_stability

    model, info, processor, device = _load()
    out = []
    for _lab, (_l, path) in smoke_images().items():
        pil = Image.open(path).convert("RGB")
        pred, _ = predict(model, preprocess_pil(pil, processor, device))
        out.append(_stability_digest(deepdream_stability(
            model, pil, pred, info, seeds=_seeds(args), image_tag=path.stem, steps=args.steps,
        )))
    print(json.dumps(out, indent=2, default=str))


def cmd_smoke(args):
    """One image per BRISC class: every method, a sanity pass, figures and offline reports. Not paper results."""
    from reports.generator import build_evidence, generate_report
    from xai.figures import make_attention_figure, make_gallery, make_main_figure
    from xai.lucent_dream import record_deepdream, record_lucent
    from xai.masks import load_mask, mask_status
    from xai.methods import resolve_method_config

    sha_before = checkpoint_sha256()
    model, info, processor, device = _load()
    assert sha_before == info["checkpoint_sha256"], "Checkpoint hash changed while loading"
    chosen = smoke_images()
    if len(chosen) < 4:
        raise SystemExit(f"Need one image per class, found {list(chosen)}")
    out = Path(args.out or OUT / "smoke")
    if out.exists() and args.clean:
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    fig_dir, reports_dir = out / "figures", out / "reports"
    smoke_methods = PRIMARY_METHODS + ["attention_rollout", "last_layer_attention", "vanilla_gradient"]
    cfgs = {m: resolve_method_config(m) for m in METHOD_REGISTRY}
    cfgs["occlusion"] = resolve_method_config("occlusion", {"patch_size": 32, "stride": 16})
    cfgs["integrated_gradients"] = resolve_method_config("integrated_gradients", {"steps": 8,
                                                                                  "enforce_completeness": False})
    smoke_thresholds = {m: SMOKE_ONLY_THRESHOLD for m in PRIMARY_METHODS}
    pred_snap, main_ex, attn_ex = {}, {}, {}
    first_pv = None
    for cls, (_l, path) in chosen.items():
        pil, pv = _prepare_image(path, processor, device)
        first_pv = pv if first_pv is None else first_pv
        pred, probs = predict(model, pv)
        pred_snap[cls] = {"image": str(path), "predicted_class": CLASS_NAMES[pred],
                          "probabilities": {CLASS_NAMES[i]: float(p) for i, p in enumerate(probs)}}
        res = explain_image(model, info, pil, pv, pred, smoke_methods, out / "maps", path.stem, cfgs)
        mask = load_mask(path, size=(224, 224))
        metrics = _per_method_localization(res, mask, cls != "no_tumor", smoke_thresholds)
        main_ex[cls] = _main_example(res, pil, mask, cls, pred, probs)
        attn_ex[cls] = _attention_example(res, pil, cls, pred, probs)
        for mode in ("structured", "multimodal"):
            ev = build_evidence(
                image_id=path.stem, predicted_class=CLASS_NAMES[pred], probabilities=list(probs),
                methods=PRIMARY_METHODS, metrics=metrics, mode=mode,
                mri_path=path if mode == "multimodal" else None,
                xai_image_paths={n: out / "maps" / path.stem / n / "overlay.png" for n in PRIMARY_METHODS}
                if mode == "multimodal" else None,
                true_class=cls,
            )
            generate_report(ev, reports_dir / mode / path.stem, real=False)
    sanity = run_sanity_suite(model, info, first_pv, out, cfgs,
                              methods=("gradcam", "gradient_weighted_attention_rollout", "legrad"), seeds=(0,))
    make_main_figure(main_ex, fig_dir / "main_xai.png", fig_dir / "main_xai.pdf")
    make_attention_figure(attn_ex, fig_dir / "attention.png", fig_dir / "attention.pdf")
    make_gallery(
        "Smoke: deterministic one image per class (Grad-CAM)",
        [{"image": main_ex[c]["gradcam"], "mri": main_ex[c]["mri"], "overlay": True,
          "caption": f"{c} pred={main_ex[c]['pred']} P={main_ex[c]['prob']:.2f}"} for c in main_ex
         if main_ex[c].get("gradcam") is not None],
        fig_dir / "correct_or_all_gradcam.png", fig_dir / "correct_or_all_gradcam.pdf",
    )
    lucent_meta, dream_meta = [], []
    if not args.skip_feature_viz:
        for i in range(4):
            lucent_meta.append(_strip_private(record_lucent(model, i, info, seed=0, mode="class_logit", iters=16)))
            lucent_meta.append(_strip_private(record_lucent(model, i, info, seed=0, mode="hidden_neuron", iters=16, hidden_unit=i)))
        first_path = list(chosen.values())[0][1]
        dream_meta.append(_strip_private(
            record_deepdream(model, Image.open(first_path).convert("RGB"), 0, info, seed=0, steps=8, num_octaves=1)
        ))
    sha_end = checkpoint_sha256()
    pred2 = {cls: CLASS_NAMES[predict(model, _prepare_image(p, processor, device)[1])[0]]
             for cls, (_l, p) in chosen.items()}
    summary = {
        "checkpoint_sha256_before": sha_before,
        "checkpoint_sha256_after": sha_end,
        "weights_changed": sha_before != sha_end,
        "predictions_unchanged": all(pred_snap[c]["predicted_class"] == pred2[c] for c in pred_snap),
        "predictions": pred_snap,
        "mask_status": mask_status(),
        "smoke_only_threshold": SMOKE_ONLY_THRESHOLD,
        "sanity": {k: sanity[k] for k in sanity if k != "cascading_randomization"},
        "figures": [str(p) for p in fig_dir.glob("*")],
        "lucent": lucent_meta,
        "deepdream": dream_meta,
        "attnlrp": "NOT IMPLEMENTED; gradient_weighted_attention_rollout is reported under its own name",
        "note": "Smoke outputs check that code runs. They are not paper results.",
    }
    (out / "smoke_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("weights_changed", "predictions_unchanged", "mask_status")}, indent=2))
    print(f"Smoke outputs: {out}")


def build_parser():
    p = argparse.ArgumentParser(prog="python -m xai", description="DINOv3 BRISC XAI and grounded reports")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("verify-checkpoint", help="Reproduce the held-out test metrics; required before XAI runs")
    s.add_argument("--batch-size", type=int, default=32)
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_verify_checkpoint)

    s = sub.add_parser("v2-integrity", help="Verify image/mask pairing from segmentation_manifest.csv")
    s.add_argument("--partitions", default="validation,test")
    s.add_argument("--manifest-only", action="store_true", help="Skip file hashing (diagnostics only)")
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_v2_integrity)

    for name, step in (("v2-select-ig", "ig"), ("v2-select-occlusion", "occlusion"),
                       ("v2-select-legrad", "legrad"), ("v2-select-thresholds", "thresholds")):
        s = sub.add_parser(name, help=f"Validation-only selection step: {step}")
        s.add_argument("--with-optional", action="store_true", help="Include supplementary methods")
        s.add_argument("--out", default=None)
        s.set_defaults(func=cmd_v2_select, step=step)

    s = sub.add_parser("v2-validate", help="All validation selections in order (IG, occlusion, LeGrad, thresholds)")
    s.add_argument("--steps", default=None, help="Comma-separated subset of ig,occlusion,legrad,thresholds")
    s.add_argument("--with-optional", action="store_true")
    s.add_argument("--evaluate-partition", action="store_true",
                   help="Also run the gated evaluation on all 515 validation images with the frozen settings")
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_v2_validate)

    s = sub.add_parser("v2-pilot", help="Development pilot on a fixed validation sample (never paper results)")
    s.add_argument("--per-class", type=int, default=50)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--with-optional", action="store_true")
    s.add_argument("--out", default=None, help="Default: xai_v2/pilot_validation_200")
    s.set_defaults(func=cmd_v2_pilot)

    s = sub.add_parser("v2-freeze", help="Freeze the validation selections before the single test run")
    s.add_argument("--with-optional", action="store_true")
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_v2_freeze)

    s = sub.add_parser("v2-test", help="Final gated test run (990 images) with frozen validation settings")
    s.add_argument("--with-optional", action="store_true")
    s.add_argument("--only-missing-maps", action="store_true",
                   help="Accepted for compatibility: resuming always validates full fingerprints")
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_v2_test)

    s = sub.add_parser("idel-steps", help="Insertion/deletion 20/50/100-step sensitivity on validation")
    s.add_argument("--per-class", type=int, default=25)
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_idel_steps)

    s = sub.add_parser("sanity", help="Sanity checks incl. Adebayo cascading randomization (validation)")
    s.add_argument("--per-class", type=int, default=3)
    s.add_argument("--methods", default=None)
    s.add_argument("--seeds", default=None)
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_sanity)

    s = sub.add_parser("run-manifest", help="Write model/processor/cohort/package reproducibility record")
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_run_manifest)

    for name, method in (("explain-one", None), ("explain-method", "required"), ("explain-all", "all")):
        s = sub.add_parser(name, help="Explain one image (display configuration)")
        s.add_argument("--image", required=True)
        if method == "required":
            s.add_argument("--method", required=True)
        elif method is None:
            s.add_argument("--method", default=None)
        s.add_argument("--target", type=int, default=None)
        s.add_argument("--out", default=None)
        s.set_defaults(func=cmd_explain_one, **({"method": None} if method == "all" else {}))

    s = sub.add_parser("lucent", help="Lucent-style visualizations with restart stability (supplementary)")
    s.add_argument("--iters", type=int, default=512)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--restarts", type=int, default=3)
    s.set_defaults(func=cmd_lucent)

    s = sub.add_parser("deepdream", help="Deep Dream with restart stability (supplementary)")
    s.add_argument("--steps", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--restarts", type=int, default=3)
    s.set_defaults(func=cmd_deepdream)

    s = sub.add_parser("figures", help="Qualitative paper figures (one image per class)")
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_figures)

    for name in ("tables", "regenerate-tables"):
        s = sub.add_parser(name, help="Regenerate LaTeX tables from saved v2 CSVs")
        s.add_argument("--out", default=None)
        s.set_defaults(func=cmd_tables)

    for name, mode in (("report-structured", "structured"), ("report-multimodal", "multimodal")):
        s = sub.add_parser(name, help=f"LLM/offline report ({mode})")
        s.add_argument("--image", required=True)
        s.add_argument("--true-class", default=None)
        s.add_argument("--real", action="store_true", help="Call the real API (requires OPENAI_API_KEY)")
        s.add_argument("--out", default=None)
        s.set_defaults(func=cmd_report, mode=mode)

    s = sub.add_parser("evaluate-reports", help="Evaluate saved reports without another API call")
    s.add_argument("--dir", default=None)
    s.set_defaults(func=cmd_evaluate_reports)

    s = sub.add_parser("smoke", help="Local smoke: 1 image per class (not paper results)")
    s.add_argument("--out", default=None)
    s.add_argument("--clean", action="store_true")
    s.add_argument("--skip-feature-viz", action="store_true")
    s.set_defaults(func=cmd_smoke)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
