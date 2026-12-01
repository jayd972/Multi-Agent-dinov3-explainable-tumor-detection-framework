"""Qualitative figures for the first N test images per class (fresh maps, display configuration).

Figures only: nothing here is a paper metric. Outputs go to xai_v2/research_subset.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    from xai.cli import ALL_LOCAL, _attention_example, _load, _main_example, _prepare_image, explain_image
    from xai.data_paths import CLASS_ORDER, n_per_class, official_test_images
    from xai.evaluate import OUT
    from xai.figures import make_attention_figure, make_gallery, make_main_figure
    from xai.masks import load_mask
    from xai.model_io import CLASS_NAMES, predict

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    out = OUT / "research_subset"
    items = n_per_class(official_test_images(), n)
    model, info, processor, device = _load()
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    main_ex, attn_ex, gallery = {}, {}, []
    for cls in CLASS_ORDER:
        cls_items = [(lab, p) for lab, p in items if lab == cls]
        if not cls_items:
            continue
        for k, (_lab, path) in enumerate(cls_items):
            pil, pv = _prepare_image(path, processor, device)
            pred, probs = predict(model, pv)
            methods = ALL_LOCAL if k == 0 else ["gradcam"]
            res = explain_image(model, info, pil, pv, pred, methods, out / "maps", path.stem, save_visuals=False)
            if k == 0:
                main_ex[cls] = _main_example(res, pil, load_mask(path, size=(224, 224)), cls, pred, probs)
                attn_ex[cls] = _attention_example(res, pil, cls, pred, probs)
            if res.get("gradcam") is not None:
                gallery.append({"image": res["gradcam"].normalized_map, "mri": pil.resize((224, 224)), "overlay": True,
                                "caption": f"{cls} {path.stem[-12:]} pred={CLASS_NAMES[pred]} P={probs[pred]:.2f}"})
    make_main_figure(main_ex, fig_dir / "main_xai.png", fig_dir / "main_xai.pdf")
    make_attention_figure(attn_ex, fig_dir / "attention.png", fig_dir / "attention.pdf")
    for cls in CLASS_ORDER:
        cls_gallery = [g for g in gallery if g["caption"].startswith(cls + " ")]
        if cls_gallery:
            make_gallery(f"Grad-CAM: {cls} (first {n} official-test images)", cls_gallery,
                         fig_dir / f"gradcam_gallery_{cls}.png", fig_dir / f"gradcam_gallery_{cls}.pdf", ncols=5)
    print(f"Figures written to {fig_dir}")
