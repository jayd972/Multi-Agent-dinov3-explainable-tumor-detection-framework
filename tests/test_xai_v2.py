"""v2 XAI pipeline: integrity, fingerprints, completeness gate, method corrections, selection, statistics.

Everything runs on synthetic data and toy models; nothing here reads the real cohort or test masks.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from xai.integrity import ImageRecord, IntegrityError

# ---------------------------------------------------------------- toy attention ViT (1 CLS + 4 registers)

N_REG = 4


class ToyAttnBlock(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.last_attn = None

    def forward(self, h):
        b, t, d = h.shape
        q, k, v = self.qkv(self.ln1(h)).reshape(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = torch.softmax(q @ k.transpose(-1, -2) / (d // self.heads) ** 0.5, dim=-1)
        self.last_attn = a
        h = h + self.proj((a @ v).transpose(1, 2).reshape(b, t, d))
        return h + self.mlp(self.ln2(h))


class ToyAttnBackbone(nn.Module):
    def __init__(self, img=32, p=8, d=16, heads=2, n_layers=3):
        super().__init__()
        self.config = SimpleNamespace(num_register_tokens=N_REG, patch_size=p, image_size=img,
                                      _attn_implementation="eager")
        self.embed = nn.Conv2d(3, d, p, p)
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        self.reg = nn.Parameter(torch.randn(1, N_REG, d) * 0.1)
        self.layer = nn.ModuleList([ToyAttnBlock(d, heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d)

    def forward(self, pixel_values=None, output_attentions=False, **kw):
        x = self.embed(pixel_values).flatten(2).transpose(1, 2)
        b = x.shape[0]
        h = torch.cat([self.cls.expand(b, -1, -1), self.reg.expand(b, -1, -1), x], dim=1)
        attns = []
        for blk in self.layer:
            h = blk(h)
            attns.append(blk.last_attn)
        return SimpleNamespace(last_hidden_state=self.norm(h), attentions=tuple(attns) if output_attentions else None)


class ToyAttnViT(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.backbone = ToyAttnBackbone(**kw)
        self.classifier = nn.Linear(self.backbone.norm.normalized_shape[0], 4)

    def forward(self, pixel_values=None, **kw):
        return self.classifier(self.backbone(pixel_values=pixel_values).last_hidden_state[:, 0])


INFO = {"checkpoint_path": "toy", "checkpoint_sha256": "ckpt-A", "model_id": "toy", "model_revision": "r0"}


@pytest.fixture
def vit():
    torch.manual_seed(0)
    return ToyAttnViT().eval()


def _img(seed: int, size: int = 32) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(1, 3, size, size, generator=g)


# ---------------------------------------------------------------- synthetic cleaned package


def _write_case(root: Path, split: str, label: str, stem: str, rng, tumor: bool, size: int = 32):
    rel = f"classification_task/{split}/{label}/{stem}.jpg"
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(p, quality=95)
    data = p.read_bytes()
    row = {"relative_path": rel, "split": split, "class_name": label, "sha256_bytes": hashlib.sha256(data).hexdigest()}
    seg = None
    if tumor:
        img_rel = f"segmentation_task/{split}/images/{stem}.jpg"
        mask_rel = f"segmentation_task/{split}/masks/{stem}.png"
        (root / img_rel).parent.mkdir(parents=True, exist_ok=True)
        (root / mask_rel).parent.mkdir(parents=True, exist_ok=True)
        (root / img_rel).write_bytes(data)
        m = np.zeros((size, size), np.uint8)
        y0, x0 = rng.integers(2, size // 2, 2)
        m[y0:y0 + 8, x0:x0 + 8] = 255
        Image.fromarray(m, mode="L").save(root / mask_rel)
        seg = {
            "split": split, "class": label, "stem": stem, "classification_clean_relative_path": rel,
            "segmentation_image_clean_relative_path": img_rel, "mask_clean_relative_path": mask_rel,
            "classification_sha256_bytes": row["sha256_bytes"], "classification_sha256_pixels": "px-" + stem,
            "official_segmentation_image_sha256_bytes": row["sha256_bytes"],
            "official_segmentation_image_sha256_pixels": "px-" + stem,
            "official_image_byte_match": "True", "official_image_decoded_pixel_match": "True",
            "mask_sha256_bytes": hashlib.sha256((root / mask_rel).read_bytes()).hexdigest(),
            "image_width": size, "image_height": size, "mask_width": size, "mask_height": size, "mask_mode": "L",
            "mask_unique_values": "0;255", "mask_foreground_pixels": int((m > 0).sum()),
            "mask_total_pixels": size * size, "mask_foreground_fraction": float((m > 0).mean()),
        }
    return row, seg


def make_package(root: Path, split="test", partition="test", per_class=2, seed=0):
    rng = np.random.default_rng(seed)
    rows, segs = [], []
    k = 0
    for label in ("glioma", "meningioma", "no_tumor", "pituitary"):
        for i in range(per_class):
            stem = f"brisc_{split}_{label[:2]}_{i:03d}"
            row, seg = _write_case(root, split, label, stem, rng, label != "no_tumor")
            row.update({"partition": partition, "phash_component_id": f"phash_{label}_{i}"})
            rows.append(row)
            k += 1
            if seg:
                segs.append(seg)
    (root / "cleaning_metadata").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(segs).to_csv(root / "cleaning_metadata" / "segmentation_manifest.csv", index=False)
    return pd.DataFrame(rows)


def _pair(root, cohort):
    from xai.integrity import load_segmentation_manifest, pair_records

    return pair_records(cohort, load_segmentation_manifest(root), root)


def _rewrite_manifest(root, fn):
    path = root / "cleaning_metadata" / "segmentation_manifest.csv"
    seg = pd.read_csv(path, dtype=str, keep_default_na=False)
    fn(seg).to_csv(path, index=False)


# ---------------------------------------------------------------- 1. manifest pairing and integrity


def test_manifest_pairing_verifies_every_tumor_image(tmp_path):
    from xai.integrity import check_counts

    cohort = make_package(tmp_path)
    recs = _pair(tmp_path, cohort)
    assert len(recs) == 8 and sum(r.is_tumor for r in recs) == 6
    for r in recs:
        if r.is_tumor:
            assert Path(r.mask_path).stem == r.image_id and "segmentation_task/test/masks" in Path(r.mask_path).as_posix()
            assert r.mask_sha256 == hashlib.sha256(Path(r.mask_path).read_bytes()).hexdigest()
        else:
            assert r.mask_path is None
    assert check_counts(recs, {"n_images": 8, "n_tumor": 6})["n_tumor_images_with_verified_mask"] == 6
    with pytest.raises(IntegrityError):
        check_counts(recs, {"n_images": 9, "n_tumor": 6})


def test_duplicate_manifest_rows_are_rejected(tmp_path):
    from xai.integrity import load_segmentation_manifest

    make_package(tmp_path)
    _rewrite_manifest(tmp_path, lambda s: pd.concat([s, s.iloc[:1]], ignore_index=True))
    with pytest.raises(IntegrityError, match="duplicate"):
        load_segmentation_manifest(tmp_path)


def test_missing_manifest_entry_is_rejected(tmp_path):
    cohort = make_package(tmp_path)
    _rewrite_manifest(tmp_path, lambda s: s.iloc[1:])
    with pytest.raises(IntegrityError, match="no segmentation manifest entry"):
        _pair(tmp_path, cohort)


def test_wrong_mask_path_or_split_is_rejected(tmp_path):
    cohort = make_package(tmp_path)

    def other_dir(s):
        s.loc[0, "mask_clean_relative_path"] = s.loc[0, "mask_clean_relative_path"].replace("/test/", "/train/")
        return s

    _rewrite_manifest(tmp_path, other_dir)
    with pytest.raises(IntegrityError):
        _pair(tmp_path, cohort)


def test_no_tumor_with_manifest_entry_is_rejected(tmp_path):
    cohort = make_package(tmp_path)

    def add_no_tumor(s):
        extra = s.iloc[:1].copy()
        nt = cohort[cohort.class_name == "no_tumor"].iloc[0]
        extra["stem"] = Path(nt.relative_path).stem
        extra["mask_clean_relative_path"] = "segmentation_task/test/masks/x.png"
        extra["classification_clean_relative_path"] = nt.relative_path
        return pd.concat([s, extra], ignore_index=True)

    _rewrite_manifest(tmp_path, add_no_tumor)
    with pytest.raises(IntegrityError, match="no_tumor"):
        _pair(tmp_path, cohort)


def test_mask_hash_mismatch_is_rejected(tmp_path):
    cohort = make_package(tmp_path)
    seg = pd.read_csv(tmp_path / "cleaning_metadata" / "segmentation_manifest.csv")
    mask = tmp_path / seg.loc[0, "mask_clean_relative_path"]
    arr = np.asarray(Image.open(mask)).copy()
    arr[0, 0] = 255
    Image.fromarray(arr, mode="L").save(mask)
    with pytest.raises(IntegrityError, match="mask SHA-256"):
        _pair(tmp_path, cohort)


def test_image_hash_and_pixel_mismatch_are_rejected(tmp_path):
    cohort = make_package(tmp_path)
    seg = pd.read_csv(tmp_path / "cleaning_metadata" / "segmentation_manifest.csv")
    seg_img = tmp_path / seg.loc[0, "segmentation_image_clean_relative_path"]
    Image.fromarray(np.zeros((32, 32, 3), np.uint8)).save(seg_img, quality=95)
    with pytest.raises(IntegrityError, match="segmentation image SHA-256"):
        _pair(tmp_path, cohort)
    cohort2 = make_package(tmp_path / "b")
    cls = tmp_path / "b" / cohort2.iloc[0].relative_path
    cls.write_bytes(cls.read_bytes() + b"\0")
    with pytest.raises(IntegrityError, match="classification image SHA-256"):
        _pair(tmp_path / "b", cohort2)


def test_soft_edge_masks_binarize_at_128_to_manifest_count_and_empty_masks_are_rejected(tmp_path):
    from xai.integrity import load_mask

    cohort = make_package(tmp_path)
    seg_path = tmp_path / "cleaning_metadata" / "segmentation_manifest.csv"
    seg = pd.read_csv(seg_path, dtype=str, keep_default_na=False)
    mask = tmp_path / seg.loc[0, "mask_clean_relative_path"]
    arr = np.asarray(Image.open(mask)).copy()
    core = int((arr > 0).sum())
    halo = np.zeros_like(arr, dtype=bool)
    halo[1:, :] |= arr[:-1, :] > 0
    halo &= arr == 0
    soft = arr.copy()
    soft[halo] = 7  # anti-aliased edge below the 128 cut
    soft[arr > 0] = 250
    Image.fromarray(soft, mode="L").save(mask)
    seg.loc[0, "mask_sha256_bytes"] = hashlib.sha256(mask.read_bytes()).hexdigest()
    seg.to_csv(seg_path, index=False)
    recs = {r.image_id: r for r in _pair(tmp_path, cohort)}
    rec = recs[Path(seg.loc[0, "classification_clean_relative_path"]).stem]
    assert rec.mask_foreground_pixels == core and int(load_mask(rec).sum()) == core
    seg.loc[0, "mask_foreground_pixels"] = str(core + int(halo.sum()))  # a manifest counting value > 0
    seg.to_csv(seg_path, index=False)
    with pytest.raises(IntegrityError, match="foreground"):
        _pair(tmp_path, cohort)
    seg.loc[0, "mask_foreground_pixels"] = str(core)
    Image.fromarray(np.zeros_like(arr), mode="L").save(mask)
    seg.loc[0, "mask_sha256_bytes"] = hashlib.sha256(mask.read_bytes()).hexdigest()
    seg.loc[0, "mask_unique_values"] = "0"
    seg.to_csv(seg_path, index=False)
    with pytest.raises(IntegrityError):
        _pair(tmp_path, cohort)


def test_missing_phash_component_is_rejected(tmp_path):
    from xai.integrity import validate_components

    cohort = make_package(tmp_path)
    bad = cohort.copy()
    bad.loc[0, "phash_component_id"] = ""
    with pytest.raises(IntegrityError, match="pHash"):
        _pair(tmp_path, bad)
    frame = pd.DataFrame({"image_id": ["a", "b"], "true_label": ["glioma", "glioma"],
                          "phash_component_id": ["phash_1", "image:b"]})
    with pytest.raises(IntegrityError, match="pHash"):
        validate_components(frame)
    mixed = pd.DataFrame({"image_id": ["a", "b"], "true_label": ["glioma", "pituitary"],
                          "phash_component_id": ["phash_1", "phash_1"]})
    with pytest.raises(IntegrityError, match="span"):
        validate_components(mixed)


def test_legacy_mask_finder_refuses_ambiguous_matches(tmp_path, monkeypatch):
    from xai import masks

    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        Image.fromarray(np.zeros((4, 4), np.uint8)).save(d / "img1.png")
    monkeypatch.setattr(masks, "_mask_search_roots", lambda: [a, b])
    with pytest.raises(masks.AmbiguousMaskError):
        masks.find_mask_for_image(tmp_path / "img1.jpg")
    monkeypatch.setattr(masks, "_mask_search_roots", lambda: [a, a])
    assert masks.find_mask_for_image(tmp_path / "img1.jpg") == (a / "img1.png").resolve()


def test_load_image_and_mask_recheck_hashes(tmp_path):
    from xai.integrity import load_image, load_mask

    cohort = make_package(tmp_path)
    rec = next(r for r in _pair(tmp_path, cohort) if r.is_tumor)
    assert load_image(rec).size == (32, 32)
    assert set(np.unique(load_mask(rec, size=(224, 224)))) == {0, 1}
    Path(rec.mask_path).write_bytes(Path(rec.mask_path).read_bytes() + b"\0")
    with pytest.raises(IntegrityError, match="changed"):
        load_mask(rec)


# ---------------------------------------------------------------- 2. fingerprints and cache


def _ctx(model, **over):
    from xai.runner import RunContext

    kw = dict(model=model, info=dict(INFO), preprocess=lambda pil: _to_tensor(pil),
              processor_settings={"size": 32, "mean": [0.5, 0.5, 0.5]}, cohort_fingerprint="cohort-A",
              code_version={"source_sha256": "code-A"})
    kw.update(over)
    return RunContext(**kw)


def _to_tensor(pil):
    return torch.from_numpy(np.asarray(pil.convert("RGB"), dtype=np.float32) / 255.0).permute(2, 0, 1)[None]


def _record(img_sha="img-A", image_id="im0", tumor=False, partition="test"):
    return ImageRecord(image_id, "x.jpg", "x.jpg", "glioma" if tumor else "no_tumor", partition, partition,
                       "phash_0", img_sha, tumor, "m.png" if tumor else None, "mask-A" if tumor else None)


def test_map_identity_has_every_required_field():
    from xai import fingerprint as fp

    kw = dict(checkpoint_sha256="c", image_sha256="i", target_class=1, model_id="m", model_revision="r",
              processor_settings={"a": (1, 2)}, method="gradcam", method_config={"target_block": 10},
              code_version={"source_sha256": "s"}, cohort_fingerprint="h", threshold_fingerprint="t")
    ident = fp.map_identity(**kw)
    assert set(fp.MAP_IDENTITY_FIELDS) <= set(ident) and ident["processor_settings"] == {"a": [1, 2]}
    for k in fp.MAP_IDENTITY_FIELDS:
        changed = dict(kw)
        if k == "code_version":
            changed[k] = {"source_sha256": "s2"}
        else:
            changed[k] = {"other": 1} if isinstance(kw[k], dict) else ("zz" if isinstance(kw[k], str) else 3)
        assert fp.map_identity(**changed)["digest"] != ident["digest"], k
    with pytest.raises(ValueError):
        fp.map_identity(**{k: v for k, v in kw.items() if k != "cohort_fingerprint"})


def test_cache_reused_only_on_full_fingerprint_match(vit, tmp_path):
    from xai.methods import resolve_method_config
    from xai.runner import compute_map

    x = _img(1)
    cfg = resolve_method_config("gradcam", {"target_block": 1})
    rec = _record()
    a = compute_map(_ctx(vit), rec, x, 0, "gradcam", cfg, tmp_path, "thr-A")
    assert a.status == "OK" and not a.cached
    assert compute_map(_ctx(vit), rec, x, 0, "gradcam", cfg, tmp_path, "thr-A").cached
    variants = [
        dict(ctx=_ctx(vit, info={**INFO, "checkpoint_sha256": "ckpt-B"})),
        dict(ctx=_ctx(vit, code_version={"source_sha256": "code-B"})),
        dict(ctx=_ctx(vit, cohort_fingerprint="cohort-B")),
        dict(ctx=_ctx(vit, processor_settings={"size": 64})),
        dict(ctx=_ctx(vit, info={**INFO, "model_revision": "r1"})),
        dict(rec=_record(img_sha="img-B")),
        dict(target=1),
        dict(cfg=resolve_method_config("hirescam", {"target_block": 1}), method="hirescam"),
        dict(cfg=resolve_method_config("gradcam", {"target_block": 0})),
        dict(thr="thr-B"),
    ]
    for v in variants:
        out = compute_map(v.get("ctx", _ctx(vit)), v.get("rec", rec), x, v.get("target", 0), v.get("method", "gradcam"),
                          v.get("cfg", cfg), tmp_path / "v", v.get("thr", "thr-A"))
        assert out.cached is False, v
        # Same checkpoint SHA but a different map identity must not hit the original cache entry.
        out2 = compute_map(v.get("ctx", _ctx(vit)), v.get("rec", rec), x, v.get("target", 0),
                           v.get("method", "gradcam"), v.get("cfg", cfg), tmp_path, v.get("thr", "thr-A"))
        assert out2.cached is False, v
        compute_map(_ctx(vit), rec, x, 0, "gradcam", cfg, tmp_path, "thr-A")


def test_rejections_cached_but_method_failures_not(vit, tmp_path, monkeypatch):
    from xai import runner
    from xai.methods import resolve_method_config

    x = _img(2)
    cfg = resolve_method_config("gradcam", {"target_block": 2})  # last block: patch tokens get no gradient
    out = runner.compute_map(_ctx(vit), _record(), x, 0, "gradcam", cfg, tmp_path, "t")
    assert out.status == "REJECTED_ZERO_GRADIENT"
    assert runner.compute_map(_ctx(vit), _record(), x, 0, "gradcam", cfg, tmp_path, "t").cached

    def boom(*a, **k):
        raise ValueError("bug")

    monkeypatch.setitem(runner.METHOD_REGISTRY, "center_bias_baseline", boom)
    cfg2 = resolve_method_config("center_bias_baseline")
    out = runner.compute_map(_ctx(vit), _record(), x, 0, "center_bias_baseline", cfg2, tmp_path, "t")
    assert out.status == "METHOD_FAILED"
    assert not (tmp_path / "im0" / "center_bias_baseline" / "fingerprint.json").exists()


# ---------------------------------------------------------------- 3. completeness gate


def _gate_frame(records, methods, drop=None, status=None, nan=None):
    rows = []
    for r in records:
        for m in methods:
            row = {"image_id": r.image_id, "method": m, "status": "OK", "map_finite": True, "map_std": 0.2,
                   "deletion_auc": 0.1, "insertion_auc": 0.5}
            if r.is_tumor:
                row.update({"dice": 0.3, "iou": 0.2, "pointing_game": 1.0, "mass_inside": 0.4})
            rows.append(row)
    df = pd.DataFrame(rows)
    if drop:
        df = df.drop(index=drop)
    if status:
        df.loc[status[0], "status"] = status[1]
    if nan:
        df.loc[nan[0], nan[1]] = np.nan
    return df


def test_completeness_gate_exact_cohort(tmp_path):
    from xai.completeness import CompletenessError, evaluate_completeness, write_and_enforce

    recs = [_record(image_id=f"im{i}", tumor=i % 2 == 0) for i in range(6)]
    methods = ["gradcam", "occlusion"]
    exp = {"n_images": 6, "n_tumor": 3}
    assert evaluate_completeness(_gate_frame(recs, methods), recs, methods, [], exp)["passed"]

    def failed(df, failures=(), expected=exp):
        rep = evaluate_completeness(df, recs, methods, list(failures), expected)
        return {c["name"] for c in rep["checks"] if not c["passed"]}

    assert "all_images_present" in failed(_gate_frame(recs, methods, drop=[0, 1]))
    assert "every_evaluated_method_has_exactly_one_row_per_image" in failed(_gate_frame(recs, methods, drop=[1]))
    dup = pd.concat([_gate_frame(recs, methods), _gate_frame(recs, methods).iloc[:1]])
    assert "no_duplicate_image_method_rows" in failed(dup)
    assert "no_method_failed" in failed(_gate_frame(recs, methods, status=(0, "METHOD_FAILED")))
    assert "rejection_rate_within_cap_for_required_methods" in failed(
        _gate_frame(recs, methods, status=(2, "REJECTED_CONSTANT_MAP")))
    one_rejected = _gate_frame(recs, methods, status=(2, "REJECTED_CONSTANT_MAP"))
    one_rejected["status_detail"] = None
    one_rejected.loc[2, "status_detail"] = "REJECTED_CONSTANT_MAP: map std 0"
    assert evaluate_completeness(one_rejected, recs, methods, [], exp, max_rejection_rate=0.2)["passed"]
    capped = evaluate_completeness(one_rejected, recs, methods, [], exp, max_rejection_rate=0.05)
    assert {c["name"] for c in capped["checks"] if not c["passed"]} == {"rejection_rate_within_cap_for_required_methods"}
    assert evaluate_completeness(one_rejected, recs, ["occlusion"], [], exp, max_rejection_rate=0.0,
                                 evaluated_methods=methods)["passed"]  # gradcam evaluated as supplementary
    one_rejected.loc[2, "status_detail"] = None
    assert "every_rejection_is_explicit" in {
        c["name"] for c in evaluate_completeness(one_rejected, recs, methods, [], exp, max_rejection_rate=0.2)["checks"]
        if not c["passed"]}
    assert "every_status_is_known" in failed(_gate_frame(recs, methods, status=(2, "CONSTANT_MAP")))
    assert "no_missing_or_nonfinite_required_metric" in failed(_gate_frame(recs, methods, nan=(0, "dice")))
    assert "no_missing_or_nonfinite_required_metric" in failed(_gate_frame(recs, methods, nan=(3, "insertion_auc")))
    bad_map = _gate_frame(recs, methods)
    bad_map.loc[0, "map_std"] = 0.0
    assert "ok_rows_have_finite_nonconstant_maps" in failed(bad_map)
    assert "no_image_skipped_after_failure" in failed(_gate_frame(recs, methods), [{"image_id": "im0"}])
    assert "expected_cohort_size" in failed(_gate_frame(recs, methods), expected={"n_images": 990, "n_tumor": 851})
    no_mask = [ImageRecord("im0", "x", "x", "glioma", "test", "test", "phash_0", "s", True)] + recs[1:]
    assert "all_tumor_images_have_verified_masks" in {
        c["name"] for c in evaluate_completeness(_gate_frame(no_mask, methods), no_mask, methods, [], None)["checks"]
        if not c["passed"]}
    rep = evaluate_completeness(_gate_frame(recs, methods, drop=[0]), recs, methods, [], exp)
    with pytest.raises(CompletenessError):
        write_and_enforce(rep, tmp_path / "report.json")
    assert json.loads((tmp_path / "report.json").read_text())["passed"] is False


# ---------------------------------------------------------------- 4. constant / NaN maps


def test_constant_and_nonfinite_maps_are_rejected():
    from xai.methods._common import finish
    from xai.result import MapRejected, check_map

    for heat, status in ((np.ones((4, 4)), "REJECTED_CONSTANT_MAP"),
                         (np.array([[0.0, np.nan], [1.0, 2.0]]), "REJECTED_NONFINITE_MAP"),
                         (np.zeros((0, 0)), "REJECTED_EMPTY_MAP")):
        with pytest.raises(MapRejected) as e:
            check_map("m", heat)
        assert e.value.status == status
    with pytest.raises(MapRejected):
        finish("m", "a", np.full((4, 4), 3.0), 0, 0, np.ones(4) / 4, (16, 16), {}, 0.0, upsample_to=16)


# ---------------------------------------------------------------- 5. rollout multiplication order


def test_rollout_product_multiplies_later_layers_on_the_left():
    from xai.methods.rollout import rollout_product

    a0 = torch.tensor([[0.5, 0.5], [0.0, 1.0]])
    a1 = torch.tensor([[1.0, 0.0], [0.3, 0.7]])
    eye = torch.eye(2)
    got = rollout_product([a0, a1], add_identity=True, row_normalize=False)
    official = (a1 + eye) @ (a0 + eye)
    reversed_order = (a0 + eye) @ (a1 + eye)
    assert torch.allclose(got, official)
    assert not torch.allclose(official, reversed_order)
    a2 = torch.tensor([[0.2, 0.8], [0.6, 0.4]])
    three = rollout_product([a0, a1, a2], start_layer=1)
    assert torch.allclose(three, (a2 + eye) @ (a1 + eye))
    norm = rollout_product([a0, a1], row_normalize=True)
    m0 = (a0 + eye) / (a0 + eye).sum(-1, keepdim=True)
    m1 = (a1 + eye) / (a1 + eye).sum(-1, keepdim=True)
    assert torch.allclose(norm, m1 @ m0)


def test_gradient_weighted_rollout_matches_formula(vit):
    from xai.methods.rollout import run_gradient_weighted_attention_rollout
    from xai.tokens import upsample, normalize_minmax

    x = _img(3)
    res = run_gradient_weighted_attention_rollout(vit, x, 2, INFO)
    out = vit.backbone(pixel_values=x, output_attentions=True)
    s = vit.classifier(out.last_hidden_state[:, 0])[0, 2]
    grads = torch.autograd.grad(s, out.attentions)
    t = out.attentions[0].shape[-1]
    r = torch.eye(t)
    for a, g in zip(out.attentions, grads):
        r = ((g * a).clamp(min=0).mean(1)[0] + torch.eye(t)) @ r
    heat = r[0, 1 + N_REG:].detach().numpy().reshape(4, 4)
    want = normalize_minmax(upsample(heat, 32))
    assert np.allclose(res.normalized_map, want, atol=1e-5)
    assert res.config["layers_included"] == [0, 1, 2]
    assert "later layers on the left" in res.config["multiplication_order"]


# ---------------------------------------------------------------- 6. DINOv3 token layout and LeGrad


def test_dinov3_token_layout_assertions():
    from xai.tokens import assert_dinov3_paper_layout, assert_token_layout

    bb = SimpleNamespace(config=SimpleNamespace(num_register_tokens=4, patch_size=16, image_size=224))
    lay = assert_token_layout(bb, 201, (224, 224))
    assert lay == {"n_tokens": 201, "n_register_tokens": 4, "n_patches": 196, "grid_h": 14, "grid_w": 14}
    assert_dinov3_paper_layout(lay)
    for n in (197, 200, 202):
        with pytest.raises(RuntimeError, match="misaligned"):
            assert_token_layout(bb, n, (224, 224))
    with pytest.raises(RuntimeError):
        assert_dinov3_paper_layout({**lay, "n_register_tokens": 0})
    with pytest.raises(RuntimeError):
        assert_token_layout(bb, 201, (230, 224))


def _manual_legrad(model, x, target, layers):
    from xai.tokens import normalize_minmax, upsample

    stored = {}
    hs = [model.backbone.layer[i].register_forward_hook(lambda m, i_, o, k=i: stored.__setitem__(k, o))
          for i in layers]
    out = model.backbone(pixel_values=x, output_attentions=True)
    for h in hs:
        h.remove()
    sig = []
    for i in layers:
        s = model.classifier(model.backbone.norm(stored[i].mean(dim=1)))[0, target]
        (g,) = torch.autograd.grad(s, [out.attentions[i]], retain_graph=True)
        sig.append(g.clamp(min=0).mean(1)[0].mean(0))
    e = torch.stack(sig).mean(0)[1 + N_REG:].detach().numpy().reshape(4, 4)
    return normalize_minmax(upsample(e, x.shape[-1]))


def test_legrad_matches_definition_and_drops_special_tokens(vit):
    from xai.methods.legrad import run_legrad

    x = _img(4)
    res = run_legrad(vit, x, 1, INFO)
    assert res.config["layers_included"] == [1, 2]  # official layer_index=-2 on a 3-block model
    assert res.config["n_patches"] == 16 and res.config["grid"] == [4, 4]
    assert res.config["columns_dropped"] == "index 0 (CLS) and 1..4 (registers)"
    assert res.config["query_rows_averaged"] == 1 + N_REG + 16
    assert np.isfinite(res.normalized_map).all() and res.normalized_map.shape == (32, 32)
    assert np.allclose(res.normalized_map, _manual_legrad(vit, x, 1, [1, 2]), atol=1e-5)
    full = run_legrad(vit, x, 1, INFO, {"start_layer": 0})
    assert full.config["layers_included"] == [0, 1, 2]
    assert np.allclose(full.normalized_map, _manual_legrad(vit, x, 1, [0, 1, 2]), atol=1e-5)
    assert np.array_equal(run_legrad(vit, x, 1, INFO).normalized_map, res.normalized_map)
    assert len(res.extras["per_layer_patch_signal"][1]) == 16


# ---------------------------------------------------------------- 7. Grad-CAM fixed block


def test_gradcam_fixed_block_no_fallback(vit):
    from xai.methods.gradcam import GRADCAM_DEFAULTS, run_gradcam
    from xai.result import MapRejected

    assert GRADCAM_DEFAULTS["target_block"] == 10
    x = _img(5)
    with pytest.raises(IndexError):
        run_gradcam(vit, x, 0, INFO)  # block 10 does not exist; no silent earlier block
    with pytest.raises(MapRejected) as e:
        run_gradcam(vit, x, 0, INFO, {"target_block": 2})
    assert e.value.status == "REJECTED_ZERO_GRADIENT"
    res = run_gradcam(vit, x, 0, INFO, {"target_block": 1})
    assert res.config["target_block"] == 1 and res.config["block_fallback"] is False
    assert res.config["signed_fallback"] is False and res.config["relu_applied"] is True
    with pytest.raises(ValueError):
        run_gradcam(vit, x, 0, INFO, {"target_block": 1, "relu": False})
    assert run_gradcam(vit, x, 2, INFO, {"target_block": 1, "variant": "hirescam"}).method == "hirescam"


def test_gradcam_all_negative_cam_is_rejected_not_signed():
    from tests.test_rebuttal_xai import ToyViT
    from xai.methods.gradcam import run_gradcam
    from xai.result import MapRejected

    model = ToyViT(hot=5).eval()
    with torch.no_grad():
        model.classifier[0].weight.mul_(-1)
    with pytest.raises(MapRejected) as e:
        run_gradcam(model, torch.rand(1, 3, 16, 16) + 0.1, 0, INFO, {"target_block": 0})
    assert e.value.status == "REJECTED_CONSTANT_MAP"


# ---------------------------------------------------------------- 8. Integrated Gradients


class _Cubic(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(2, 3, 8, 8))
        self.w.data[0, :, :4, :4] = 0.2
        self.w.data[1] = 0.05
        self.classifier = nn.Identity()

    def forward(self, pixel_values=None, **kw):
        return ((pixel_values[:, None] * self.w[None]).sum(dim=(2, 3, 4))) ** 3


def test_trapezoid_weights_and_completeness():
    from xai.methods.integrated_gradients import completeness, integrated_gradients, trapezoid_weights
    from xai.methods.integrated_gradients import run_integrated_gradients
    from xai.result import MapRejected

    a, w = trapezoid_weights(4)
    assert torch.allclose(a, torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0]))
    assert torch.allclose(w, torch.tensor([0.125, 0.25, 0.25, 0.25, 0.125])) and float(w.sum()) == pytest.approx(1.0)
    m = _Cubic().eval()
    x = torch.rand(1, 3, 8, 8) + 0.5
    attr, fx, fb = integrated_gradients(m, x, torch.zeros_like(x), 0, 1, 2)
    one = completeness(float(attr.sum()), fx, fb, 0.05, 0.01)
    assert one["rel_residual"] == pytest.approx(0.5, rel=1e-3) and not one["passed"]
    attr, fx, fb = integrated_gradients(m, x, torch.zeros_like(x), 0, 128, 16)
    assert completeness(float(attr.sum()), fx, fb, 0.05, 0.01)["passed"]
    with pytest.raises(MapRejected) as e:
        run_integrated_gradients(m, x, 0, INFO, {"steps": 1})
    assert e.value.status == "REJECTED_IG_COMPLETENESS"
    res = run_integrated_gradients(m, x, 0, INFO, {"steps": 128, "batch_size": 16})
    comp = res.extras["completeness"]
    assert comp["passed"] and {"abs_residual", "normalized_residual", "rel_residual", "tolerance"} <= set(comp)
    assert comp["computed_on"].startswith("full signed")
    assert res.config["main_map"] == "positive target evidence"
    assert (res.positive_map >= 0).all() and (res.negative_map >= 0).all()


def test_power_schedule_uses_actual_unequal_intervals_and_nested_ig_matches_direct():
    from xai.methods.integrated_gradients import (
        integrated_gradients,
        integrated_gradients_nested,
        path_alphas,
        trapezoid_weights,
    )

    a, w = trapezoid_weights(4, schedule="power3", dtype=torch.float64)
    assert torch.allclose(a, torch.tensor([0.0, 1 / 64, 8 / 64, 27 / 64, 1.0], dtype=torch.float64))
    d = a[1:] - a[:-1]
    assert torch.allclose(w, torch.cat([d[:1] / 2, (d[:-1] + d[1:]) / 2, d[-1:] / 2]))
    assert float(w.sum()) == pytest.approx(1.0)
    a64, w64 = trapezoid_weights(64, schedule="power3", dtype=torch.float64)
    assert float((w64 * a64 ** 2).sum()) == pytest.approx(1 / 3, rel=1e-3)  # integral of alpha^2 on [0, 1]
    assert torch.allclose(path_alphas(8, "power3")[::2], path_alphas(4, "power3"))
    m = _Cubic().eval()
    x, base = torch.rand(1, 3, 8, 8) + 0.5, torch.rand(1, 3, 8, 8) * 0.1
    nested, fx, fb = integrated_gradients_nested(m, x, base, 0, [16, 32, 64], 8, "power3")
    for steps in (16, 32, 64):
        direct, fx2, fb2 = integrated_gradients(m, x, base, 0, steps, 8, "power3")
        assert torch.allclose(nested[steps], direct, rtol=1e-5, atol=1e-7) and (fx, fb) == (fx2, fb2)
    with pytest.raises(ValueError):
        integrated_gradients_nested(m, x, base, 0, [24, 64], 8)


def test_completeness_normalized_residual_has_protected_denominator():
    from xai.methods.integrated_gradients import completeness

    c = completeness(attr_sum=0.005, f_x=1.0, f_b=1.0, rtol=0.05, atol=0.01)
    assert c["normalized_residual"] == pytest.approx(0.005 / 0.2) and c["passed"] and c["rel_residual"] is None
    for s, fx, fb in ((10.4, 12.0, 2.0), (10.6, 12.0, 2.0), (-0.3, 0.0, 0.2)):
        c = completeness(s, fx, fb, 0.05, 0.01)
        assert c["passed"] == (abs(s - (fx - fb)) <= 0.01 + 0.05 * abs(fx - fb))
        assert c["normalized_residual"] == pytest.approx(abs(s - (fx - fb)) / (abs(fx - fb) + 0.2))


def test_ig_selection_compares_baselines_and_moves_ig_to_supplementary(vit, tmp_path, monkeypatch):
    from xai import paper_config as pc
    from xai import selection as sel
    from xai.v2 import method_plan

    cohort = make_package(tmp_path / "pkg", split="train", partition="validation", per_class=2)
    recs = _pair(tmp_path / "pkg", cohort)
    ctx = _ctx(vit)
    monkeypatch.setattr(pc, "IG_MIN_VALIDITY", 0.0)
    monkeypatch.setattr(pc, "IG_STABILITY_MIN_SPEARMAN", -1.0)
    ok = sel.select_ig_steps(ctx, recs, tmp_path / "a", per_class=1, grid=(16, 32))
    assert {(c["baseline"], c["schedule"]) for c in ok["candidates"]} == {
        (b, s) for b in ("zero", "mean", "blur") for s in ("uniform", "power3")}
    assert ok["criterion_met"] and ok["ig_role"] == "primary" and ok["selected"]["steps"] == 16
    assert len(pd.read_csv(tmp_path / "a" / "ig_steps_per_image.csv")) == 4 * 6 * 2
    assert len(list((tmp_path / "a" / "maps" / "ig_selection").glob("*.json"))) == 4
    monkeypatch.setattr(pc, "IG_MIN_VALIDITY", 1.01)
    bad = sel.select_ig_steps(ctx, recs, tmp_path / "b", per_class=1, grid=(16, 32))
    assert not bad["criterion_met"] and bad["ig_role"] == "supplementary"
    best = max(c["validity"] for c in bad["candidates"])
    assert bad["selected_candidate"]["validity"] == best
    plan = method_plan(False, ig_primary=False)
    assert "integrated_gradients" not in plan["required"]
    assert "integrated_gradients" in plan["supplementary"] and "integrated_gradients" in plan["evaluated"]
    assert "integrated_gradients" in method_plan(False)["required"]


# ---------------------------------------------------------------- 9. occlusion


def test_occlusion_border_coverage():
    from xai.methods.occlusion import coverage_map, window_coords

    for size, ps, st in ((16, 6, 4), (224, 24, 12), (224, 32, 16), (224, 8, 4), (30, 8, 4)):
        cov = coverage_map(size, size, ps, st)
        assert cov.min() >= 1, (size, ps, st)
        coords = window_coords(size, size, ps, st)
        assert max(y for y, _ in coords) == size - ps and max(x for _, x in coords) == size - ps


def test_occlusion_logit_and_no_positive_support(tiny):
    from xai.methods.occlusion import run_occlusion
    from xai.result import MapRejected

    x = torch.zeros(1, 3, 16, 16)
    x[:, :, :8, :8] = 1.0
    res = run_occlusion(tiny, x, 0, INFO, {"patch_size": 8, "stride": 8, "batch_size": 4})
    assert res.config["score"] == "logit" and res.config["coverage_min"] >= 1
    assert (res.original_attribution >= 0).all()
    neg = -x
    with pytest.raises(MapRejected) as e:
        run_occlusion(tiny, neg, 0, INFO, {"patch_size": 8, "stride": 8, "batch_size": 4})
    assert e.value.status == "REJECTED_NO_POSITIVE_SUPPORT"


# ---------------------------------------------------------------- 10. validation selection and leakage


def _records_from_package(root, cohort):
    return _pair(root, cohort)


def test_threshold_selection_refuses_test_records(vit, tmp_path):
    from xai.selection import LeakageError, select_thresholds

    cohort = make_package(tmp_path / "pkg", split="test", partition="test")
    recs = _records_from_package(tmp_path / "pkg", cohort)
    with pytest.raises(LeakageError):
        select_thresholds(_ctx(vit), recs, tmp_path / "sel", ["center_bias_baseline"],
                          {"center_bias_baseline": {"sigma_frac": 0.25}})
    assert not (tmp_path / "sel").exists()
    sneaky = [ImageRecord(**{**r.to_dict(), "partition": "validation"}) for r in recs]
    with pytest.raises(LeakageError):
        select_thresholds(_ctx(vit), sneaky, tmp_path / "sel", ["center_bias_baseline"],
                          {"center_bias_baseline": {"sigma_frac": 0.25}})


def test_component_balanced_sample_is_deterministic():
    from xai.selection import component_balanced_sample

    recs = [ImageRecord(f"im{c}_{k}", "p", "p", lab, "validation", "train", f"phash_{lab}_{c}", "s", False)
            for lab in ("glioma", "pituitary") for c in range(5) for k in range(3)]
    a = component_balanced_sample(recs, 2)
    b = component_balanced_sample(list(reversed(recs)), 2)
    assert [r.image_id for r in a] == [r.image_id for r in b] and len(a) == 4
    assert len({r.phash_component_id for r in a}) == 4 and all(r.image_id.endswith("_0") for r in a)
    assert len(component_balanced_sample(recs, 10)) == 10  # capped by the 5 components per class


def test_full_selection_chain_and_strict_loading(vit, tmp_path):
    from xai import paper_config as pc
    from xai import selection as sel
    from xai.methods import resolve_method_config
    from xai.runner import frozen_method_configs

    cohort = make_package(tmp_path / "pkg", split="train", partition="validation", per_class=2)
    recs = _records_from_package(tmp_path / "pkg", cohort)
    ctx = _ctx(vit)
    sdir = tmp_path / "selection"
    ig = sel.select_ig_steps(ctx, recs, sdir, per_class=1, grid=(32, 64))
    assert ig["selected"]["steps"] in (32, 64) and ig["test_masks_used"] is False
    assert (sdir / "ig_steps_per_image.csv").exists()
    occ = sel.select_occlusion(ctx, recs, sdir, per_class=1,
                               grid=[{"patch_size": 8, "stride": 4, "baseline": "zero", "score": "logit"},
                                     {"patch_size": 16, "stride": 8, "baseline": "blur", "score": "logit"}])
    assert occ["selected"] in [c["config"] for c in occ["candidates"] if c["eligible"]]
    leg = sel.select_legrad_layers(ctx, recs, sdir, per_class=1, grid=(2, 1, 0))
    assert leg["selected"]["start_layer"] in (0, 1, 2)
    entries = occ["selection_set"]
    assert all(e["partition"] == "validation" for e in entries)
    assert {"image_id", "phash_component_id", "image_sha256", "mask_path", "mask_sha256"} <= set(entries[0])
    methods = ["gradcam", "legrad", "center_bias_baseline", "random_baseline"]
    overrides, upstream = sel.selected_method_overrides(ctx, sdir)
    cfgs = frozen_method_configs(methods, overrides)
    cfgs["gradcam"] = resolve_method_config("gradcam", {"target_block": 1})
    th = sel.select_thresholds(ctx, recs, sdir, methods, cfgs, upstream, grid=(0.3, 0.5), random_repeats=2)
    assert th["sampling"]["n"] == 6 and set(th["selected"]) == set(methods)
    with pytest.raises(sel.SelectionError, match="configurations"):
        sel.frozen_run_settings(ctx, sdir, methods)  # gradcam default block 10 != the block used for selection
    with pytest.raises(sel.SelectionError, match="checkpoint"):
        sel.load_selection(_ctx(vit, info={**INFO, "checkpoint_sha256": "other"}), sdir, "occlusion")
    with pytest.raises(sel.SelectionError, match="code"):
        sel.load_selection(_ctx(vit, code_version={"source_sha256": "code-B"}), sdir, "occlusion")
    with pytest.raises(sel.SelectionError, match="cohort"):
        sel.load_selection(_ctx(vit, cohort_fingerprint="cohort-B"), sdir, "thresholds")
    th2 = sel.select_thresholds(ctx, recs, sdir, ["legrad", "center_bias_baseline"],
                                frozen_method_configs(["legrad", "center_bias_baseline"], overrides), upstream,
                                grid=(0.3, 0.5))
    settings = sel.frozen_run_settings(ctx, sdir, ["legrad", "center_bias_baseline"])
    assert settings["thresholds"] == th2["selected"]
    assert settings["method_configs"]["legrad"]["start_layer"] == leg["selected"]["start_layer"]
    with pytest.raises(sel.SelectionError, match="no threshold"):
        sel.frozen_run_settings(ctx, sdir, ["legrad", "center_bias_baseline", "occlusion"])
    (sdir / pc.SELECTION_FILES["occlusion"]).unlink()
    with pytest.raises(sel.SelectionError, match="Missing"):
        sel.frozen_run_settings(ctx, sdir, ["legrad", "center_bias_baseline"])


def test_guard_refuses_legacy_output(tmp_path):
    from xai.paper_config import LEGACY_OUT, OUT_V2, OutputGuardError, guard_output

    with pytest.raises(OutputGuardError):
        guard_output(LEGACY_OUT / "test_overall.csv")
    with pytest.raises(OutputGuardError):
        guard_output(LEGACY_OUT)
    assert guard_output(OUT_V2 / "x") == (OUT_V2 / "x").resolve()
    assert OUT_V2.name == "xai_v2"


# ---------------------------------------------------------------- 11. statistics


def _stats_frame(n=40, comps=None, mixed=False):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        lab = ["glioma", "meningioma"][(i // 2) % 2]
        comp = f"phash_{i // 2}" if comps is None else comps[i]
        if mixed and i == 2:
            comp = "phash_0"
        base = rng.random()
        for m, shift in (("a", 0.0), ("b", 0.1), ("c", 0.0)):
            rows.append({"image_id": f"im{i}", "method": m, "true_label": lab, "is_tumor": True,
                         "mask_available": True, "phash_component_id": comp,
                         "dice": base + shift + rng.normal(0, 0.01), "deletion_auc": base * 0.5})
    return pd.DataFrame(rows)


def test_paired_statistics_shared_estimand_and_holm():
    from xai.stats import holm, paired_comparisons

    df = _stats_frame()
    out = paired_comparisons(df, metrics=["dice", "deletion_auc"], split="toy")
    for metric, grp in out.groupby("metric"):
        assert np.allclose(grp["p_holm"], holm(grp["p_value"].tolist()))
        assert set(grp["holm_family"]) == {f"toy / {metric}: all 3 method pairs"}
    ab = out[(out.metric == "dice") & (out.method_a == "a") & (out.method_b == "b")].iloc[0]
    wide = df.pivot(index="image_id", columns="method", values="dice")
    assert ab["mean_diff"] == pytest.approx((wide["a"] - wide["b"]).mean())
    assert ab["diff_ci_low"] <= ab["mean_diff"] <= ab["diff_ci_high"] < 0
    assert ab["estimand"] == "mean over images of (A - B)" and ab["n_clusters"] == 20
    tie = out[(out.metric == "deletion_auc") & (out.method_a == "a") & (out.method_b == "c")].iloc[0]
    assert tie["p_value"] == 1.0 and tie["mean_diff"] == 0.0
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_statistics_reject_bad_inputs():
    from xai.stats import StatsInputError, cluster_bootstrap_ci, image_level_ci_table, paired_comparisons

    with pytest.raises(StatsInputError, match="span"):
        paired_comparisons(_stats_frame(mixed=True), metrics=["dice"])
    with pytest.raises(StatsInputError, match="pHash"):
        paired_comparisons(_stats_frame(comps=[f"image:im{i}" for i in range(40)]), metrics=["dice"])
    with pytest.raises(StatsInputError):
        paired_comparisons(_stats_frame(), metrics=["tumor_region_confidence_drop"])
    unequal = _stats_frame()
    unequal = unequal.drop(index=unequal[(unequal.method == "b") & (unequal.image_id == "im3")].index)
    with pytest.raises(StatsInputError, match="same images"):
        paired_comparisons(unequal, metrics=["dice"])
    cc = paired_comparisons(unequal, metrics=["dice"], complete_case=True)
    ab = cc[(cc.method_a == "a") & (cc.method_b == "b")].iloc[0]
    assert ab["n_pairs"] == 39 and ab["n_excluded_rejected_maps"] == 1 and "both maps are valid" in ab["estimand"]
    assert cc[(cc.method_a == "a") & (cc.method_b == "c")].iloc[0]["n_excluded_rejected_maps"] == 0
    nan = _stats_frame()
    nan.loc[0, "dice"] = np.nan
    with pytest.raises(StatsInputError, match="non-finite"):
        paired_comparisons(nan, metrics=["dice"])
    with pytest.raises(StatsInputError):
        cluster_bootstrap_ci([1.0, 2.0], ["a", "b"])
    img = _stats_frame().drop_duplicates("image_id").assign(tumor_region_confidence_drop=0.2)
    t = image_level_ci_table(img, metrics=["tumor_region_confidence_drop"])
    assert len(t) == 1 and t.iloc[0]["n"] == 40
    with pytest.raises(StatsInputError):
        image_level_ci_table(_stats_frame().assign(tumor_region_confidence_drop=0.2))


# ---------------------------------------------------------------- 12. synthetic end-to-end smoke


SMOKE_METHODS = ["gradcam", "gradient_weighted_attention_rollout", "legrad", "integrated_gradients", "occlusion",
                 "random_baseline", "center_bias_baseline"]


def _smoke_setup(vit, tmp_path):
    from xai.methods import resolve_method_config

    cohort = make_package(tmp_path / "pkg", split="test", partition="test", per_class=2)
    recs = _pair(tmp_path / "pkg", cohort)
    cfgs = {m: resolve_method_config(m) for m in SMOKE_METHODS}
    cfgs["gradcam"] = resolve_method_config("gradcam", {"target_block": 1})
    cfgs["legrad"] = resolve_method_config("legrad", {"start_layer": 1})
    cfgs["integrated_gradients"] = resolve_method_config("integrated_gradients", {"steps": 64, "batch_size": 16})
    # Black ("zero") patches raise this random toy model's logit on some images (no positive support).
    cfgs["occlusion"] = resolve_method_config("occlusion", {"patch_size": 8, "stride": 4, "baseline": "blur"})
    thresholds = {m: 0.5 for m in SMOKE_METHODS}
    return recs, cfgs, thresholds


def test_synthetic_gated_run_resume_and_summaries(vit, tmp_path, capsys):
    from xai.runner import evaluate_partition
    from xai.summaries import write_summaries

    recs, cfgs, thresholds = _smoke_setup(vit, tmp_path)
    out = tmp_path / "xai_v2"
    ctx = _ctx(vit)
    res = evaluate_partition(ctx, recs, SMOKE_METHODS, cfgs, thresholds, "thr-A", out, "test", SMOKE_METHODS,
                             random_repeats=2, expected={"n_images": 8, "n_tumor": 6})
    assert res["completeness"]["passed"]
    df = res["per_image"]
    assert len(df) == 8 * len(SMOKE_METHODS) and set(df["status"]) == {"OK"}
    assert "tumor_region_confidence_drop" not in df.columns
    assert res["image_level"]["image_id"].is_unique and len(res["image_level"]) == 8
    assert (out / "test_completeness_report.json").exists()
    assert df["run_fingerprint"].notna().all() and df["map_fingerprint"].notna().all()
    capsys.readouterr()
    evaluate_partition(ctx, recs, SMOKE_METHODS, cfgs, thresholds, "thr-A", out, "test", SMOKE_METHODS,
                       random_repeats=2, expected={"n_images": 8, "n_tumor": 6})
    assert capsys.readouterr().out.count("reuse (fingerprints match)") == 8
    res2 = evaluate_partition(_ctx(vit, code_version={"source_sha256": "code-B"}), recs, SMOKE_METHODS, cfgs,
                              thresholds, "thr-A", out, "test", SMOKE_METHODS, random_repeats=2,
                              expected={"n_images": 8, "n_tumor": 6})
    assert "reuse" not in capsys.readouterr().out
    assert set(res2["per_image"]["run_fingerprint"]).isdisjoint(set(df["run_fingerprint"]))
    settings = {"method_configs": cfgs, "thresholds": thresholds, "selection_files": {}}
    summary = write_summaries(res2["per_image"], res2["image_level"], out, "test", res2["completeness"], settings,
                              INFO, extra={"random_repeats": 2})
    paired = pd.read_csv(out / "test_paired_tests.csv")
    assert set(paired["metric"]) <= {"dice", "iou", "pointing_game", "mass_inside", "deletion_auc", "insertion_auc"}
    assert len(paired[paired.metric == "dice"]) == len(SMOKE_METHODS) * (len(SMOKE_METHODS) - 1) // 2
    assert (out / "test_image_level_ci.csv").exists() and summary["n_images"] == 8


def test_synthetic_run_stops_on_cuda_failure_and_resumes(vit, tmp_path, monkeypatch):
    from xai import runner

    recs, cfgs, thresholds = _smoke_setup(vit, tmp_path)
    out = tmp_path / "xai_v2"
    real = runner.METHOD_REGISTRY["center_bias_baseline"]
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("CUDA error: an illegal memory access was encountered")
        return real(*a, **k)

    monkeypatch.setitem(runner.METHOD_REGISTRY, "center_bias_baseline", flaky)
    with pytest.raises(runner.FatalRunError, match="CUDA"):
        runner.evaluate_partition(_ctx(vit), recs, SMOKE_METHODS, cfgs, thresholds, "t", out, "test", SMOKE_METHODS,
                                  2, {"n_images": 8, "n_tumor": 6})
    assert (out / "test_failures.jsonl").read_text().strip()
    assert not (out / "test_summary.json").exists()
    monkeypatch.setitem(runner.METHOD_REGISTRY, "center_bias_baseline", real)
    res = runner.evaluate_partition(_ctx(vit), recs, SMOKE_METHODS, cfgs, thresholds, "t", out, "test",
                                    SMOKE_METHODS, 2, {"n_images": 8, "n_tumor": 6})
    assert res["completeness"]["passed"] and len(res["completeness"]["failures_logged"]) == 1


def test_synthetic_run_stops_on_zero_gradient_and_gate_blocks_rejections(vit, tmp_path):
    from xai.completeness import CompletenessError
    from xai.methods import resolve_method_config
    from xai.runner import FatalRunError, evaluate_partition

    recs, cfgs, thresholds = _smoke_setup(vit, tmp_path)
    bad = {**cfgs, "gradcam": resolve_method_config("gradcam", {"target_block": 2})}
    with pytest.raises(FatalRunError, match="structural"):
        evaluate_partition(_ctx(vit), recs, SMOKE_METHODS, bad, thresholds, "t", tmp_path / "a", "test",
                           SMOKE_METHODS, 2, {"n_images": 8, "n_tumor": 6})
    ig_bad = {**cfgs, "integrated_gradients": resolve_method_config("integrated_gradients", {"steps": 1,
                                                                                            "atol": 0.0, "rtol": 0.0})}
    with pytest.raises(CompletenessError):
        evaluate_partition(_ctx(vit), recs, SMOKE_METHODS, ig_bad, thresholds, "t", tmp_path / "b", "test",
                           SMOKE_METHODS, 2, {"n_images": 8, "n_tumor": 6})
    rep = json.loads((tmp_path / "b" / "test_completeness_report.json").read_text())
    assert not rep["passed"] and not (tmp_path / "b" / "test_summary.json").exists()
    with pytest.raises(Exception, match="threshold"):
        evaluate_partition(_ctx(vit), recs, SMOKE_METHODS, cfgs, {"gradcam": 0.5}, "t", tmp_path / "c", "test",
                           SMOKE_METHODS, 2)


def test_synthetic_run_reports_explicit_rejections_of_a_supplementary_method(vit, tmp_path):
    from xai.methods import resolve_method_config
    from xai.runner import evaluate_partition
    from xai.summaries import write_summaries

    recs, cfgs, thresholds = _smoke_setup(vit, tmp_path)
    cfgs = {**cfgs, "integrated_gradients": resolve_method_config("integrated_gradients",
                                                                  {"steps": 1, "atol": 0.0, "rtol": 0.0})}
    required = [m for m in SMOKE_METHODS if m != "integrated_gradients"]
    out = tmp_path / "xai_v2"
    res = evaluate_partition(_ctx(vit), recs, SMOKE_METHODS, cfgs, thresholds, "t", out, "test", required, 2,
                             {"n_images": 8, "n_tumor": 6}, max_rejection_rate=0.05)
    assert res["completeness"]["passed"]
    settings = {"method_configs": cfgs, "thresholds": thresholds, "selection_files": {},
                "method_plan": {"required": required, "supplementary": ["integrated_gradients"]}}
    summary = write_summaries(res["per_image"], res["image_level"], out, "test", res["completeness"], settings,
                              INFO, extra={"random_repeats": 2})
    rej = pd.read_csv(out / "test_rejected_maps.csv")
    assert len(rej) == 8 and set(rej["method"]) == {"integrated_gradients"} and rej["status_detail"].notna().all()
    overall = pd.read_csv(out / "test_overall.csv")
    ig = overall[(overall.method == "integrated_gradients") & (overall.subset == "all")].iloc[0]
    assert ig["role"] == "supplementary" and ig["n_valid_maps"] == 0 and ig["n_rejected_maps_all_images"] == 8
    assert summary["rejected_maps"]["integrated_gradients"] == 8 and summary["n_images"] == 8
    paired = pd.read_csv(out / "test_paired_tests.csv")
    assert "integrated_gradients" not in set(paired.method_a) | set(paired.method_b)


# ---------------------------------------------------------------- 13. pilot, no-delete outputs, freeze


def test_pilot_sample_is_fixed_class_and_component_balanced():
    from xai.pilot import PilotError, pilot_sample
    from xai.selection import LeakageError

    recs = [ImageRecord(f"im_{lab}_{c}_{k}", "p", "p", lab, "validation", "train", f"phash_{lab}_{c}", "s",
                        lab != "no_tumor", "m.png" if lab != "no_tumor" else None)
            for lab in ("glioma", "meningioma", "no_tumor", "pituitary") for c in range(6) for k in range(2)]
    a = pilot_sample(recs, 4, seed=0)
    assert [r.image_id for r in a] == [r.image_id for r in pilot_sample(list(reversed(recs)), 4, seed=0)]
    assert len(a) == 16 and len({r.phash_component_id for r in a}) == 16
    assert {lab: sum(r.true_label == lab for r in a) for lab in ("glioma", "no_tumor")} == {"glioma": 4, "no_tumor": 4}
    assert [r.image_id for r in a] != [r.image_id for r in pilot_sample(recs, 4, seed=1)]
    with pytest.raises(PilotError, match="components"):
        pilot_sample(recs, 7, seed=0)
    with pytest.raises(LeakageError):
        pilot_sample([ImageRecord(**{**r.to_dict(), "partition": "test"}) for r in recs], 4, seed=0)


def test_stale_outputs_are_archived_not_deleted(vit, tmp_path):
    from xai.methods import resolve_method_config
    from xai.runner import _write_rows, compute_map

    rec, x = _record(), _img(1)
    compute_map(_ctx(vit), rec, x, 0, "gradcam", resolve_method_config("gradcam", {"target_block": 1}), tmp_path, "t")
    first = json.loads((tmp_path / "im0" / "gradcam" / "fingerprint.json").read_text())["identity"]["digest"]
    compute_map(_ctx(vit), rec, x, 0, "gradcam", resolve_method_config("gradcam", {"target_block": 0}), tmp_path, "t")
    archived = list((tmp_path / "im0" / "_superseded").iterdir())
    assert len(archived) == 1 and json.loads((archived[0] / "fingerprint.json").read_text())["identity"]["digest"] == first
    csv = tmp_path / "rows.csv"
    _write_rows(csv, [{"image_id": "a", "method": "m", "v": 1}, {"image_id": "b", "method": "m", "v": 2}],
                ["image_id", "method"])
    _write_rows(csv, [{"image_id": "a", "method": "m", "v": 3}], ["image_id", "method"])
    now, old = pd.read_csv(csv), pd.read_csv(tmp_path / "rows_superseded.csv")
    assert sorted(now["v"]) == [2, 3] and old["v"].tolist() == [1]


def test_synthetic_pilot_saves_ids_and_limits_localization_to_tumor(vit, tmp_path):
    from xai.methods import resolve_method_config
    from xai.pilot import PILOT_LABEL, run_pilot

    cohort = make_package(tmp_path / "pkg", split="train", partition="validation", per_class=3)
    recs = _pair(tmp_path / "pkg", cohort)
    overrides = {"gradcam": {"target_block": 1}, "legrad": {"start_layer": 1},
                 "integrated_gradients": {"steps": 64, "batch_size": 16},
                 "occlusion": {"patch_size": 8, "stride": 4, "baseline": "blur"}}
    out = tmp_path / "xai_v2" / "pilot"
    res = run_pilot(out, per_class=2, seed=0, ctx=_ctx(vit), records=recs, method_overrides=overrides,
                    random_repeats=2)
    s = res["summary"]
    assert s["label"] == PILOT_LABEL and s["use_in_paper"] is False and s["seed"] == 0
    assert s["n_images"] == 8 and s["n_tumor_images_localization"] == 6 and s["n_images_insertion_deletion"] == 8
    ids = pd.read_csv(out / "pilot_sample_ids.csv")
    saved = json.loads((out / "pilot_sample.json").read_text())
    assert len(ids) == 8 and saved["salt"] == "xai_v2_pilot_seed0" and saved["images"][0]["image_id"] == ids.image_id[0]
    df = res["per_image"]
    ok = df[df.status == "OK"]
    tumor = ok["is_tumor"].astype(str).str.lower() == "true"
    assert ok.loc[~tumor, "dice"].isna().all() and ok.loc[tumor, "dice"].notna().all()
    assert ok["insertion_auc"].notna().all() and set(ok["image_id"]) == set(ids["image_id"])
    summary = res["overall"].set_index("method")
    assert (summary.loc[summary.n_ok == 8, "n_localization"] == 6).all()
    assert (summary.loc[summary.n_ok == 8, "n_faithfulness"] == 8).all()
    assert (out / "PILOT_NOT_FOR_PAPER.txt").exists() and (out / "pilot_dice_threshold_sweep.csv").exists()


def test_freeze_blocks_reselection_and_the_test_set_runs_once(vit, tmp_path, monkeypatch):
    import os

    from xai import paper_config as pc
    from xai import selection as sel
    from xai import v2
    from xai.runner import frozen_method_configs

    methods = ["legrad", "center_bias_baseline"]
    plan = {"required": methods, "supplementary": [], "evaluated": methods, "integrated_gradients_role": "primary"}
    monkeypatch.setattr(v2, "method_plan", lambda with_optional, ig_primary=True: dict(plan))
    cohort = make_package(tmp_path / "pkg", split="train", partition="validation", per_class=2)
    recs = _pair(tmp_path / "pkg", cohort)
    ctx, out = _ctx(vit), tmp_path / "xai_v2" / "final"
    sdir = pc.selection_dir(out)
    with pytest.raises(v2.FreezeError, match="No"):
        v2.check_frozen(ctx, out, plan)
    with pytest.raises(v2.FreezeError, match="No"):
        v2.test(out, ctx=ctx, records=[])
    sel.select_ig_steps(ctx, recs, sdir, per_class=1, grid=(32, 64), baselines=("blur",), schedules=("power3",))
    sel.select_occlusion(ctx, recs, sdir, per_class=1,
                         grid=[{"patch_size": 16, "stride": 8, "baseline": "blur", "score": "logit"}])
    sel.select_legrad_layers(ctx, recs, sdir, per_class=1, grid=(1, 0))
    overrides, upstream = sel.selected_method_overrides(ctx, sdir)
    sel.select_thresholds(ctx, recs, sdir, methods, frozen_method_configs(methods, overrides), upstream,
                          grid=(0.3, 0.5))
    rec = v2.freeze(out, ctx=ctx)
    assert v2.freeze(out, ctx=ctx)["frozen_digest"] == rec["frozen_digest"]
    assert v2.check_frozen(ctx, out, plan)["frozen_digest"] == rec["frozen_digest"]
    assert rec["max_rejection_rate"] == pc.MAX_REJECTION_RATE and rec["method_plan"] == plan
    assert not os.access(sdir / "thresholds.json", os.W_OK) and not os.access(out / pc.FROZEN_SETTINGS_FILE, os.W_OK)
    with pytest.raises(v2.FreezeError, match="method"):
        v2.check_frozen(ctx, out, {**plan, "evaluated": ["center_bias_baseline"]})
    with pytest.raises(v2.FreezeError, match="frozen"):
        v2.validate(out)
    (out / "test_summary.json").write_text("{}")
    with pytest.raises(v2.FreezeError, match="once"):
        v2.test(out, ctx=ctx, records=[])
