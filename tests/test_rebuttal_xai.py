"""Tests for the reviewer-requested XAI protocol changes (Reviewer 1, comments 3, 4, 6)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F


class _Identity(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, h):
        return h * self.scale


class _CopyToCls(nn.Module):
    """Final block: CLS receives one chosen token, so only that token gets gradient."""

    def __init__(self, src: int):
        super().__init__()
        self.src = src
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, h):
        cls = h[:, :1] + self.scale * h[:, self.src : self.src + 1]
        return torch.cat([cls, h[:, 1:]], dim=1)


class ToyBackbone(nn.Module):
    def __init__(self, img=16, p=4, d=8, n_reg=2, hot=5, declared_reg=None):
        super().__init__()
        self.n_reg = n_reg
        reg_cfg = n_reg if declared_reg is None else declared_reg
        self.config = SimpleNamespace(num_register_tokens=reg_cfg, patch_size=p, image_size=img)
        self.embed = nn.Conv2d(3, d, p, p)
        with torch.no_grad():
            self.embed.weight.abs_()
            self.embed.bias.fill_(0.1)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.reg = nn.Parameter(torch.zeros(1, n_reg, d))
        self.layer = nn.ModuleList([_Identity(), _CopyToCls(1 + n_reg + hot)])

    def forward(self, pixel_values=None, **kwargs):
        x = F.relu(self.embed(pixel_values)).flatten(2).transpose(1, 2)
        b = x.shape[0]
        h = torch.cat([self.cls.expand(b, -1, -1), self.reg.expand(b, -1, -1), x], dim=1)
        for blk in self.layer:
            h = blk(h)
        return SimpleNamespace(last_hidden_state=h)


class ToyViT(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.backbone = ToyBackbone(**kw)
        d = self.backbone.embed.out_channels
        self.classifier = nn.Sequential(nn.Linear(d, 4))
        with torch.no_grad():
            self.classifier[0].weight.abs_()

    def forward(self, pixel_values=None, **kwargs):
        return self.classifier(self.backbone(pixel_values=pixel_values).last_hidden_state[:, 0])


INFO = {"checkpoint_path": "toy"}


# ---------------------------------------------------------------- 3(c) Grad-CAM


def test_gradcam_patch_tokens_align_with_image_grid():
    from xai.methods.gradcam import run_gradcam

    hot = 5  # row 1, col 1 on the 4x4 grid -> pixels 4..7
    model = ToyViT(hot=hot).eval()
    x = torch.rand(1, 3, 16, 16) + 0.1
    res = run_gradcam(model, x, 0, INFO, {"variant": "hirescam", "target_block": -2})
    y, xx = np.unravel_index(int(np.argmax(res.normalized_map)), res.normalized_map.shape)
    assert 4 <= y < 8 and 4 <= xx < 8
    assert res.config["target_block"] == 0
    assert res.config["tokens_dropped_before_reshape"] == "index 0 (CLS) and 1..2 (registers)"
    assert "relu_applied" in res.config


def test_gradcam_rejects_wrong_register_count():
    from xai.methods.gradcam import run_gradcam

    model = ToyViT(n_reg=2, declared_reg=1).eval()
    with pytest.raises(RuntimeError, match="misaligned"):
        run_gradcam(model, torch.rand(1, 3, 16, 16), 0, INFO, {"target_block": 0})


def test_cascading_randomization_restores_weights_and_reports_stages():
    from xai.methods import METHOD_REGISTRY
    from xai.sanity import cascading_randomization

    model = ToyViT().eval()
    x = torch.rand(1, 3, 16, 16) + 0.1
    before = {k: v.clone() for k, v in model.state_dict().items()}

    def compute(name, target):
        return METHOD_REGISTRY[name](model, x, target, INFO, {"variant": "hirescam"}).normalized_map

    out = cascading_randomization(model, x, 0, compute, ["gradcam"], seed=0)
    assert out["protocol"]["stage_order"] == ["classifier_head", "block_1", "block_0"]
    assert len(out["per_stage"]["gradcam"]) == 3
    assert "failed_sanity" in out["summary"]["gradcam"]
    for k, v in model.state_dict().items():
        assert torch.equal(v, before[k])


def test_randomize_params_handles_scalar_parameters():
    from xai.sanity import _randomize_params

    m = ToyViT()
    _randomize_params(m.backbone.layer[0])
    assert torch.isfinite(m.backbone.layer[0].scale).all()


# ---------------------------------------------------------------- 3(g) occlusion


def test_occlusion_blur_baseline_and_edge_windows(tiny):
    from xai.methods.occlusion import run_occlusion

    x = torch.rand(1, 3, 16, 16)
    res = run_occlusion(tiny, x, 0, INFO, {"patch_size": 6, "stride": 4, "baseline": "blur", "batch_size": 4})
    assert res.normalized_map.shape == (16, 16)
    assert "Gaussian blur" in res.config["occluded_patch_value"]
    assert res.config["blur"]["kernel_size"] == 11 and res.config["blur"]["sigma"] == 5.0
    assert res.config["edge_windows_added"] is True


def test_gaussian_blur_preserves_constant_image():
    from xai.methods.occlusion import fill_image

    x = torch.full((1, 3, 32, 32), 0.7)
    assert torch.allclose(fill_image(x, "blur"), x, atol=1e-6)
    y = torch.rand(1, 3, 32, 32)
    assert fill_image(y, "blur").std() < y.std()


def test_occlusion_zero_fill_is_imagenet_mean():
    from xai.methods.occlusion import FILL_DESCRIPTIONS, fill_image

    x = torch.rand(1, 3, 8, 8)
    assert torch.count_nonzero(fill_image(x, "zero")) == 0
    assert "ImageNet mean" in FILL_DESCRIPTIONS["zero"] or "ImageNet-normalized" in FILL_DESCRIPTIONS["zero"]


# ---------------------------------------------------------------- 3(a) insertion / deletion


def test_insertion_deletion_covers_every_pixel(tiny):
    from xai.metrics import insertion_deletion_auc
    from xai.methods.occlusion import fill_image

    x = torch.rand(1, 3, 16, 16)
    heat = np.random.default_rng(0).random((16, 16))
    out = insertion_deletion_auc(tiny, x, heat, 0, n_steps=7, baseline="petsiuk_style")
    with torch.no_grad():
        p_orig = torch.softmax(tiny(pixel_values=x), 1)[0, 0].item()
        p_zero = torch.softmax(tiny(pixel_values=fill_image(x, "zero")), 1)[0, 0].item()
        p_blur = torch.softmax(tiny(pixel_values=fill_image(x, "blur")), 1)[0, 0].item()
    assert len(out["deletion_curve"]) == 8
    assert out["fraction_changed"][-1] == pytest.approx(1.0)
    assert out["deletion_curve"][0] == pytest.approx(p_orig, abs=1e-6)
    assert out["deletion_curve"][-1] == pytest.approx(p_zero, abs=1e-6)
    assert out["insertion_curve"][0] == pytest.approx(p_blur, abs=1e-6)
    assert out["insertion_curve"][-1] == pytest.approx(p_orig, abs=1e-6)
    proto = out["protocol"]
    assert proto["deletion_baseline"] == "zero" and proto["insertion_baseline"] == "blur"
    assert proto["total_pixels"] == 256 and "probability" in proto["score"]
    assert "Petsiuk-style" in proto["name"] and proto["blur"]["sigma"] == 5.0
    assert proto["prespecified"] is False  # 7 steps differs from the prespecified 20
    assert insertion_deletion_auc(tiny, x, heat, 0)["protocol"]["prespecified"] is True


def test_insertion_deletion_logit_score(tiny):
    from xai.metrics import insertion_deletion_auc

    x = torch.rand(1, 3, 16, 16)
    out = insertion_deletion_auc(tiny, x, np.ones((16, 16)), 0, n_steps=4, score="logit", baseline="zero")
    with torch.no_grad():
        logit = tiny(pixel_values=x)[0, 0].item()
    assert out["deletion_curve"][0] == pytest.approx(logit, rel=1e-5)
    assert out["protocol"]["score"] == "raw target logit"


# ---------------------------------------------------------------- 3(b) reference baselines and chance


def test_pointing_game_chance_is_mask_area_fraction():
    from xai.metrics import localization_bundle

    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:2, :5] = 1
    loc = localization_bundle(np.random.default_rng(0).random((10, 10)), mask, 0.5, True)
    assert loc["pointing_game_chance"] == pytest.approx(0.1)


def test_reference_baselines(tiny):
    from xai.methods.reference import run_center_bias_baseline, run_random_baseline

    x1, x2 = torch.rand(1, 3, 16, 16), torch.rand(1, 3, 16, 16)
    # 16 px / patch 16 gives a 1x1 grid, which is a constant (rejected) map; use pixel resolution here.
    cfg = {"resolution": "pixel"}
    a = run_random_baseline(tiny, x1, 0, INFO, cfg).normalized_map
    b = run_random_baseline(tiny, x1, 0, INFO, cfg).normalized_map
    c = run_random_baseline(tiny, x2, 0, INFO, cfg).normalized_map
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    cb = run_center_bias_baseline(tiny, x1, 0, INFO).normalized_map
    y, xx = np.unravel_index(int(np.argmax(cb)), cb.shape)
    assert abs(y - 7.5) <= 1 and abs(xx - 7.5) <= 1


def test_method_lists_are_single_source_of_truth():
    from xai.methods import METHOD_REGISTRY, PRIMARY_METHODS, REFERENCE_BASELINES, REPORTER_METHODS

    assert REPORTER_METHODS == PRIMARY_METHODS
    assert all(m in METHOD_REGISTRY for m in PRIMARY_METHODS + REFERENCE_BASELINES)
    assert "attention_rollout" not in REPORTER_METHODS and "vanilla_gradient" not in REPORTER_METHODS


# ---------------------------------------------------------------- 3(d) thresholds


def test_missing_threshold_has_no_default():
    from xai.runner import ThresholdError, threshold_for

    assert threshold_for({"gradcam": 0.3}, "gradcam") == 0.3
    with pytest.raises(ThresholdError):
        threshold_for({"gradcam": 0.3}, "occlusion")
    with pytest.raises(ThresholdError):
        threshold_for({"_default": 0.5}, "occlusion")


# ---------------------------------------------------------------- 3(e)/(f) statistics


def _toy_frame():
    import pandas as pd

    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):
        lab = ["glioma", "meningioma"][(i // 2) % 2]
        base = rng.random()
        for m, shift in (("a", 0.0), ("b", 0.2), ("c", 0.001)):
            rows.append({"image_id": f"im{i}", "method": m, "true_label": lab, "is_tumor": True,
                         "mask_available": True, "phash_component_id": f"phash_{i // 2}",
                         "dice": base + shift + rng.normal(0, 0.01), "insertion_auc": base,
                         "pointing_game": float(m == "b" or i % 4 == 0)})
    return pd.DataFrame(rows)


def test_cluster_statistics():
    from xai.stats import holm, method_ci_table, paired_comparisons

    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    df = _toy_frame()
    w = paired_comparisons(df, metrics=["dice", "insertion_auc", "pointing_game"], split="toy")
    ab = w[(w.metric == "dice") & (w.method_a == "a") & (w.method_b == "b")].iloc[0]
    assert ab["p_holm"] < 1e-3 and ab["better"] == "b" and ab["n_pairs"] == 40 and ab["n_clusters"] == 20
    assert ab["test"].startswith("cluster paired sign-flip permutation")
    assert ab["holm_family"] == "toy / dice: all 3 method pairs"
    d = (df[df.method == "a"].set_index("image_id")["dice"] - df[df.method == "b"].set_index("image_id")["dice"])
    assert ab["mean_diff"] == pytest.approx(d.mean())
    assert ab["statistic_sum_d"] == pytest.approx(d.sum())
    assert ab["diff_ci_low"] <= ab["mean_diff"] <= ab["diff_ci_high"]
    tie = w[(w.metric == "insertion_auc") & (w.method_a == "a") & (w.method_b == "b")].iloc[0]
    assert tie["p_value"] == 1.0
    pg = w[(w.metric == "pointing_game") & (w.method_a == "a") & (w.method_b == "b")].iloc[0]
    assert "permutation" in pg["test"] and pg["discordant_a_miss_b_hit"] == 30 and pg["p_value"] < 1e-3
    ci = method_ci_table(df, metrics=["dice"])
    assert set(ci["n_clusters"]) == {20} and (ci["ci_low"] <= ci["mean"]).all()
    per_class = method_ci_table(df, metrics=["dice"], group_col="true_label")
    assert set(per_class["true_label"]) == {"glioma", "meningioma"}


def test_cluster_bootstrap_is_wider_for_duplicated_images():
    from xai.stats import cluster_bootstrap_ci

    rng = np.random.default_rng(1)
    vals = np.repeat(rng.random(30), 5)
    clustered = cluster_bootstrap_ci(vals, [f"phash_{k}" for k in np.repeat(np.arange(30), 5)])
    naive = cluster_bootstrap_ci(vals, [f"phash_{k}" for k in np.arange(vals.size)])
    assert (clustered["ci_high"] - clustered["ci_low"]) > 1.5 * (naive["ci_high"] - naive["ci_low"])


def test_sign_flip_permutation_exact_and_monte_carlo():
    from xai.stats import sign_flip_permutation

    exact = sign_flip_permutation([1.0] * 6)
    assert exact["method"] == "exact sign-flip" and exact["p_value"] == pytest.approx(2 / 64)
    mc = sign_flip_permutation([1.0] * 30 + [-1.0] * 30)
    assert mc["method"].startswith("Monte Carlo") and mc["p_value"] > 0.5


# ---------------------------------------------------------------- 4 Lucent


def test_lucent_fft_param_and_stability(tmp_path, monkeypatch):
    from xai import lucent_dream

    monkeypatch.setattr(lucent_dream, "OUT", tmp_path)
    p = lucent_dream.FFTImage(224, 224, "cpu")
    img = p()
    assert img.shape == (1, 3, 224, 224) and float(img.min()) >= 0 and float(img.max()) <= 1
    model = ToyViT(img=224, p=16, hot=0).eval()
    s = lucent_dream.lucent_stability(model, 0, INFO, seeds=(0, 1, 2), iters=4)
    assert s["n_restarts"] == 3 and s["paper_ready"] is False
    assert s["cross_restart_similarity"]["n_pairs"] == 3
    assert all("activation_trace" in r and "converged" in r for r in s["restarts"])
    assert "_cls_embedding" not in s["restarts"][0]
