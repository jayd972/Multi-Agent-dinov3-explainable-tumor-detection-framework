"""Cluster-aware uncertainty and paired tests for XAI metric tables.

Images are not independent: near-duplicate slices share a pHash component
(`phash_component_id` from the cleaned cohort). pHash components are image-similarity
groups, not patients, so every interval and test here describes variation across
image groups, not patient-level uncertainty.

One estimand per comparison: theta = mean over images of the per-image paired
difference d_i = metric_A(i) - metric_B(i). The reported effect is the sample theta,
the 95% CI is a class-stratified cluster bootstrap of theta, and the test of
theta = 0 is a sign-flip permutation of component sums of d_i (whose total is n*theta).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

CLUSTER_COL = "phash_component_id"
STRATA_COL = "true_label"
COMPONENT_PREFIX = "phash_"
N_BOOT = 2000
BOOT_SEED = 0
N_PERM = 20000
PERM_SEED = 0
EXACT_PERM_MAX_CLUSTERS = 16

# Metrics that depend on the explanation map; compared across methods.
CI_METRICS = [
    "dice",
    "iou",
    "pointing_game",
    "mass_inside",
    "deletion_auc",
    "insertion_auc",
]
# Image-level quantities that do not depend on the method; reported once per image.
IMAGE_LEVEL_METRICS = ["tumor_region_confidence_drop", "pointing_game_chance"]
LOWER_IS_BETTER = {"deletion_auc"}
LOCALIZATION_METRICS = {"dice", "iou", "pointing_game", "pointing_game_chance", "mass_inside",
                        "tumor_region_confidence_drop"}
PAIRED_METRICS = list(CI_METRICS)

STATISTICS_PROTOCOL = {
    "estimand": "theta = mean over images of the per-image paired difference (method A - method B)",
    "effect_size": "sample theta (image-weighted mean paired difference)",
    "ci": (
        f"class-stratified cluster bootstrap of theta: within each class, pHash components are resampled with "
        f"replacement ({N_BOOT} resamples, seed {BOOT_SEED}); theta recomputed as the mean over all images of "
        "the resampled components; 95% percentile interval"
    ),
    "test": (
        "two-sided paired sign-flip permutation of H0: theta = 0. Component sums of d_i are sign-flipped "
        f"jointly; statistic |sum of component sums| = n|theta|; exact for <= {EXACT_PERM_MAX_CLUSTERS} "
        f"non-zero components, otherwise {N_PERM} Monte Carlo draws (seed {PERM_SEED}), p = (hits+1)/(draws+1)"
    ),
    "multiplicity": "Holm within each metric family; family = all method pairs for one metric on one split",
    "rejected_maps": ("rejected maps are never scored; per-method intervals use that method's valid maps and "
                      "each paired comparison uses the images where both maps are valid (count of excluded "
                      "images reported per pair)"),
    "localization_metrics_restricted_to": "tumor images with a verified non-empty official mask",
    "image_level_metrics": "tumor_region_confidence_drop and pointing_game_chance are method-independent and "
                           "reported once per image, never in method comparisons",
    "components": "every image must carry a real pHash component id; components must not span classes",
    "interpretation": (
        "Intervals capture variation across image-similarity groups. No patient identifiers are available, "
        "so components are not patients and the intervals are not patient-level uncertainty."
    ),
}


class StatsInputError(ValueError):
    pass


def holm(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, dtype=np.float64)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if not ok.any():
        return out.tolist()
    pv = p[ok]
    order = np.argsort(pv, kind="stable")
    m = pv.size
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pv[i])
        adj[i] = min(1.0, running)
    out[ok] = adj
    return out.tolist()


def _check_clusters(clusters, strata=None) -> tuple[np.ndarray, np.ndarray | None]:
    c = np.asarray(clusters).astype(str)
    bad = [x for x in c if not x.startswith(COMPONENT_PREFIX)]
    if bad:
        raise StatsInputError(f"{len(bad)} values lack a real pHash component id (e.g. {bad[:3]})")
    if strata is None:
        return c, None
    s = np.asarray(strata).astype(str)
    if s.shape != c.shape:
        raise StatsInputError("clusters and strata differ in length")
    seen: dict[str, str] = {}
    for ci, si in zip(c, s):
        if seen.setdefault(ci, si) != si:
            raise StatsInputError(f"component {ci} spans classes {seen[ci]} and {si}")
    return c, s


def _clusters(df):
    if CLUSTER_COL not in df.columns or df[CLUSTER_COL].isna().any():
        raise StatsInputError(f"every row needs `{CLUSTER_COL}`; images are never treated as their own component")
    return df[CLUSTER_COL].astype(str).to_numpy()


def cluster_bootstrap_ci(
    values,
    clusters,
    strata=None,
    n_boot: int = N_BOOT,
    alpha: float = 0.05,
    seed: int = BOOT_SEED,
) -> dict:
    """Image-weighted mean of `values` with a class-stratified cluster-bootstrap percentile interval."""
    v = np.asarray(values, dtype=np.float64)
    if not np.isfinite(v).all():
        raise StatsInputError("non-finite values passed to cluster_bootstrap_ci")
    c, s = _check_clusters(clusters, strata)
    if s is None:
        s = np.zeros(v.size, dtype=object).astype(str)
    if v.size == 0:
        return {"n": 0, "n_clusters": 0, "mean": None, "ci_low": None, "ci_high": None, "std": None}
    ids, inv = np.unique(c, return_inverse=True)
    sums = np.bincount(inv, weights=v)
    sizes = np.bincount(inv).astype(np.float64)
    comp_stratum = np.empty(ids.size, dtype=object)
    comp_stratum[inv] = s
    rng = np.random.default_rng(seed)
    tot = np.zeros(n_boot)
    cnt = np.zeros(n_boot)
    for stratum in sorted(set(comp_stratum.tolist())):
        members = np.flatnonzero(comp_stratum == stratum)
        draw = members[rng.integers(0, members.size, size=(n_boot, members.size))]
        tot += sums[draw].sum(axis=1)
        cnt += sizes[draw].sum(axis=1)
    means = tot / cnt
    return {
        "n": int(v.size),
        "n_clusters": int(ids.size),
        "mean": float(v.mean()),
        "ci_low": float(np.quantile(means, alpha / 2)),
        "ci_high": float(np.quantile(means, 1 - alpha / 2)),
        "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
    }


def sign_flip_permutation(cluster_sums, n_perm: int = N_PERM, seed: int = PERM_SEED) -> dict:
    """Two-sided paired permutation test of sum(d) = 0 by flipping whole-cluster signs."""
    d = np.asarray(cluster_sums, dtype=np.float64)
    d = d[np.abs(d) > 1e-12]
    if d.size == 0:
        return {"p_value": 1.0, "method": "no non-zero cluster differences", "n_nonzero_clusters": 0}
    obs = abs(d.sum())
    if d.size <= EXACT_PERM_MAX_CLUSTERS:
        signs = ((np.arange(2 ** d.size)[:, None] >> np.arange(d.size)) & 1) * 2 - 1
        stats = np.abs(signs @ d)
        p = float(np.mean(stats >= obs - 1e-12))
        return {"p_value": p, "method": "exact sign-flip", "n_nonzero_clusters": int(d.size)}
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, n_perm, 2000):
        k = min(2000, n_perm - start)
        signs = rng.choice((-1.0, 1.0), size=(k, d.size))
        hits += int(np.sum(np.abs(signs @ d) >= obs - 1e-12))
    return {
        "p_value": float((hits + 1) / (n_perm + 1)),
        "method": f"Monte Carlo sign-flip ({n_perm} draws, seed {seed})",
        "n_nonzero_clusters": int(d.size),
    }


def _bool(series):
    return series.astype(str).str.lower().isin({"true", "1"})


def _metric_frame(df, metric: str):
    part = df
    if metric in LOCALIZATION_METRICS:
        if "is_tumor" not in df or "mask_available" not in df:
            raise StatsInputError(f"{metric} needs `is_tumor` and `mask_available` columns")
        part = df[_bool(df["is_tumor"]) & _bool(df["mask_available"])]
    cols = ["image_id", "method", metric, CLUSTER_COL, STRATA_COL]
    missing = [c for c in cols if c not in part.columns]
    if missing:
        raise StatsInputError(f"metric frame lacks columns {missing}")
    part = part[cols]
    vals = part[metric].astype(float)
    if not np.isfinite(vals.to_numpy()).all():
        raise StatsInputError(f"{metric}: missing or non-finite values in the comparison set")
    return part


def method_ci_table(df, metrics=None, group_col: str | None = None, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    import pandas as pd

    metrics = [m for m in (metrics or CI_METRICS) if m in df.columns]
    rows = []
    groups = [(None, df)] if group_col is None else list(df.groupby(group_col))
    for gval, gdf in groups:
        for method, mdf in gdf.groupby("method"):
            for metric in metrics:
                part = _metric_frame(mdf, metric)
                if part.empty:
                    continue
                vals = part[metric].astype(float).to_numpy()
                ci = cluster_bootstrap_ci(vals, _clusters(part), part[STRATA_COL].to_numpy(), n_boot=n_boot, seed=seed)
                rec = {"method": method, "metric": metric, **ci, "resampling_unit": CLUSTER_COL}
                if group_col is not None:
                    rec = {group_col: gval, **rec}
                rows.append(rec)
    return pd.DataFrame(rows)


def image_level_ci_table(image_df, metrics=None, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    """CIs for method-independent per-image quantities (one row per image in `image_df`)."""
    import pandas as pd

    if image_df["image_id"].duplicated().any():
        raise StatsInputError("image-level table must have one row per image")
    rows = []
    for metric in [m for m in (metrics or IMAGE_LEVEL_METRICS) if m in image_df.columns]:
        part = image_df.assign(method="image_level")
        part = _metric_frame(part, metric)
        if part.empty:
            continue
        ci = cluster_bootstrap_ci(part[metric].astype(float).to_numpy(), _clusters(part),
                                  part[STRATA_COL].to_numpy(), n_boot=n_boot, seed=seed)
        rows.append({"metric": metric, **ci, "resampling_unit": CLUSTER_COL})
    return pd.DataFrame(rows)


def paired_comparisons(df, metrics=None, methods=None, split: str = "", n_boot: int = N_BOOT, seed: int = BOOT_SEED,
                       complete_case: bool = False):
    """Every method pair on the shared estimand theta; Holm-corrected within each metric.

    `complete_case=True` (rows of rejected maps already removed): each pair uses the images where both
    methods have a valid map, and the number of excluded images is reported.
    """
    import pandas as pd

    if any(m in IMAGE_LEVEL_METRICS for m in (metrics or [])):
        raise StatsInputError("image-level metrics are not method comparisons")
    metrics = [m for m in (metrics or PAIRED_METRICS) if m in df.columns]
    methods = methods or sorted(df["method"].dropna().unique().tolist())
    rows = []
    for metric in metrics:
        sub = _metric_frame(df[df["method"].isin(methods)], metric)
        if sub.duplicated(["image_id", "method"]).any():
            raise StatsInputError(f"{metric}: duplicated image/method rows")
        wide = sub.pivot(index="image_id", columns="method", values=metric)
        meta = sub.drop_duplicates("image_id").set_index("image_id")
        pairs = [(a, b) for a, b in combinations(methods, 2) if a in wide and b in wide]
        family = f"{split or 'split'} / {metric}: all {len(pairs)} method pairs"
        metric_rows = []
        for a, b in pairs:
            pair = wide[[a, b]]
            if pair.isna().any().any() and not complete_case:
                raise StatsInputError(f"{metric}: {a} and {b} were not evaluated on the same images")
            n_excluded = int(pair.isna().any(axis=1).sum())
            pair = pair.dropna()
            if pair.empty:
                continue
            d = (pair[a] - pair[b]).to_numpy(dtype=np.float64)
            ids = pair.index
            clusters = meta.loc[ids, CLUSTER_COL].astype(str).to_numpy()
            strata = meta.loc[ids, STRATA_COL].astype(str).to_numpy()
            ci = cluster_bootstrap_ci(d, clusters, strata, n_boot=n_boot, seed=seed)
            cids, inv = np.unique(clusters, return_inverse=True)
            comp_sum = np.bincount(inv, weights=d)
            perm = sign_flip_permutation(comp_sum)
            rec = {
                "metric": metric, "method_a": a, "method_b": b, "n_pairs": int(d.size),
                "n_excluded_rejected_maps": n_excluded,
                "n_clusters": int(cids.size), "holm_family": family,
                "estimand": ("mean over images where both maps are valid of (A - B)" if complete_case
                             else "mean over images of (A - B)"),
                "mean_a": float(pair[a].mean()),
                "mean_b": float(pair[b].mean()),
                "mean_diff": ci["mean"],
                "diff_ci_low": ci["ci_low"],
                "diff_ci_high": ci["ci_high"],
                "test": f"cluster paired sign-flip permutation ({perm['method']})",
                "statistic_sum_d": float(d.sum()),
                "p_value": perm["p_value"],
                "n_nonzero_clusters": perm["n_nonzero_clusters"],
                "better": _better(metric, ci["mean"], a, b),
            }
            xa, xb = pair[a].to_numpy(), pair[b].to_numpy()
            if metric == "pointing_game":
                rec["discordant_a_hit_b_miss"] = int(np.sum((xa == 1) & (xb == 0)))
                rec["discordant_a_miss_b_hit"] = int(np.sum((xa == 0) & (xb == 1)))
            metric_rows.append(rec)
        adj = holm([r["p_value"] for r in metric_rows])
        for r, p in zip(metric_rows, adj):
            r["p_holm"] = float(p)
            r["significant_0.05_holm"] = bool(p < 0.05)
        rows.extend(metric_rows)
    return pd.DataFrame(rows)


def _better(metric: str, mean_diff, a: str, b: str):
    if mean_diff is None or mean_diff == 0:
        return None
    a_higher = mean_diff > 0
    if metric in LOWER_IS_BETTER:
        return b if a_higher else a
    return a if a_higher else b
