"""Check map availability and fingerprints for the fixed 100-image sample."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAPS_ROOT = ROOT / "artifacts/reviewer_experiments/xai_v2/final/maps/test"
SAMPLES_CSV = ROOT / "artifacts/reviewer_experiments/reports_100img/sampled_images.csv"
CHECKPOINT_SHA = "afc83efba01f3deea8099c8ced855f4307f1e004fa823a9ec5d11bbae4165998"

REQUIRED = ["gradient_weighted_attention_rollout", "legrad", "occlusion"]
OLD_METHODS = ["gradcam", "gradient_weighted_attention_rollout", "legrad", "integrated_gradients", "occlusion"]

import pandas as pd
df = pd.read_csv(SAMPLES_CSV)
total = len(df)

avail_req = {m: 0 for m in REQUIRED}
avail_old = {m: 0 for m in OLD_METHODS}
fingerprint_ok = {m: 0 for m in REQUIRED}
fingerprint_bad = []

for _, row in df.iterrows():
    img_id = row["image_id"]
    img_dir = MAPS_ROOT / img_id
    for m in REQUIRED:
        fp_npy = img_dir / m / "normalized.npy"
        fp_json = img_dir / m / "fingerprint.json"
        if fp_npy.exists():
            avail_req[m] += 1
        if fp_json.exists():
            d = json.loads(fp_json.read_text())
            ckpt = d.get("checkpoint_sha256", "")
            if ckpt == CHECKPOINT_SHA:
                fingerprint_ok[m] += 1
            else:
                fingerprint_bad.append((img_id, m, ckpt[:20]))
    for m in OLD_METHODS:
        fp_npy = img_dir / m / "normalized.npy"
        if fp_npy.exists():
            avail_old[m] += 1

print("Required reporter methods: gradient_weighted_attention_rollout, legrad, occlusion")
print()
print(f"Map availability for {total} sampled images:")
for m, n in avail_req.items():
    print(f"  {m}: {n}/{total}")
print()
print("Fingerprint checkpoint verification:")
for m, n in fingerprint_ok.items():
    print(f"  {m}: {n}/{total} match expected checkpoint SHA")
if fingerprint_bad:
    print("  MISMATCHED fingerprints:")
    for item in fingerprint_bad:
        print(f"    {item}")
print()
print("Old method set availability (gradcam/ig included):")
for m, n in avail_old.items():
    print(f"  {m}: {n}/{total}")
