"""v2 XAI paper pipeline in fixed order; every result goes to artifacts/reviewer_experiments/xai_v2.

    python scripts/run_xai_v2.py validate   # checkpoint verification, integrity, all validation selections
    python scripts/run_xai_v2.py test       # final gated run on the 990 test images (explicit request only)

Each stage stops on the first integrity, selection or completeness failure.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main(argv=None):
    from xai.cli import main as cli

    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["validate", "test"])
    p.add_argument("--with-optional", action="store_true", help="Also evaluate the supplementary methods")
    p.add_argument("--skip-verify", action="store_true", help="Reuse an existing xai_v2 checkpoint verification")
    args = p.parse_args(argv)
    extra = ["--with-optional"] if args.with_optional else []
    if args.stage == "validate":
        if not args.skip_verify:
            cli(["verify-checkpoint"])
        cli(["v2-integrity", "--partitions", "validation,test"])
        cli(["v2-validate", *extra])
    else:
        cli(["v2-test", *extra])


if __name__ == "__main__":
    main()
