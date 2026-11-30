"""Run the stages end to end.

    python -m pipeline.run --data-dir data --baseline models/HeyDittoNet-v3.keras --app-dir ../ditto-app
"""

import argparse
import subprocess
import sys

STAGES = ["manifest", "train", "evaluate", "export"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=STAGES, default="manifest")
    ap.add_argument("--data-dir")
    ap.add_argument("--artifacts")
    ap.add_argument("--epochs")
    ap.add_argument("--baseline")
    ap.add_argument("--app-dir")
    a = ap.parse_args()
    common = [f for k, v in (("--data-dir", a.data_dir), ("--artifacts", a.artifacts)) if v for f in (k, v)]
    extra = {
        "train": ["--epochs", a.epochs] if a.epochs else [],
        "evaluate": ["--baseline", a.baseline] if a.baseline else [],
        "export": ["--app-dir", a.app_dir] if a.app_dir else [],
    }
    for stage in STAGES[STAGES.index(a.start):]:
        print(f"\n=== {stage} ===", flush=True)
        subprocess.run([sys.executable, "-m", f"pipeline.{stage}", *common, *extra.get(stage, [])], check=True)


if __name__ == "__main__":
    main()
