"""Local equivalent of the two Kaggle stages."""
import argparse
from pathlib import Path
from time import sleep, monotonic
import pandas as pd
from src.collect import MONTHS, collect
from src.preprocess import preprocess

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait",action="store_true",help="Wait for a running collector instead of starting another")
    args = parser.parse_args()
    root = Path(__file__).parent / "data"
    if args.wait:
        deadline = monotonic() + 4*3600
        while monotonic() < deadline:
            try:
                manifest = pd.read_csv(root/"manifest.csv",dtype=str)
                if manifest.month.tolist() == MONTHS and manifest.sha256.notna().all():
                    break
            except (OSError, ValueError, AttributeError):
                pass
            sleep(30)
        else:
            raise TimeoutError("Incomplete download. Resume with python run_data.py")
    else:
        collect(root)
    hourly, origins, audit = preprocess(root, root/"processed", MONTHS)
    assert len(hourly) == 78144 and len(origins) == 3256
    assert hourly.raw_count.sum() == audit.retained.sum()
    print(audit.sum(numeric_only=True), origins.groupby("split").eligible.sum())
