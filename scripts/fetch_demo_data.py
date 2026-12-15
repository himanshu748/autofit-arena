from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"


def main() -> None:
    out = ROOT / "data" / "telco_churn.csv"
    out.parent.mkdir(exist_ok=True)
    if not out.exists():
        frame = pd.read_csv(URL)
        frame.to_csv(out, index=False)
    print(out)


if __name__ == "__main__":
    main()
