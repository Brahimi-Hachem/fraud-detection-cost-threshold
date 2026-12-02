"""Download the ULB credit-card fraud dataset (public, via OpenML) into data/raw/.

Dataset: "creditcard" (OpenML id 1597), 284,807 transactions, 492 frauds, from
Dal Pozzolo, Caelen, Johnson, Bontempi (2015). Licence: see README (DbCL 1.0 per
secondary source; OpenML lists "Public"). Raw data is git-ignored; never commit it.

Usage: python data/download_data.py
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

ARFF_URL = "https://openml.org/data/v1/download/1673544/creditcard.arff"
OUT_DIR = Path(__file__).resolve().parent / "raw"
OUT_CSV = OUT_DIR / "creditcard.csv"
# SHA-256 of creditcard.csv as produced by this script, recorded on first run.
EXPECTED_SHA256 = "990eca3c0935d0dcc0161daf301a71ffad18b16d63f4bd336e0518d638f9e587"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_CSV.exists():
        print(f"already present: {OUT_CSV}")
    else:
        import pandas as pd
        from scipy.io import arff

        arff_path = OUT_DIR / "creditcard.arff"
        with urllib.request.urlopen(ARFF_URL, timeout=120) as resp:  # noqa: S310
            arff_path.write_bytes(resp.read())
        data, _meta = arff.loadarff(str(arff_path))
        arff_path.unlink()
        df = pd.DataFrame(data)
        for col in df.select_dtypes(exclude=["number"]).columns:
            df[col] = df[col].map(lambda v: v.decode("utf-8") if isinstance(v, bytes) else v)
        df["Class"] = df["Class"].astype(int)
        df.to_csv(OUT_CSV, index=False)
        print(f"wrote {OUT_CSV} ({len(df)} rows)")

    digest = hashlib.sha256(OUT_CSV.read_bytes()).hexdigest()
    print(f"sha256 {digest}")
    if EXPECTED_SHA256 and digest != EXPECTED_SHA256:
        print("checksum mismatch", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
