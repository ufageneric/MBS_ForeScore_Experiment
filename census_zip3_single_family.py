#!/usr/bin/env python3
"""Roll Census single-family detached counts from 5-digit ZCTAs up to 3-digit ZIPs.

The source is the 2020-2024 American Community Survey 5-year table B25024,
column "1-unit, detached." Census publishes that count for ZIP Code
Tabulation Areas, the 5-digit areas built to match ZIP codes. A 3-digit ZIP
is the sum of those 5-digit counts. This does not change the ForeScore or
FHLB files.

Usage:
  python census_zip3_single_family.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import requests

ACS_URL = (
    "https://www2.census.gov/programs-surveys/acs/summary_file/2024/"
    "table-based-SF/data/5YRData/acsdt5y2024-b25024.dat"
)
ZCTA_PREFIX = "860Z200US"
ZCTA_OUT = Path("data/census/acs5_2024_zcta_single_family_detached.csv")
ZIP3_OUT = Path("output_file/zip3_single_family_detached.csv")


def download_zcta(dest):
    """Keep ZCTA rows and the detached-unit estimate from the national table."""
    print(f"Downloading {ACS_URL}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    buf = b""
    header = None
    with requests.get(ACS_URL, stream=True, timeout=300) as response:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=1 << 20):
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                if not line:
                    continue
                parts = line.decode("utf-8").split("|")
                if header is None:
                    header = parts
                    continue
                geo = parts[0]
                if not geo.startswith(ZCTA_PREFIX):
                    continue
                zcta = geo[len(ZCTA_PREFIX):]
                if len(zcta) != 5 or not zcta.isdigit():
                    continue
                detached = parts[header.index("B25024_E002")]
                rows.append((zcta, detached))
    frame = pd.DataFrame(rows, columns=["zcta5", "single_family_detached"])
    frame["single_family_detached"] = pd.to_numeric(frame["single_family_detached"], errors="coerce")
    frame = frame.sort_values("zcta5")
    frame.to_csv(dest, index=False)
    print(f"Wrote {len(frame):,} five-digit ZCTAs to {dest}")
    return frame


def aggregate_zip3(zcta):
    """Sum detached units for every ZCTA that shares the first three digits."""
    work = zcta.copy()
    work["zip3"] = work["zcta5"].astype(str).str.zfill(5).str[:3]
    grouped = work.groupby("zip3", as_index=False).agg(
        n_zcta5=("zcta5", "size"),
        n_zcta5_with_count=("single_family_detached", "count"),
        single_family_detached=("single_family_detached", "sum"),
    )
    grouped["single_family_detached"] = grouped["single_family_detached"].round().astype("int64")
    return grouped.sort_values("zip3")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--zcta-out", default=str(ZCTA_OUT))
    parser.add_argument("--out", default=str(ZIP3_OUT))
    args = parser.parse_args()

    zcta_path = Path(args.zcta_out)
    if zcta_path.exists():
        print(f"Using existing {zcta_path}")
        zcta = pd.read_csv(zcta_path, dtype={"zcta5": str})
    else:
        zcta = download_zcta(zcta_path)

    zcta["zcta5"] = zcta["zcta5"].astype(str).str.zfill(5)
    zcta["single_family_detached"] = pd.to_numeric(zcta["single_family_detached"], errors="coerce")
    zip3 = aggregate_zip3(zcta)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    zip3.to_csv(out, index=False)
    counted = zcta["single_family_detached"].sum(min_count=1)
    print(f"Wrote {len(zip3):,} three-digit ZIPs to {out}")
    print(f"Detached units summed from ZCTAs: {counted:,.0f}")
    print(zip3.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
