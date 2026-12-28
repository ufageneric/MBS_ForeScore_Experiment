#!/usr/bin/env python3
"""FHLB district ForeScore from detached-house-weighted 3-digit ZIPs.

The district score is

    sum(score_5 x detached_5) / sum(detached_5)

inside that district. forescore_zip3.py writes the 3-digit ForeScore file
and this district file together. Running this script rebuilds only the
district file.

This does not read or write output_file/hmda_2025_fhlb_regions.csv.

Usage:
  python hmda_fhlb_zip3.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

LOANS = Path("data/hmda/hmda_2025_nationwide_originations_slim.parquet")
OUT = Path("output_file/hmda_2025_fhlb_regions_zip3.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--loans", default=str(LOANS), help="scored slim loan parquet")
    parser.add_argument("--out", default=str(OUT), help="district CSV to create")
    args = parser.parse_args()

    from forescore_zip3 import FORESCORE, WEIGHTS, load_region_zips, load_weights, region_table
    table = region_table(load_region_zips(args.loans), load_weights(WEIGHTS), FORESCORE)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"Wrote {len(table)} districts to {out}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
