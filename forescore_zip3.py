#!/usr/bin/env python3
"""Build a 3-digit ZIP ForeScore file and the housing-weighted FHLB districts.

For each 3-digit ZIP, year, and month:

    sum(LifeOfLoan score_5 x detached_5) / sum(detached_5)

detached_5 is the Census count of 1-unit detached houses in that 5-digit
ZCTA. The same weights are applied to every default and prepayment column.
A 5-digit ZIP with no detached count, or a zero count, is left out of both
sums. The 3-digit total is the denominator.

The district file uses those same weights. A 5-digit ZIP that appears in
more than one district keeps a share of its detached count equal to its
share of scored HMDA loans. The district score is the detached-weighted
mean of its 3-digit scores. The percentile columns describe those 3-digit
scores with each 3-digit ZIP counted once.

This does not change output_file/hmda_2025_fhlb_regions.csv.

Usage:
  python forescore_zip3.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from hmda_nationwide_pull import FHLB_STATE, order_regions

FORESCORE = Path("edgar_rmbs/UFA_LS_FSZips_2605a.csv")
WEIGHTS = Path("data/census/acs5_2024_zcta_single_family_detached.csv")
ZIP3_OUT = Path("output_file/UFA_LS_FSZip3_2605a.csv")
REGION_OUT = Path("output_file/hmda_2025_fhlb_regions_zip3.csv")
LOANS = Path("data/hmda/hmda_2025_nationwide_originations_slim.parquet")

SCORE_COLS = [
    "LifeOfLoanDefault",
    "HistoricalDefault",
    "ProspectiveDefault",
    "LifeOfLoanPrepayment",
    "HistoricalPrepayment",
    "ProspectivePrepayment",
]


def _zip5(series):
    digits = series.astype("string").str.replace(r"\D", "", regex=True).fillna("")
    return digits.str.zfill(5).where(digits.str.fullmatch(r"\d{1,5}"))


def load_weights(path):
    frame = pd.read_csv(path, dtype={"zcta5": str})
    frame["zip5"] = _zip5(frame["zcta5"])
    frame["detached"] = pd.to_numeric(frame["single_family_detached"], errors="coerce")
    frame = frame.loc[frame["zip5"].notna() & frame["detached"].gt(0), ["zip5", "detached"]]
    frame = frame.drop_duplicates("zip5", keep="last")
    frame["zip3"] = frame["zip5"].str[:3]
    print(f"Detached-house weights: {len(frame):,} five-digit ZCTAs")
    return frame


def build_zip3_forescore(forescore_path, weights):
    """Housing-weighted 3-digit scores for every year and month."""
    print(f"Reading {forescore_path}")
    numerators = [f"{col}__num" for col in SCORE_COLS]
    denominators = [f"{col}__den" for col in SCORE_COLS]
    pieces = []
    matched = scanned = 0
    usecols = ["Year", "Month", "zipcode", *SCORE_COLS]
    for chunk in pd.read_csv(forescore_path, usecols=usecols, chunksize=1_000_000):
        scanned += len(chunk)
        chunk["zip5"] = _zip5(chunk["zipcode"])
        chunk = chunk.merge(weights, on="zip5", how="inner")
        matched += len(chunk)
        for col, num, den in zip(SCORE_COLS, numerators, denominators):
            values = pd.to_numeric(chunk[col], errors="coerce")
            chunk[num] = values * chunk["detached"]
            chunk[den] = chunk["detached"].where(values.notna())
        grouped = chunk.groupby(["Year", "Month", "zip3"], as_index=False)[
            numerators + denominators
        ].sum(min_count=1)
        pieces.append(grouped)
        print(f"  {scanned:,} rows", end="\r")
    print()
    totals = pd.concat(pieces, ignore_index=True)
    totals = totals.groupby(["Year", "Month", "zip3"], as_index=False)[
        numerators + denominators
    ].sum(min_count=1)
    out = totals[["Year", "Month", "zip3"]].copy()
    out = out.rename(columns={"zip3": "zipcode"})
    for col, num, den in zip(SCORE_COLS, numerators, denominators):
        out[col] = totals[num] / totals[den]
    weight = weights.groupby("zip3", as_index=False)["detached"].sum()
    out = out.merge(weight.rename(columns={"zip3": "zipcode", "detached": "single_family_detached"}),
                    on="zipcode", how="left")
    out = out.sort_values(["zipcode", "Year", "Month"])
    print(f"Matched ForeScore rows with a detached count: {matched:,}")
    print(f"3-digit ZIP-months: {len(out):,}")
    return out


def _distribution(values):
    q25, median, q75 = np.quantile(values, [0.25, 0.50, 0.75])
    low = float(np.min(values))
    high = float(np.max(values))
    return {
        "min": low,
        "p25": float(q25),
        "median": float(median),
        "p75": float(q75),
        "max": high,
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        "range": high - low,
    }


def load_region_zips(loans_path):
    """Share of each 5-digit ZIP's scored loans that fall in each district."""
    frame = pq.read_table(
        loans_path,
        columns=["census_tract", "zipcode", "forescore_default", "forescore_prepayment"],
    ).to_pandas()
    digits = frame["census_tract"].astype("string").str.replace(r"\D", "", regex=True).fillna("")
    state = digits.str.zfill(11).str[:2]
    state = state.where(digits.str.fullmatch(r"\d{1,11}").fillna(False) & state.ne("00"))
    frame["fhlb_region"] = state.map(FHLB_STATE)
    frame["zip5"] = _zip5(frame["zipcode"])
    keep = (frame["fhlb_region"].notna() & frame["zip5"].notna()
            & frame["forescore_default"].notna() & frame["forescore_prepayment"].notna())
    loans = frame.loc[keep]
    counts = loans.groupby(["fhlb_region", "zip5"]).size().rename("loans").reset_index()
    counts["zip_loans"] = counts.groupby("zip5")["loans"].transform("sum")
    counts["loan_share"] = counts["loans"] / counts["zip_loans"]
    print(f"Scored loans: {len(loans):,}; district-ZIP rows: {len(counts):,}")
    return counts


def region_table(counts, weights, forescore_path):
    """July 2025 district scores, weighted by detached houses."""
    scores = pd.read_csv(
        forescore_path,
        usecols=["Year", "Month", "zipcode", "LifeOfLoanDefault", "LifeOfLoanPrepayment"],
    )
    july = scores.loc[(scores["Year"] == 2025) & (scores["Month"] == 7)].copy()
    july["zip5"] = _zip5(july["zipcode"])
    july = july.drop_duplicates("zip5")
    work = counts.merge(weights, on="zip5", how="left").merge(
        july[["zip5", "LifeOfLoanDefault", "LifeOfLoanPrepayment"]], on="zip5", how="left",
    )
    work["detached_share"] = work["detached"] * work["loan_share"]
    usable = work["detached_share"].gt(0) & work["LifeOfLoanDefault"].notna() & work["LifeOfLoanPrepayment"].notna()
    print(f"5-digit ZIPs in a district with a house weight and a July score: {int(usable.sum()):,}")
    print(f"5-digit ZIPs missing a house weight: {int(work['detached'].isna().sum()):,}")
    work = work.loc[usable].copy()
    work["zip3"] = work["zip5"].str[:3]
    work["def_num"] = work["LifeOfLoanDefault"] * work["detached_share"]
    work["pre_num"] = work["LifeOfLoanPrepayment"] * work["detached_share"]
    zip3 = work.groupby(["fhlb_region", "zip3"], as_index=False).agg(
        n_zips=("zip5", "nunique"),
        detached=("detached_share", "sum"),
        scored_loans=("loans", "sum"),
        def_num=("def_num", "sum"),
        pre_num=("pre_num", "sum"),
    )
    zip3["forescore_default"] = zip3["def_num"] / zip3["detached"]
    zip3["forescore_prepayment"] = zip3["pre_num"] / zip3["detached"]

    rows = []
    for region, part in zip3.groupby("fhlb_region"):
        default = float(np.average(part["forescore_default"], weights=part["detached"]))
        prepay = float(np.average(part["forescore_prepayment"], weights=part["detached"]))
        record = {
            "fhlb_region": region,
            "n_zip3": int(len(part)),
            "n_zips": int(part["n_zips"].sum()),
            "scored_loans": int(part["scored_loans"].sum()),
            "single_family_detached": float(part["detached"].sum()),
            "forescore_default": default,
        }
        record.update({f"forescore_default_{key}": value
                       for key, value in _distribution(part["forescore_default"].to_numpy()).items()})
        record["forescore_prepayment"] = prepay
        record.update({f"forescore_prepayment_{key}": value
                       for key, value in _distribution(part["forescore_prepayment"].to_numpy()).items()})
        rows.append(record)
    return order_regions(pd.DataFrame(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--forescore", default=str(FORESCORE))
    parser.add_argument("--weights", default=str(WEIGHTS))
    parser.add_argument("--loans", default=str(LOANS))
    parser.add_argument("--zip3-out", default=str(ZIP3_OUT))
    parser.add_argument("--regions-out", default=str(REGION_OUT))
    args = parser.parse_args()

    weights = load_weights(args.weights)
    zip3 = build_zip3_forescore(args.forescore, weights)
    zip3_path = Path(args.zip3_out)
    zip3_path.parent.mkdir(parents=True, exist_ok=True)
    zip3.to_csv(zip3_path, index=False)
    print(f"Wrote {zip3_path}")

    regions = region_table(load_region_zips(args.loans), weights, args.forescore)
    region_path = Path(args.regions_out)
    regions.to_csv(region_path, index=False)
    print(f"Wrote {region_path}")
    print(regions.to_string(index=False))


if __name__ == "__main__":
    main()
