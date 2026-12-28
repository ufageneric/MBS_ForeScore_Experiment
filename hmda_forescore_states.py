#!/usr/bin/env python3
"""Balance-weighted ForeScore default and prepayment by state.

Each scored HMDA loan is placed in a state by the first two digits of its
census tract. The state score is

    sum(loan_amount × score) / sum(loan_amount)

The min, 25th percentile, median, 75th percentile, max, standard deviation,
and range describe the scored loans in that state, with each loan counted
once. This does not change the FHLB district files.

Usage:
  python hmda_forescore_states.py
  python hmda_forescore_states.py --out output_file/hmda_2025_states.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from hmda_nationwide_pull import FHLB_STATE, _score_distribution

LOANS = Path("data/hmda/hmda_2025_nationwide_originations_slim.parquet")
OUT = Path("output_file/hmda_2025_states.csv")

STATE_NAME = {
    "01": "Alabama", "02": "Alaska", "04": "Arizona", "05": "Arkansas",
    "06": "California", "08": "Colorado", "09": "Connecticut", "10": "Delaware",
    "11": "District of Columbia", "12": "Florida", "13": "Georgia", "15": "Hawaii",
    "16": "Idaho", "17": "Illinois", "18": "Indiana", "19": "Iowa",
    "20": "Kansas", "21": "Kentucky", "22": "Louisiana", "23": "Maine",
    "24": "Maryland", "25": "Massachusetts", "26": "Michigan", "27": "Minnesota",
    "28": "Mississippi", "29": "Missouri", "30": "Montana", "31": "Nebraska",
    "32": "Nevada", "33": "New Hampshire", "34": "New Jersey", "35": "New Mexico",
    "36": "New York", "37": "North Carolina", "38": "North Dakota", "39": "Ohio",
    "40": "Oklahoma", "41": "Oregon", "42": "Pennsylvania", "44": "Rhode Island",
    "45": "South Carolina", "46": "South Dakota", "47": "Tennessee", "48": "Texas",
    "49": "Utah", "50": "Vermont", "51": "Virginia", "53": "Washington",
    "54": "West Virginia", "55": "Wisconsin", "56": "Wyoming",
    "60": "American Samoa", "66": "Guam", "69": "Northern Mariana Islands",
    "72": "Puerto Rico", "78": "Virgin Islands",
}


def _accumulate(totals, state, amount, frame, scored):
    work = pd.DataFrame({
        "state": state,
        "amount": amount,
        "scored": scored,
        "forescore_default": frame["forescore_default"],
        "forescore_prepayment": frame["forescore_prepayment"],
    })
    work = work.loc[work["state"].notna()]
    for name, part in work.groupby("state"):
        row = totals.setdefault(name, {
            "loans": 0, "scored_loans": 0, "balance": 0.0,
            "default_num": 0.0, "prepay_num": 0.0,
            "default_scores": [], "prepay_scores": [],
        })
        row["loans"] += int(len(part))
        ok = part.loc[part["scored"]]
        row["scored_loans"] += int(len(ok))
        row["balance"] += float(ok["amount"].sum())
        row["default_num"] += float((ok["amount"] * ok["forescore_default"]).sum())
        row["prepay_num"] += float((ok["amount"] * ok["forescore_prepayment"]).sum())
        if len(ok):
            row["default_scores"].append(ok["forescore_default"].to_numpy(dtype="float64"))
            row["prepay_scores"].append(ok["forescore_prepayment"].to_numpy(dtype="float64"))


def write_states(totals, out_path):
    rows = []
    for fips, row in totals.items():
        balance = row["balance"]
        record = {
            "state_fips": fips,
            "state": STATE_NAME.get(fips, fips),
            "fhlb_region": FHLB_STATE.get(fips),
            "loans": row["loans"],
            "scored_loans": row["scored_loans"],
            "balance": balance,
            "forescore_default": row["default_num"] / balance if balance else None,
        }
        record.update({f"forescore_default_{key}": value
                       for key, value in _score_distribution(row["default_scores"]).items()})
        record["forescore_prepayment"] = row["prepay_num"] / balance if balance else None
        record.update({f"forescore_prepayment_{key}": value
                       for key, value in _score_distribution(row["prepay_scores"]).items()})
        rows.append(record)
    out = pd.DataFrame(rows).sort_values(["state", "state_fips"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Wrote {len(out)} states to {out_path}")
    print(out[["state", "scored_loans", "forescore_default", "forescore_prepayment"]]
          .to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--loans", default=str(LOANS))
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    print(f"State ForeScore from {Path(args.loans).name}")
    totals = {}
    reader = pq.ParquetFile(args.loans)
    rows = 0
    columns = ["census_tract", "loan_amount", "forescore_default", "forescore_prepayment"]
    for batch in reader.iter_batches(columns=columns, batch_size=500_000):
        frame = pa.Table.from_batches([batch]).to_pandas()
        digits = frame["census_tract"].astype("string").str.replace(r"\D", "", regex=True).fillna("")
        state = digits.str.zfill(11).str[:2]
        state = state.where(digits.str.fullmatch(r"\d{1,11}").fillna(False) & state.ne("00"))
        amount = pd.to_numeric(frame["loan_amount"], errors="coerce")
        scored = (frame["forescore_default"].notna() & frame["forescore_prepayment"].notna()
                  & amount.gt(0) & state.isin(STATE_NAME))
        _accumulate(totals, state, amount, frame, scored)
        rows += len(frame)
        print(f"  {rows:,} rows", end="\r")
    print()
    write_states(totals, Path(args.out))


if __name__ == "__main__":
    main()
