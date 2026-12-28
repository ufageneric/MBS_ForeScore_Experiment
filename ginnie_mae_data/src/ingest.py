#!/usr/bin/env python3
"""Read a Ginnie Mae monthly loan-level file and write one parquet row per loan.

The November 2026 portfolio file is pipe-delimited layout version 2.0:
a 4-field HH header, one 55-field LL record per active loan, and a TT trailer.
Polars infers the column count from the header unless the 55 loan fields are
named explicitly, which is why a plain scan stops at four columns.

Usage:
  python ginnie_mae_data/src/ingest.py
  python ginnie_mae_data/src/ingest.py --input ginnie_mae_data/raw/llmon_202611.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "raw" / "llmon_202611.txt"
DEFAULT_OUTPUT = ROOT / "processed" / "llmon_202611.parquet"

# LL-01 through LL-55, Ginnie Mae MBS Loan Level Disclosure File, version 2.0.
LOAN_COLUMNS = [
    "record_type",
    "cusip",
    "pool_id",
    "pool_indicator",
    "pool_type",
    "pool_issue_date",
    "disclosure_sequence_number",
    "issuer_id",
    "agency",
    "loan_purpose",
    "refinance_type",
    "first_payment_date",
    "maturity_date",
    "interest_rate",
    "original_balance",
    "issuance_upb",
    "current_upb",
    "original_term",
    "loan_age",
    "remaining_term",
    "months_delinquent",
    "months_prepaid",
    "loan_gross_margin",
    "ltv",
    "cltv",
    "dti",
    "fico",
    "down_payment_assistance",
    "buy_down_status",
    "upfront_mip",
    "annual_mip",
    "number_of_borrowers",
    "first_time_home_buyer",
    "property_type",
    "state",
    "msa",
    "third_party_origination",
    "liquidation_flag",
    "removal_reason",
    "as_of_date",
    "origination_date",
    "seller_issuer_id",
    "index_type",
    "look_back_period",
    "interest_rate_change_date",
    "initial_interest_rate_cap",
    "subsequent_interest_rate_cap",
    "lifetime_interest_rate_cap",
    "next_interest_rate_ceiling",
    "lifetime_interest_rate_ceiling",
    "lifetime_interest_rate_floor",
    "prospective_interest_rate",
    "arm_adjustment_effective_date",
    "scheduled_upb",
    "reperforming_indicator",
]

DATE_COLUMNS = [
    "pool_issue_date",
    "first_payment_date",
    "maturity_date",
    "origination_date",
    "interest_rate_change_date",
    "arm_adjustment_effective_date",
]

INTEGER_COLUMNS = [
    "original_term",
    "loan_age",
    "remaining_term",
    "months_delinquent",
    "months_prepaid",
    "fico",
    "number_of_borrowers",
    "property_type",
    "initial_interest_rate_cap",
    "subsequent_interest_rate_cap",
    "lifetime_interest_rate_cap",
]

FLOAT_COLUMNS = [
    "interest_rate",
    "original_balance",
    "issuance_upb",
    "current_upb",
    "loan_gross_margin",
    "ltv",
    "cltv",
    "dti",
    "upfront_mip",
    "annual_mip",
    "next_interest_rate_ceiling",
    "lifetime_interest_rate_ceiling",
    "lifetime_interest_rate_floor",
    "prospective_interest_rate",
    "scheduled_upb",
]


def scan_loans(path: Path) -> pl.LazyFrame:
    """Scan every LL record and keep all 55 disclosed fields."""
    schema = {name: pl.String for name in LOAN_COLUMNS}
    loans = pl.scan_csv(
        path,
        separator="|",
        has_header=False,
        skip_rows=1,
        schema=schema,
        quote_char=None,
        null_values=[""],
        truncate_ragged_lines=True,
    )
    loans = loans.filter(pl.col("record_type") == "LL")
    loans = loans.with_columns(
        [pl.col(name).str.to_date("%Y%m%d", strict=False) for name in DATE_COLUMNS]
        + [pl.col(name).cast(pl.Int32, strict=False) for name in INTEGER_COLUMNS]
        + [pl.col(name).cast(pl.Float64, strict=False) for name in FLOAT_COLUMNS]
    )
    return loans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    loans = scan_loans(args.input)
    print(f"Reading {args.input}")
    loans.sink_parquet(args.output, compression="zstd")

    written = pl.scan_parquet(args.output)
    rows = written.select(pl.len()).collect().item()
    print(f"Wrote {rows:,} loans and {len(LOAN_COLUMNS)} columns to {args.output}")
    print(written.head(5).collect())


if __name__ == "__main__":
    main()
