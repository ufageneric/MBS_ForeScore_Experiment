#!/usr/bin/env python3
"""Map each Ginnie Mae loan onto the ForeScore loan-tape columns.

Ginnie Mae's monthly loan disclosure has no ZIP code. Missing credit score
and LTV are filled with the average disclosed value for the loan's
origination year. If the origination date is blank, the first-payment year
is used for that average.

Usage:
  python ginnie_mae_data/src/build_loan_tape.py
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "processed" / "llmon_202611.parquet"
PARQUET_OUT = ROOT / "processed" / "ginnie_mae_202611_loan_tape.parquet"
CSV_OUT = ROOT / "processed" / "ginnie_mae_202611_loan_tape.csv"

# Ginnie Mae II adjustable-rate pool types. Every other pool type in this
# file is treated as fixed rate.
ARM_POOL_TYPES = [
    "AR", "AQ", "AT", "AF", "FT", "AS", "AX",
    "RL", "TL", "FL", "FB", "SL", "XL",
]

OUTPUT_COLUMNS = [
    "loan_id",
    "Origination Date",
    "Coupon",
    "Term",
    "Loan Amount",
    "Product Category",
    "Prepay Penalty Period",
    "Low Documentation",
    "Purchase",
    "Credit Score",
    "Purchase Price",
    "LTV",
    "Owner",
    "Property Type",
    "State",
    "ZIP Code",
]


def derived_term() -> pl.Expr:
    """Months from first payment through maturity, inclusive."""
    return (
        (pl.col("maturity_date").dt.year() - pl.col("first_payment_date").dt.year()) * 12
        + (pl.col("maturity_date").dt.month() - pl.col("first_payment_date").dt.month())
        + 1
    )


def build_tape(source: Path) -> pl.LazyFrame:
    loans = pl.scan_parquet(source)
    year = pl.coalesce(
        pl.col("origination_date").dt.year(),
        pl.col("first_payment_date").dt.year(),
    )
    valid_fico = pl.col("fico").is_between(300, 850)
    valid_ltv = pl.col("ltv").is_between(0.01, 150)

    scored = loans.with_columns(
        year.alias("fill_year"),
        pl.when(valid_fico).then(pl.col("fico")).alias("fico_valid"),
        pl.when(valid_ltv).then(pl.col("ltv") / 100).alias("ltv_valid"),
    )
    year_avg = scored.group_by("fill_year").agg(
        pl.col("fico_valid").mean().alias("fico_year_avg"),
        pl.col("ltv_valid").mean().alias("ltv_year_avg"),
    )
    scored = scored.join(year_avg, on="fill_year", how="left")

    term = pl.coalesce(
        pl.col("original_term"),
        pl.when(derived_term().is_between(1, 480)).then(derived_term()),
    )
    ltv = pl.coalesce(pl.col("ltv_valid"), pl.col("ltv_year_avg"))
    fico = pl.coalesce(
        pl.col("fico_valid").cast(pl.Float64),
        pl.col("fico_year_avg"),
    ).round(0).cast(pl.Int32)

    return scored.select(
        pl.col("disclosure_sequence_number").alias("loan_id"),
        pl.col("origination_date").alias("Origination Date"),
        pl.col("interest_rate").alias("Coupon"),
        term.alias("Term"),
        pl.col("original_balance").alias("Loan Amount"),
        pl.when(pl.col("pool_type").is_in(ARM_POOL_TYPES))
        .then(pl.lit("ARM"))
        .otherwise(pl.lit("Fixed"))
        .alias("Product Category"),
        pl.lit(0).alias("Prepay Penalty Period"),
        pl.lit(0).alias("Low Documentation"),
        pl.when(pl.col("loan_purpose") == "1")
        .then(pl.lit(1))
        .when(pl.col("loan_purpose").is_in(["2", "3", "4", "5"]))
        .then(pl.lit(0))
        .alias("Purchase"),
        fico.alias("Credit Score"),
        (pl.col("original_balance") / ltv).alias("Purchase Price"),
        ltv.alias("LTV"),
        # Occupancy is not disclosed. 1 is the substitution on the mapping sheet.
        pl.lit(1).alias("Owner"),
        # The disclosure gives living units, not condo or manufactured-housing
        # status, except that pool type MH is a manufactured-housing pool.
        pl.when(pl.col("pool_type") == "MH")
        .then(pl.lit(2))
        .otherwise(pl.lit(0))
        .alias("Property Type"),
        pl.col("state").alias("State"),
        pl.lit(None).cast(pl.String).alias("ZIP Code"),
    ).select(OUTPUT_COLUMNS)


def main() -> None:
    if not SOURCE.exists():
        raise SystemExit(f"Loan parquet not found: {SOURCE}")

    tape = build_tape(SOURCE)
    PARQUET_OUT.parent.mkdir(parents=True, exist_ok=True)
    tape.sink_parquet(PARQUET_OUT, compression="zstd")
    pl.scan_parquet(PARQUET_OUT).sink_csv(CSV_OUT)

    written = pl.scan_parquet(PARQUET_OUT)
    summary = written.select(
        pl.len().alias("loans"),
        pl.col("Origination Date").is_not_null().sum().alias("origination_date"),
        pl.col("Term").is_not_null().sum().alias("term"),
        pl.col("Purchase").is_not_null().sum().alias("purchase"),
        pl.col("Credit Score").is_not_null().sum().alias("credit_score"),
        pl.col("LTV").is_not_null().sum().alias("ltv"),
        (pl.col("LTV") > 1).sum().alias("ltv_above_1"),
        pl.col("State").is_not_null().sum().alias("state"),
        pl.col("ZIP Code").is_not_null().sum().alias("zip"),
        (pl.col("Product Category") == "ARM").sum().alias("arm"),
        (pl.col("Property Type") == 2).sum().alias("manufactured_housing"),
    ).collect()
    print(summary)
    print(f"Wrote {PARQUET_OUT}")
    print(f"Wrote {CSV_OUT}")
    print(written.head(5).collect())


if __name__ == "__main__":
    main()
