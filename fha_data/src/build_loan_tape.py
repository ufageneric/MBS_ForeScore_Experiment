#!/usr/bin/env python3
"""Build a ForeScore loan tape from the HUD FHA forward endorsement snapshots.

Each monthly workbook contributes its purchase and refinance loan rows.
Term is 360 and owner occupancy is 1. Credit score is the FHA fiscal-year
average. Purchase loans use the fiscal-year purchase LTV. Refinance loans
use the fiscal-year FHA-to-FHA or conventional-to-FHA LTV. Purchase price
is original mortgage amount divided by that LTV. ZIP is stored as a
5-digit text code.

The script writes one parquet file per calendar year, then combines those
files into one tape.

Usage:
  python fha_data/src/build_loan_tape.py
"""

from __future__ import annotations

import argparse
import tempfile
import zipfile
from pathlib import Path

import fastexcel
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
YEARLY_DIR = ROOT / "processed" / "forescore_by_year"
PROJECT = ROOT.parent
COMBINED_PARQUET = PROJECT / "output_file" / "fha_forescore_loan_tape.parquet"
COMBINED_CSV = PROJECT / "output_file" / "fha_forescore_loan_tape.csv"

# HUD annual report averages by endorsement fiscal year.
# Refinance LTVs are the no-cash-out figures supplied for this tape.
# 2027 is the partial year that contains October 2026 endorsements.
FY_AVERAGES = {
    2011: {"fico": 701, "purchase": 0.9570, "fha_refi": 0.8173, "conv_refi": 0.7929, "overall": 0.9350},
    2012: {"fico": 698, "purchase": 0.9599, "fha_refi": 0.8175, "conv_refi": 0.7739, "overall": 0.9381},
    2013: {"fico": 693, "purchase": 0.9588, "fha_refi": 0.8151, "conv_refi": 0.7781, "overall": 0.9416},
    2014: {"fico": 682, "purchase": 0.9571, "fha_refi": 0.8071, "conv_refi": 0.7558, "overall": 0.9416},
    2015: {"fico": 680, "purchase": 0.9569, "fha_refi": 0.8811, "conv_refi": 0.8535, "overall": 0.9365},
    2016: {"fico": 680, "purchase": 0.9571, "fha_refi": 0.8611, "conv_refi": 0.8418, "overall": 0.9325},
    2017: {"fico": 676, "purchase": 0.9572, "fha_refi": 0.8567, "conv_refi": 0.8372, "overall": 0.9270},
    2018: {"fico": 670, "purchase": 0.9570, "fha_refi": 0.8599, "conv_refi": 0.8336, "overall": 0.9252},
    2019: {"fico": 666, "purchase": 0.9558, "fha_refi": 0.8783, "conv_refi": 0.8229, "overall": 0.9227},
    2020: {"fico": 672, "purchase": 0.9563, "fha_refi": 0.8831, "conv_refi": 0.8349, "overall": 0.9245},
    2021: {"fico": 671, "purchase": 0.9554, "fha_refi": 0.8411, "conv_refi": 0.7900, "overall": 0.9208},
    2022: {"fico": 664, "purchase": 0.9501, "fha_refi": 0.7692, "conv_refi": 0.7190, "overall": 0.8978},
    2023: {"fico": 670, "purchase": 0.9468, "fha_refi": 0.7749, "conv_refi": 0.7302, "overall": 0.8975},
    2024: {"fico": 677, "purchase": 0.9467, "fha_refi": 0.8285, "conv_refi": 0.7532, "overall": 0.8983},
    2025: {"fico": 679, "purchase": 0.9474, "fha_refi": 0.8651, "conv_refi": 0.8042, "overall": 0.8987},
    2026: {"fico": 679, "purchase": 0.9499, "fha_refi": 0.8676, "conv_refi": 0.8325, "overall": 0.9022},
    2027: {"fico": 679, "purchase": 0.9499, "fha_refi": 0.7520, "conv_refi": 0.6988, "overall": 0.9045},
}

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


def normalize_name(name: str) -> str:
    return " ".join(name.replace("_", " ").replace("/", " ").lower().split())


def column_map(columns: list[str]) -> dict[str, str]:
    found: dict[str, str] = {}
    for column in columns:
        key = normalize_name(column)
        if key == "property zip":
            found["zip"] = column
        elif key == "property state":
            found["state"] = column
        elif key == "interest rate":
            found["rate"] = column
        elif key == "original mortgage amount":
            found["amount"] = column
        elif key == "product type":
            found["product"] = column
        elif key == "loan purpose":
            found["purpose"] = column
        elif key in {"property type", "property product type", "property type final"}:
            found["property"] = column
        elif key in {"year", "endorsement year", "endorsment year"}:
            found["year"] = column
        elif key in {"month", "endorsement month"}:
            found["month"] = column
    missing = [name for name in ("zip", "state", "rate", "amount", "product", "purpose", "property", "year", "month") if name not in found]
    if missing:
        raise ValueError(f"Missing columns {missing} in {columns}")
    return found


def workbook_path(path: Path, tmp: Path) -> Path:
    if path.suffix.lower() != ".zip":
        return path
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.lower().endswith((".xls", ".xlsx"))]
        if len(members) != 1:
            raise ValueError(f"{path} contains {members}")
        archive.extract(members[0], tmp)
        return tmp / members[0]


def loan_sheets(path: Path) -> list[str]:
    names = fastexcel.read_excel(path).sheet_names
    sheets = []
    for name in names:
        low = name.lower()
        if "purchase" in low or "refinanc" in low or low.startswith("data "):
            sheets.append(name)
    if not sheets:
        raise ValueError(f"No loan sheets in {path}: {names}")
    return sheets


def fiscal_year(year: pl.Expr, month: pl.Expr) -> pl.Expr:
    return pl.when(month >= 10).then(year + 1).otherwise(year)


def map_sheet(df: pl.DataFrame, sheet: str, source: str) -> pl.DataFrame:
    cols = column_map(df.columns)
    low_sheet = sheet.lower()
    purchase_sheet = "purchase" in low_sheet or "data purchase" in low_sheet
    mapped = df.select(
        pl.col(cols["zip"]).cast(pl.String).alias("zip_raw"),
        pl.col(cols["state"]).cast(pl.String).str.strip_chars().str.to_uppercase().alias("State"),
        pl.col(cols["rate"]).cast(pl.Float64, strict=False).alias("Coupon"),
        pl.col(cols["amount"]).cast(pl.Float64, strict=False).alias("Loan Amount"),
        pl.col(cols["product"]).cast(pl.String).alias("product_raw"),
        pl.col(cols["purpose"]).cast(pl.String).alias("purpose_raw"),
        pl.col(cols["property"]).cast(pl.String).alias("property_raw"),
        pl.col(cols["year"]).cast(pl.Int32, strict=False).alias("endorse_year"),
        pl.col(cols["month"]).cast(pl.Int32, strict=False).alias("endorse_month"),
    ).filter(
        (pl.col("zip_raw") != "Property Zip")
        & (pl.col("State") != "PROPERTY STATE")
        & pl.col("zip_raw").is_not_null()
    )

    purpose = pl.col("purpose_raw").str.to_lowercase().str.replace_all(r"[^a-z]", "")
    product = pl.col("product_raw").str.to_lowercase()
    prop = pl.col("property_raw").str.to_lowercase()
    zip_digits = pl.col("zip_raw").str.replace(r"\.0$", "").str.replace_all(r"\D", "")

    mapped = mapped.with_columns(
        zip_digits.alias("zip_digits"),
        pl.lit(1 if purchase_sheet else 0).alias("Purchase"),
        purpose.alias("purpose_key"),
        fiscal_year(pl.col("endorse_year"), pl.col("endorse_month")).alias("fiscal_year"),
    )

    averages = pl.DataFrame(
        {
            "fiscal_year": list(FY_AVERAGES),
            "fico": [row["fico"] for row in FY_AVERAGES.values()],
            "ltv_purchase": [row["purchase"] for row in FY_AVERAGES.values()],
            "ltv_fha": [row["fha_refi"] for row in FY_AVERAGES.values()],
            "ltv_conv": [row["conv_refi"] for row in FY_AVERAGES.values()],
            "ltv_overall": [row["overall"] for row in FY_AVERAGES.values()],
        }
    )
    mapped = mapped.join(averages, on="fiscal_year", how="left")

    ltv = (
        pl.when(pl.col("Purchase") == 1)
        .then(pl.col("ltv_purchase"))
        .when(pl.col("purpose_key").str.contains("conv"))
        .then(pl.col("ltv_conv"))
        .when(pl.col("purpose_key").str.contains("fha"))
        .then(pl.col("ltv_fha"))
        .otherwise(pl.col("ltv_overall"))
    )

    mapped = mapped.with_columns(
        pl.when(pl.col("zip_digits").str.len_chars().is_between(1, 5))
        .then(pl.col("zip_digits").str.zfill(5))
        .alias("ZIP Code"),
        ltv.alias("LTV"),
        pl.col("fico").cast(pl.Int32).alias("Credit Score"),
        pl.when(product.str.contains("adjust"))
        .then(pl.lit("3Yr ARM"))
        .otherwise(pl.lit("30FIX"))
        .alias("Product Category"),
        pl.when(prop.str.contains("condo")).then(pl.lit(1)).otherwise(pl.lit(0)).alias("Property Type"),
        pl.date(pl.col("endorse_year"), pl.col("endorse_month"), 1).alias("Origination Date"),
        pl.lit(source).alias("source_file"),
        pl.lit(sheet).alias("source_sheet"),
    ).with_columns(
        (pl.col("Loan Amount") / pl.col("LTV")).alias("Purchase Price"),
        pl.lit(360).alias("Term"),
        pl.lit(0).alias("Prepay Penalty Period"),
        pl.lit(0).alias("Low Documentation"),
        pl.lit(1).alias("Owner"),
    )

    bad = mapped.filter(
        pl.col("ZIP Code").is_null()
        | (pl.col("ZIP Code").str.len_chars() != 5)
        | pl.col("State").is_null()
        | (pl.col("State").str.len_chars() != 2)
        | pl.col("Coupon").is_null()
        | pl.col("Loan Amount").is_null()
        | (pl.col("Loan Amount") <= 0)
        | pl.col("LTV").is_null()
        | pl.col("Credit Score").is_null()
        | pl.col("Origination Date").is_null()
        | ~pl.col("LTV").is_between(0.01, 0.999)
    )
    if bad.height:
        raise ValueError(f"{source} / {sheet} has {bad.height} rows that cannot be mapped")
    return mapped


def iter_raw_files() -> list[Path]:
    files = []
    for year_dir in sorted(RAW.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for path in sorted(year_dir.iterdir()):
            if path.suffix.lower() not in {".zip", ".xls", ".xlsx"}:
                continue
            if "hecm" in path.name.lower():
                continue
            files.append(path)
    return files


def build_year(year: int, files: list[Path]) -> pl.DataFrame:
    frames = []
    with tempfile.TemporaryDirectory(prefix=f"fha_{year}_") as tmp_name:
        tmp = Path(tmp_name)
        for path in files:
            book = workbook_path(path, tmp)
            for sheet in loan_sheets(book):
                raw = pl.read_excel(book, sheet_name=sheet)
                frames.append(map_sheet(raw, sheet, str(path.relative_to(PROJECT))))
                print(f"  {path.name} | {sheet} | {frames[-1].height}", flush=True)
    year_df = pl.concat(frames, how="vertical")
    year_df = year_df.with_row_index("row_n").with_columns(
        pl.concat_str(
            [
                pl.lit(f"FHA{year}"),
                pl.col("row_n").cast(pl.String).str.zfill(7),
            ]
        ).alias("loan_id")
    )
    return year_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, help="Build one calendar year only")
    args = parser.parse_args()

    files = iter_raw_files()
    by_year: dict[int, list[Path]] = {}
    for path in files:
        by_year.setdefault(int(path.parent.name), []).append(path)

    years = [args.year] if args.year else sorted(by_year)
    YEARLY_DIR.mkdir(parents=True, exist_ok=True)
    COMBINED_PARQUET.parent.mkdir(parents=True, exist_ok=True)

    for year in years:
        print(f"Year {year}", flush=True)
        year_df = build_year(year, by_year[year])
        out = YEARLY_DIR / f"fha_forescore_{year}.parquet"
        year_df.select(OUTPUT_COLUMNS + ["fiscal_year", "purpose_raw", "source_file", "source_sheet"]).write_parquet(out)
        print(f"  wrote {out} rows {year_df.height}", flush=True)

    if args.year:
        return

    yearly = [YEARLY_DIR / f"fha_forescore_{year}.parquet" for year in sorted(by_year)]
    combined = pl.concat([pl.read_parquet(path) for path in yearly], how="vertical")
    combined.select(OUTPUT_COLUMNS).write_parquet(COMBINED_PARQUET)
    combined.select(OUTPUT_COLUMNS).write_csv(COMBINED_CSV)

    summary = combined.select(
        pl.len().alias("loans"),
        pl.col("ZIP Code").str.len_chars().eq(5).sum().alias("zip5"),
        pl.col("ZIP Code").str.starts_with("0").sum().alias("zip_leading_zero"),
        (pl.col("Purchase") == 1).sum().alias("purchase"),
        (pl.col("Purchase") == 0).sum().alias("refinance"),
        (pl.col("Owner") == 1).sum().alias("owner"),
        (pl.col("Term") == 360).sum().alias("term_360"),
        pl.col("Credit Score").min().alias("fico_min"),
        pl.col("Credit Score").max().alias("fico_max"),
        pl.col("LTV").min().alias("ltv_min"),
        pl.col("LTV").max().alias("ltv_max"),
        ((pl.col("Purchase Price") * pl.col("LTV") - pl.col("Loan Amount")).abs() > 0.01).sum().alias("price_mismatch"),
        (pl.col("Product Category") == "3Yr ARM").sum().alias("arm"),
        (pl.col("Property Type") == 1).sum().alias("condo"),
    )
    print(summary)
    print(f"Wrote {COMBINED_PARQUET}")
    print(f"Wrote {COMBINED_CSV}")


if __name__ == "__main__":
    main()
