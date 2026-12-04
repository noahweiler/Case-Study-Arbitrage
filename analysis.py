"""Are there consistent gaps between ERCOT CRR auction prices and futures-implied CRR prices?

Run from this folder:
    python analysis.py                          # every step, in order
    python analysis.py pair_tests node_tests    # chosen steps, in the order given

Steps, in order: inventory, clean_futures, auction_dates, crr_paths, node_prices, futures_panel, pair_gaps,
pair_tests, pair_figures, node_tests, regressions, report_figures.
Each step reads the saved outputs of earlier steps and writes CSVs and a summary.md to outputs/processed_data/,
figures to outputs/figures/ and LaTeX tables to outputs/tables/. The raw data in DATA_DIR is only read.
"""
import argparse
import calendar
import csv
import logging
import re
import textwrap
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Patch
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve


# =====================================================================================================================
# Settings
# =====================================================================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "BCM - Case Study Data Room-selected"
OUTPUT_DIR = BASE_DIR / "outputs"
PROCESSED_DIR = OUTPUT_DIR / "processed_data"
FIGURES_DIR = OUTPUT_DIR / "figures"
FINAL_FIGURES_DIR = FIGURES_DIR / "final"
TABLES_DIR = OUTPUT_DIR / "tables"

FUTURES_GLOB = "NEX_FUTURES_*.csv"
CRR_GLOB = "auction_result_*.csv"
CALENDAR_FILE = "auction_calendar_2018-2028.csv"

# Folder of each step's CSVs and summary.md, under PROCESSED_DIR
OUTPUT_FOLDERS = {
    "inventory": "stage0",
    "clean_futures": "stage1",
    "auction_dates": "stage2",
    "crr_paths": "stage3",
    "node_prices": "stage4",
    "futures_panel": "stage5",
    "pair_gaps": "stage6",
    "pair_tests": "stage7",
    "pair_figures": "stage8",
    "node_tests": "stage9_nodes",
    "regressions": "stage9c",
    "report_figures": "stage11",
}

# Futures
SETTLEMENT_TYPE = "rtp"                  # "rtp" or "dap"
FUTURES_TYPES = ["rtp", "dap"]
FUTURES_BLOCKS = ["on", "2x16", "7x8"]   # futures "off" is not CRR Off-peak, so it is not used
BLOCK_MAP = {"PeakWD": "on", "PeakWE": "2x16", "Off-peak": "7x8"}   # CRR TimeOfUse -> futures block
FUTURES_DATE_ANCHOR = "bid_close"        # or "results"
MAX_STALENESS_DAYS = 7
MAX_DATE_GAP_DAYS = 7

# CRRs and node prices
HEDGE_TYPE = "OBL"
EXCLUDE_BID24 = True
HOLDERS_BID_TYPE = "BUY"
REFERENCE_NODE = "HB_NORTH"
NODE_FIT_TOL = 1e-5

# Stale-price check
STALE_WINDOW_DAYS = 14
STALE_CHANGE_TOL = 5e-4
STALE_SHARE = 0.5

# Tests and regressions
MIN_MONTHS = 6
NW_LAGS = 2
ALPHA = 0.05
BH_Q = 0.10
COST_HURDLE = 0.50
NW_MATERIAL_DIFF = 0.20
NODE_BONFERRONI_SCOPE = "block"          # "block" or "all"
FACTOR_MAX_WITHIN_CORR = 0.7
OI_AVG_TRADING_DAYS = 20

# Figures
MAX_TIMESERIES_PANELS = 6
PUB_WIDTH_IN = 6.3
PUB_DPI = 300
PUB_FONTS = ["cmr10", "DejaVu Serif"]
PUB_NODE_LABEL_PT = 6.5
HEAT_CELL_IN = 0.25
HEAT_VALUE_PT = 6
HEAT_CBAR_IN = 2.0
CLUSTER_BLOCK = "Off-peak"
CLUSTER_NODES = ["SSPURT_WIND1", "HB_PAN", "WAKEWE_ALL"]


# =====================================================================================================================
# Helpers: output folders, CSV files and the readable summaries
# =====================================================================================================================
BLOCKS = list(BLOCK_MAP)
FUT_TO_TOU = {v: k for k, v in BLOCK_MAP.items()}
# Contract names are ERCOT.<LOCATION>_<term>_<BLOCK>_<TYPE>; the location itself can contain underscores
NAME_RE = r"^ERCOT\.(?P<location>.+)_(?P<term>[A-Za-z]+)_(?P<block>[^_]+)_(?P<type>[A-Za-z]+)$"


def out_dir(step: str):
    path = PROCESSED_DIR / OUTPUT_FOLDERS[step]
    path.mkdir(parents=True, exist_ok=True)
    return path


def figures_dir():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    return FIGURES_DIR


def tables_dir():
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    return TABLES_DIR


def saved_file(step: str, filename: str):
    path = PROCESSED_DIR / OUTPUT_FOLDERS[step] / filename
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the {step} step first")
    return path


def save_csv(df: pd.DataFrame, step: str, name: str):
    path = out_dir(step) / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def load_csv(step: str, name: str, **kwargs) -> pd.DataFrame:
    return pd.read_csv(saved_file(step, f"{name}.csv"), **kwargs)


class Summary:
    def __init__(self, step: str, title: str):
        self.step = step
        number = OUTPUT_FOLDERS[step].removeprefix("stage").split("_")[0]
        self.parts = [f"# Stage {number}: {title}", ""]

    def heading(self, text: str):
        if self.parts and self.parts[-1] != "":
            self.parts.append("")
        self.parts += [f"## {text}", ""]

    def line(self, text: str = ""):
        self.parts.append(text)

    def table(self, df: pd.DataFrame, max_rows: int | None = None):
        shown = df if max_rows is None else df.head(max_rows)
        text = shown.to_string(index=False) if len(shown) else "(none)"
        self.parts += ["```", text, "```"]
        if max_rows is not None and len(df) > max_rows:
            self.parts.append(f"... {len(df) - max_rows} more rows in the CSV")
        self.parts.append("")

    def write(self):
        text = "\n".join(self.parts).rstrip() + "\n"
        path = out_dir(self.step) / "summary.md"
        path.write_text(text)
        print(text)
        print(f"[saved to {path}]")


# =====================================================================================================================
# Data processing: inventory and format checks of the raw files
# =====================================================================================================================
FUT_RELEVANT = ["Settlement Date", "Contract Name", "Expiry", "Settlement Price",
                "Open Interest", "Total Volume", "Lot Size", "Close Price"]
CRR_COLUMNS = ["CRR_ID", "OriginalCRR_ID", "AccountHolder", "HedgeType", "BidType", "CRRType",
               "Source", "Sink", "StartDate", "EndDate", "TimeOfUse", "Bid24Hour", "MW",
               "ShadowPricePerMWH"]
CAL_COLUMNS = ["Year", "Period", "Seq", "Auction Name", "Auction Type", "Auction", "Results"]
CRR_ALLOWED = {"HedgeType": {"OBL", "OPT"},
               "TimeOfUse": {"PeakWD", "PeakWE", "Off-peak"},
               "Bid24Hour": {"Yes", "No"}}
CRR_VALUE_COLS = ["HedgeType", "BidType", "CRRType", "TimeOfUse", "Bid24Hour"]
FUT_BLOCKS_DESCRIBED = {"on", "off", "2x16", "7x8"}
FUT_TYPES_DESCRIBED = {"rtp", "dap"}

FUT_FILE_RE = re.compile(r"NEX_FUTURES_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})\.csv$")
CRR_FILE_RE = re.compile(r"auction_result_(\d{6})\.csv$")


class Checks:
    def __init__(self):
        self.rows = []

    def add(self, area, check, expected, observed, ok):
        status = "note" if ok is None else ("ok" if ok else "DIFFERENT")
        self.rows.append(dict(area=area, check=check, expected=str(expected),
                              observed=str(observed), status=status))

    def frame(self):
        return pd.DataFrame(self.rows)


def read_header(path):
    with path.open(newline="", encoding="utf-8") as f:
        return next(csv.reader(f))


def day(x):
    return "" if pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d")


def month(x):
    return "" if pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m")


def inventory_row(path, kind, rows=None, cols=None, date1=None, date2=None):
    row = dict(file=path.name, kind=kind, size_mb=round(path.stat().st_size / 1e6, 1),
               rows=rows, cols=cols)
    for i, d in enumerate((date1, date2), start=1):
        label, lo, hi = d if d else ("", "", "")
        row[f"date_col_{i}"], row[f"min_{i}"], row[f"max_{i}"] = label, lo, hi
    return row


def listing(values):
    values = sorted(str(v) for v in values)
    return ", ".join(values) if values else "none"


def inspect_futures(paths, checks):
    inv, coverage, key_hashes, name_counts, file_dates = [], [], [], [], []
    t = dict(header_ws=set(), missing=set(), bad_sd=0, bad_exp=0, not_00=0, name_ws=0,
             name_missing=0, close_filled=0, settle_missing=0, dup_keys=0, dup_rows=0)

    for path in paths:
        header = read_header(path)
        df = pd.read_csv(path, low_memory=False)
        t["header_ws"] |= {c for c in header if c != c.strip()}
        df.columns = [c.strip() for c in df.columns]
        t["missing"] |= set(FUT_RELEVANT) - set(df.columns)

        sd = pd.to_datetime(df["Settlement Date"].astype(str).str.strip(), format="%Y%m%d", errors="coerce")
        exp = pd.to_numeric(df["Expiry"], errors="coerce")
        dm = pd.to_datetime((exp // 100).astype("Int64").astype(str), format="%Y%m", errors="coerce")
        name = df["Contract Name"]
        clean_name = name.str.strip()

        t["bad_sd"] += int(sd.isna().sum())
        t["bad_exp"] += int(dm.isna().sum())
        t["not_00"] += int((exp.notna() & (exp % 100 != 0)).sum())
        t["name_ws"] += int((name.notna() & (name != clean_name)).sum())
        t["name_missing"] += int(name.isna().sum())
        t["close_filled"] += int(df["Close Price"].notna().sum())
        t["settle_missing"] += int(df["Settlement Price"].isna().sum())
        t["dup_keys"] += int(df.duplicated(["Settlement Date", "Contract Name", "Expiry"]).sum())
        t["dup_rows"] += int(df.duplicated().sum())

        keys = pd.DataFrame({"date": sd, "name": clean_name, "expiry": exp})
        key_hashes.append(np.unique(pd.util.hash_pandas_object(keys, index=False).to_numpy()))

        terms = df["Contract Term"].astype(str).str.strip()
        name_counts.append(pd.DataFrame({"name": clean_name, "term_col": terms}).value_counts())

        dates = pd.DatetimeIndex(sd.dropna().unique()).sort_values()
        file_dates.append(dates)
        m = FUT_FILE_RE.search(path.name)
        coverage.append(dict(file=path.name,
                             name_start=m.group(1) if m else "", name_end=m.group(2) if m else "",
                             first_date=day(dates.min()), last_date=day(dates.max()),
                             trading_dates=len(dates),
                             delivery_months=int(dm.dropna().nunique()),
                             rows=len(df)))
        inv.append(inventory_row(path, "futures", len(df), df.shape[1],
                                 ("Settlement Date", day(sd.min()), day(sd.max())),
                                 ("Expiry (delivery month)", month(dm.min()), month(dm.max()))))
        del df

    hashes = np.concatenate(key_hashes)
    _, counts = np.unique(hashes, return_counts=True)
    cross_file_keys = int((counts > 1).sum())
    stacked_dates = pd.Series(np.concatenate([d.to_numpy() for d in file_dates]))
    dates_in_two_files = int((stacked_dates.value_counts() > 1).sum())

    all_dates = pd.DatetimeIndex(stacked_dates.unique()).sort_values()
    gaps = pd.DataFrame({"from_date": all_dates[:-1], "to_date": all_dates[1:]})
    gaps["calendar_days"] = (gaps["to_date"] - gaps["from_date"]).dt.days
    long_gaps = gaps[gaps["calendar_days"] > MAX_DATE_GAP_DAYS].copy()
    missing_weekdays = pd.bdate_range(all_dates.min(), all_dates.max()).difference(all_dates)
    missing_weekdays = pd.DataFrame({"date": missing_weekdays.strftime("%Y-%m-%d"),
                                     "weekday": missing_weekdays.day_name()})
    for col in ["from_date", "to_date"]:
        long_gaps[col] = long_gaps[col].dt.strftime("%Y-%m-%d")

    names = (pd.concat(name_counts).groupby(level=[0, 1]).sum()
             .rename("rows").reset_index())
    names = pd.concat([names, names["name"].str.extract(NAME_RE)], axis=1)
    unparsed = names[names["location"].isna()]
    patterns = (names.dropna(subset=["location"])
                .groupby(["term", "term_col", "block", "type"])
                .agg(contracts=("name", "nunique"), locations=("location", "nunique"), rows=("rows", "sum"))
                .reset_index())
    monthly = names[names["term"] == "month"]

    a = "futures"
    checks.add(a, "Spaces around column names", "possible (brief: strip them)",
               listing(t["header_ws"]), None)
    checks.add(a, "Relevant columns present", ", ".join(FUT_RELEVANT),
               "all present" if not t["missing"] else "missing: " + listing(t["missing"]),
               not t["missing"])
    checks.add(a, "Settlement Date format YYYYMMDD", "every row parses",
               f"{t['bad_sd']:,} rows fail", t["bad_sd"] == 0)
    checks.add(a, "Expiry format YYYYMM00", "every row ends in 00",
               f"{t['not_00']:,} not ending 00; {t['bad_exp']:,} unparseable",
               t["not_00"] == 0 and t["bad_exp"] == 0)
    checks.add(a, "Spaces around Contract Name", "possible (brief: strip them)",
               f"{t['name_ws']:,} rows; {t['name_missing']:,} missing", None)
    checks.add(a, "Contract Name = ERCOT.<LOC>_<term>_<BLOCK>_<TYPE>", "every name parses",
               f"{len(unparsed):,} of {names['name'].nunique():,} names do not parse", unparsed.empty)
    checks.add(a, "Contract terms (name token -> Contract Term column)", "month (+ others to ignore)",
               listing({f"{r.term}->{r.term_col}" for r in patterns.itertuples()}), None)
    checks.add(a, "Blocks on monthly contracts", "on, off, 2x16, 7x8 (+ others to ignore)",
               listing(monthly["block"].unique()), FUT_BLOCKS_DESCRIBED <= set(monthly["block"]))
    checks.add(a, "Types", "rtp, dap", listing(names["type"].dropna().unique()),
               set(names["type"].dropna()) <= FUT_TYPES_DESCRIBED)
    checks.add(a, "Close Price blank", "all blank", f"{t['close_filled']:,} rows filled",
               t["close_filled"] == 0)
    checks.add(a, "Settlement Price missing", "-", f"{t['settle_missing']:,} rows", None)
    checks.add(a, "One row per settlement date per contract (name + Expiry, within a file)", "0 duplicates",
               f"{t['dup_keys']:,} duplicate date+contract+Expiry keys; {t['dup_rows']:,} exact duplicate rows",
               t["dup_keys"] == 0)
    checks.add(a, "Same date+contract+Expiry in more than one file", "possible (brief: overlapping files)",
               f"{cross_file_keys:,} keys; {dates_in_two_files} trading dates appear in >1 file", None)

    return dict(inventory=inv, coverage=pd.DataFrame(coverage), long_gaps=long_gaps,
                missing_weekdays=missing_weekdays, patterns=patterns, unparsed=unparsed,
                first_date=day(all_dates.min()), last_date=day(all_dates.max()),
                n_dates=len(all_dates), n_locations=monthly["location"].nunique())


def inspect_crr(paths, checks):
    inv, value_counts = [], []
    t = dict(header_diff=[], bad_start=0, bad_end=0, month_mismatch=0, not_one_month=0,
             price_missing=0, mw_missing=0, node_missing=0)

    for path in paths:
        header = read_header(path)
        df = pd.read_csv(path, low_memory=False)
        if header != CRR_COLUMNS:
            t["header_diff"].append(path.name)
        df.columns = [c.strip() for c in df.columns]

        start = pd.to_datetime(df["StartDate"], format="%m/%d/%Y", errors="coerce")
        end = pd.to_datetime(df["EndDate"], format="%m/%d/%Y", errors="coerce")
        m = CRR_FILE_RE.search(path.name)
        file_month = m.group(1) if m else ""

        t["bad_start"] += int(start.isna().sum())
        t["bad_end"] += int(end.isna().sum())
        t["month_mismatch"] += int((start.dt.strftime("%Y%m") != file_month).sum())
        t["not_one_month"] += int(((start.dt.day != 1) | (end != start + pd.offsets.MonthEnd(0))).sum())
        t["price_missing"] += int(df["ShadowPricePerMWH"].isna().sum())
        t["mw_missing"] += int(df["MW"].isna().sum())
        t["node_missing"] += int((df["Source"].isna() | df["Sink"].isna()).sum())

        for col in CRR_VALUE_COLS:
            vc = df[col].value_counts(dropna=False)
            value_counts.append(pd.DataFrame({"column": col, "value": vc.index.astype(str), "rows": vc.to_numpy()}))

        inv.append(inventory_row(path, "crr", len(df), df.shape[1],
                                 ("StartDate", day(start.min()), day(start.max())),
                                 ("EndDate", day(end.min()), day(end.max()))))
        del df

    values = (pd.concat(value_counts).groupby(["column", "value"], sort=False)["rows"].sum()
              .reset_index())

    a = "crr"
    checks.add(a, "Columns (names and order)", ", ".join(CRR_COLUMNS),
               "match in every file" if not t["header_diff"] else "differ in: " + listing(t["header_diff"]),
               not t["header_diff"])
    checks.add(a, "StartDate / EndDate format", "not stated; MM/DD/YYYY assumed",
               f"{t['bad_start']:,} / {t['bad_end']:,} rows fail to parse",
               t["bad_start"] == 0 and t["bad_end"] == 0)
    for col, allowed in CRR_ALLOWED.items():
        seen = set(values.loc[values["column"] == col, "value"])
        checks.add(a, f"{col} values", listing(allowed), listing(seen), seen <= allowed)
    checks.add(a, "StartDate month = file month", "every row",
               f"{t['month_mismatch']:,} rows differ", t["month_mismatch"] == 0)
    checks.add(a, "Each CRR covers exactly one calendar month", "every row (monthly auction)",
               f"{t['not_one_month']:,} rows do not", t["not_one_month"] == 0)
    checks.add(a, "Missing ShadowPricePerMWH / MW / Source or Sink", "-",
               f"{t['price_missing']:,} / {t['mw_missing']:,} / {t['node_missing']:,} rows", None)

    return dict(inventory=inv, values=values)


def inspect_calendar(path, checks, crr_months):
    header = read_header(path)
    cal = pd.read_csv(path)
    cal.columns = [c.strip() for c in cal.columns]
    auction = pd.to_datetime(cal["Auction"], format="%m/%d/%Y", errors="coerce")
    results = pd.to_datetime(cal["Results"], format="%m/%d/%Y", errors="coerce")
    types = cal["Auction Type"].astype(str).str.strip()

    is_monthly = types == "Monthly"
    monthly = cal[is_monthly]
    period = pd.to_numeric(monthly["Period"], errors="coerce")
    delivery = (pd.to_numeric(monthly["Year"], errors="coerce") * 100 + period).astype("Int64")
    delivery_start = pd.to_datetime(delivery.astype(str), format="%Y%m", errors="coerce")
    m_auction, m_results = auction[is_monthly], results[is_monthly]

    a = "calendar"
    checks.add(a, "Columns (names and order)", ", ".join(CAL_COLUMNS),
               "match" if header == CAL_COLUMNS else "observed: " + ", ".join(header), header == CAL_COLUMNS)
    checks.add(a, "Auction / Results format M/D/YYYY", "every row parses",
               f"{int(auction.isna().sum())} / {int(results.isna().sum())} rows fail",
               auction.notna().all() and results.notna().all())
    checks.add(a, "Auction Type values", "Monthly (+ others to drop)",
               ", ".join(f"{k} ({v})" for k, v in types.value_counts().items()), "Monthly" in set(types))
    checks.add(a, "Monthly: Period is 1-12", "every monthly row",
               f"{int((~period.between(1, 12)).sum())} rows outside 1-12", bool(period.between(1, 12).all()))
    checks.add(a, "Monthly: Seq values", "-", listing(monthly["Seq"].astype(str).unique()), None)
    checks.add(a, "Monthly: one row per delivery month", "no duplicates",
               f"{int(delivery.duplicated().sum())} duplicate delivery months", not delivery.duplicated().any())
    missing = sorted(set(crr_months) - set(delivery.dropna().astype(int).astype(str)))
    checks.add(a, "Monthly: every CRR file month has a calendar row", "all present",
               "all present" if not missing else "missing: " + ", ".join(missing), not missing)
    checks.add(a, "Monthly: Auction < Results < delivery month start", "every monthly row",
               f"{int((~((m_auction < m_results) & (m_results < delivery_start))).sum())} rows break the order",
               bool(((m_auction < m_results) & (m_results < delivery_start)).all()))

    inv = inventory_row(path, "calendar", len(cal), cal.shape[1],
                        ("Auction", day(auction.min()), day(auction.max())),
                        ("Results", day(results.min()), day(results.max())))
    return dict(inventory=[inv], n_monthly=int(is_monthly.sum()),
                monthly_range=(str(delivery.min()), str(delivery.max())))


def run_inventory():
    step = "inventory"
    data = DATA_DIR
    if not data.is_dir():
        raise SystemExit(f"Data folder not found: {data}")
    files = sorted(p for p in data.iterdir() if p.is_file())
    fut_paths = [p for p in files if p.match(FUTURES_GLOB)]
    crr_paths = [p for p in files if p.match(CRR_GLOB)]
    cal_path = data / CALENDAR_FILE
    if not cal_path.exists():
        raise SystemExit(f"Calendar file not found: {cal_path}")
    other_paths = [p for p in files if p not in fut_paths + crr_paths + [cal_path]]
    crr_months = [CRR_FILE_RE.search(p.name).group(1) for p in crr_paths]

    checks = Checks()
    fut = inspect_futures(fut_paths, checks)
    crr = inspect_crr(crr_paths, checks)
    cal = inspect_calendar(cal_path, checks, crr_months)
    other = [inventory_row(p, "other") for p in other_paths]

    inventory = pd.DataFrame(fut["inventory"] + crr["inventory"] + cal["inventory"] + other)
    checks_df = checks.frame()

    save_csv(inventory, step, "file_inventory")
    save_csv(checks_df, step, "format_checks")
    save_csv(fut["coverage"], step, "futures_coverage")
    save_csv(fut["long_gaps"], step, "futures_date_gaps")
    save_csv(fut["missing_weekdays"], step, "futures_missing_weekdays")
    save_csv(fut["patterns"], step, "futures_contract_patterns")
    save_csv(fut["unparsed"], step, "futures_unparsed_names")
    save_csv(crr["values"], step, "crr_value_counts")

    s = Summary(step, "Inventory")
    s.line(f"Data folder: {data}")
    s.line(f"{len(files)} files: {len(fut_paths)} futures, {len(crr_paths)} CRR auction, 1 calendar, "
           f"{len(other_paths)} other ({listing(p.name for p in other_paths)}).")
    s.line()

    def shown(kind, labels):
        df = inventory[inventory["kind"] == kind].copy()
        df["rows"] = df["rows"].map(lambda x: f"{int(x):,}")
        df["cols"] = df["cols"].astype(int)
        df[labels[0]] = df["min_1"] + " to " + df["max_1"]
        df[labels[1]] = df["min_2"] + " to " + df["max_2"]
        return df[["file", "size_mb", "rows", "cols", *labels]]

    s.heading("1. File inventory")
    fut_inv = inventory[inventory["kind"] == "futures"]
    crr_inv = inventory[inventory["kind"] == "crr"]
    s.line(f"Futures: {len(fut_inv)} files, {int(fut_inv['rows'].sum()):,} rows")
    s.table(shown("futures", ["settlement dates", "delivery months (Expiry)"]))
    s.line(f"CRR auction results: {len(crr_inv)} files, {int(crr_inv['rows'].sum()):,} rows")
    s.table(shown("crr", ["StartDate", "EndDate"]))
    s.line(f"Calendar: {cal['n_monthly']} monthly auctions, delivery months "
           f"{cal['monthly_range'][0]} to {cal['monthly_range'][1]}")
    s.table(shown("calendar", ["Auction (bid close)", "Results"]))
    if other:
        s.line("Other files (not read):")
        s.table(inventory[inventory["kind"] == "other"][["file", "size_mb"]])

    s.heading("2. Checks against the description")
    n_diff = int((checks_df["status"] == "DIFFERENT").sum())
    s.line(f"{n_diff} check(s) differ from the description." if n_diff else
           "Nothing differs from the description (notes are for information).")
    s.table(checks_df[["area", "check", "observed", "status"]])

    s.heading("3. Futures trading-date coverage")
    s.line(f"All files together: {fut['first_date']} to {fut['last_date']}, {fut['n_dates']} trading dates, "
           f"{fut['n_locations']} locations with monthly contracts.")
    s.table(fut["coverage"])
    s.line(f"Gaps longer than {MAX_DATE_GAP_DAYS} calendar days between consecutive trading dates:")
    s.table(fut["long_gaps"])
    s.line(f"Weekdays with no futures data (holidays or missing days): {len(fut['missing_weekdays'])}")
    s.table(fut["missing_weekdays"])

    s.heading("4. Futures contract patterns")
    s.table(fut["patterns"])
    if not fut["unparsed"].empty:
        s.line("Names that do not parse (first 10):")
        s.table(fut["unparsed"][["name", "rows"]], max_rows=10)

    s.heading("5. CRR categorical values (all files)")
    s.table(crr["values"])

    s.heading("Judgement calls")
    s.line("- Raw data is read from the data-room folder set in DATA_DIR rather than a copy in data/; it is only read.")
    s.line("- Contract names are split on the last three underscores (term, block, type), so locations with underscores stay whole.")
    s.line(f"- Date gaps are calendar days between consecutive trading dates; missing weekdays are listed separately.")
    s.write()


# =====================================================================================================================
# Data processing: clean futures settlements (monthly contracts, duplicates removed)
# =====================================================================================================================
RAW_COLS = ["Settlement Date", "Contract Name", "Expiry", "Settlement Price",
            "Open Interest", "Total Volume", "Lot Size"]
KEY = ["settlement_date", "delivery_month", "location", "block", "type"]


def read_file(path):
    df = pd.read_csv(path, usecols=lambda c: c.strip() in RAW_COLS)
    df.columns = [c.strip() for c in df.columns]
    name = df["Contract Name"].str.strip()
    parsed = name.drop_duplicates().to_frame("name")
    parsed = parsed.join(parsed["name"].str.extract(NAME_RE)).set_index("name")
    if parsed["location"].isna().any():
        bad = parsed.index[parsed["location"].isna()].tolist()
        raise SystemExit(f"{path.name}: contract names that do not parse: {bad[:5]}")
    p = parsed.loc[name.to_numpy()]
    return pd.DataFrame({
        "settlement_date": pd.to_datetime(df["Settlement Date"].astype(str), format="%Y%m%d"),
        "delivery_month": (df["Expiry"] // 100).astype(int),
        "location": p["location"].to_numpy(),
        "term": p["term"].to_numpy(),
        "block": p["block"].to_numpy(),
        "type": p["type"].to_numpy(),
        "price": df["Settlement Price"].to_numpy(),
        "open_interest": df["Open Interest"].to_numpy(),
        "volume": df["Total Volume"].to_numpy(),
        "lot_size": df["Lot Size"].to_numpy(),
    })


def naive_hours(month: int, block: str) -> int:
    start = pd.Timestamp(year=month // 100, month=month % 100, day=1)
    days = pd.date_range(start, start + pd.offsets.MonthEnd(0))
    weekdays = int((days.dayofweek < 5).sum())
    return {"on": 16 * weekdays, "2x16": 16 * (len(days) - weekdays), "7x8": 8 * len(days)}[block]


def run_clean_futures():
    step = "clean_futures"
    paths = sorted(DATA_DIR.glob(FUTURES_GLOB))
    parts, counts = [], []
    for path in paths:
        df = read_file(path)
        is_month = df["term"] == "month"
        in_blocks = is_month & df["block"].isin(FUTURES_BLOCKS)
        keep = in_blocks & df["type"].isin(FUTURES_TYPES)
        counts.append(dict(file=path.name, raw_rows=len(df), monthly=int(is_month.sum()),
                           monthly_in_blocks=int(in_blocks.sum()), kept_types=int(keep.sum())))
        parts.append(df.loc[keep].drop(columns="term").assign(file=path.name))

    fut = pd.concat(parts, ignore_index=True)

    dup = fut.drop(columns="file").duplicated()
    counts = pd.DataFrame(counts)
    removed = fut.loc[dup, "file"].value_counts()
    counts["exact_dups_removed"] = counts["file"].map(removed).fillna(0).astype(int)
    counts["final_rows"] = counts["kept_types"] - counts["exact_dups_removed"]
    fut = fut.loc[~dup].drop(columns="file").reset_index(drop=True)

    key_dups = int(fut.duplicated(KEY).sum())
    if key_dups:
        raise SystemExit(f"{key_dups} rows share date/month/location/block/type with different values: stop.")

    fut = fut.sort_values(KEY).reset_index(drop=True)

    lbt = (fut.groupby(["location", "block", "type"])
           .agg(rows=("price", "size"), delivery_months=("delivery_month", "nunique"),
                max_open_interest=("open_interest", "max"),
                share_oi_positive=("open_interest", lambda x: (x > 0).mean()),
                share_volume_positive=("volume", lambda x: (x > 0).mean()),
                first_date=("settlement_date", "min"), last_date=("settlement_date", "max"))
           .reset_index())
    lbt["share_oi_positive"] = lbt["share_oi_positive"].round(3)
    lbt["share_volume_positive"] = lbt["share_volume_positive"].round(4)

    quality = (fut.assign(missing_price=fut["price"].isna(), zero_oi=fut["open_interest"] == 0,
                          zero_price=fut["price"] == 0, negative_price=fut["price"] < 0)
               .groupby("type")[["missing_price", "zero_oi", "zero_price", "negative_price"]].mean())
    quality.loc["all"] = [fut["price"].isna().mean(), (fut["open_interest"] == 0).mean(),
                          (fut["price"] == 0).mean(), (fut["price"] < 0).mean()]
    quality = quality.round(4).reset_index()

    # Lot size = hours in the block (MWh per 1 MW contract), compared with a simple hour count
    lots = fut.groupby(["delivery_month", "block"])["lot_size"].agg(["nunique", "min", "max"]).reset_index()
    lots["naive_hours"] = [naive_hours(m, b) for m, b in zip(lots["delivery_month"], lots["block"])]
    lots["diff_vs_naive"] = lots["max"] - lots["naive_hours"]
    lot_inconsistent = lots[lots["nunique"] > 1]
    lot_diff = lots[lots["diff_vs_naive"] != 0]

    sample = fut.sample(5, random_state=7).sort_values(KEY)

    out = fut.copy()
    out["settlement_date"] = out["settlement_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(out_dir(step) / "futures_clean.csv.gz", index=False)
    save_csv(counts, step, "row_counts")
    lbt_out = lbt.copy()
    for c in ["first_date", "last_date"]:
        lbt_out[c] = lbt_out[c].dt.strftime("%Y-%m-%d")
    save_csv(lbt_out, step, "location_block_type")
    save_csv(quality, step, "quality")
    save_csv(lots, step, "lot_size_check")
    save_csv(sample.assign(settlement_date=sample["settlement_date"].dt.strftime("%Y-%m-%d")), step, "sample_rows")

    s = Summary(step, "Clean futures")
    s.line(f"Clean table: {len(fut):,} rows, {fut['location'].nunique()} locations, "
           f"settlement dates {fut['settlement_date'].min():%Y-%m-%d} to {fut['settlement_date'].max():%Y-%m-%d}, "
           f"delivery months {fut['delivery_month'].min()} to {fut['delivery_month'].max()}.")
    s.line("Saved as outputs/processed_data/stage1/futures_clean.csv.gz (gzip CSV: too many rows for Excel anyway).")
    s.line()

    s.heading("1. Row counts per file")
    s.table(counts)

    s.heading("2. Location x block x type")
    s.line("Rows (number of daily settlements):")
    lbt["col"] = lbt["block"] + "_" + lbt["type"]
    order = [f"{b}_{t}" for t in FUTURES_TYPES for b in FUTURES_BLOCKS]
    rows_pivot = lbt.pivot(index="location", columns="col", values="rows").reindex(columns=order)
    s.table(rows_pivot.fillna(0).astype(int).replace(0, "-").reset_index())
    s.line("Max open interest (contracts):")
    oi_pivot = lbt.pivot(index="location", columns="col", values="max_open_interest").reindex(columns=order)
    s.table(oi_pivot.map(lambda x: "-" if pd.isna(x) else f"{int(x):,}").reset_index())

    s.heading("3. Missing prices and zero open interest (share of rows)")
    s.table(quality)

    s.heading("4. Lot size (hours per contract) check")
    s.line(f"Delivery-month x block combinations: {len(lots)}; with more than one lot size across "
           f"locations/types: {len(lot_inconsistent)}; differing from a simple weekday/weekend/day count: {len(lot_diff)}.")
    if len(lot_diff):
        s.table(lot_diff, max_rows=20)

    s.heading("5. Five sample rows")
    s.table(sample)

    s.heading("Judgement calls")
    s.line("- Volume is the Total Volume column (Block Volume and EFRP Volume are not used).")
    s.line("- All delivery months are kept (later stages pick the ones they need); the table is saved gzipped.")
    s.write()


# =====================================================================================================================
# Data processing: auction dates and the futures date for each delivery month
# =====================================================================================================================
CHECK_MONTH, CHECK_BID_CLOSE = 202504, "2025-03-13"


def load_monthly_calendar():
    cal = pd.read_csv(DATA_DIR / CALENDAR_FILE)
    cal.columns = [c.strip() for c in cal.columns]
    cal = cal[cal["Auction Type"].str.strip() == "Monthly"].copy()
    cal["delivery_month"] = cal["Year"].astype(int) * 100 + cal["Period"].astype(int)
    cal["bid_close"] = pd.to_datetime(cal["Auction"], format="%m/%d/%Y")
    cal["results"] = pd.to_datetime(cal["Results"], format="%m/%d/%Y")
    return cal.rename(columns={"Auction Name": "auction_name"})[
        ["delivery_month", "auction_name", "bid_close", "results"]]


# Futures date: last settlement on or before the anchor date with prices for that delivery month;
# skipped if it is more than MAX_STALENESS_DAYS old.
def choose_futures_dates(dates: pd.DataFrame, fut_dates: pd.DataFrame, anchor: str) -> pd.DataFrame:
    first_futures_date = fut_dates["settlement_date"].min()
    anchor_col = {"bid_close": "bid_close", "results": "results"}[anchor]
    rows = []
    for r in dates.itertuples():
        anchor_date = getattr(r, anchor_col)
        avail = fut_dates.loc[(fut_dates["delivery_month"] == r.delivery_month)
                              & (fut_dates["settlement_date"] <= anchor_date), "settlement_date"]
        if avail.empty:
            reason = ("anchor date is before the futures data starts "
                      f"({first_futures_date:%Y-%m-%d})" if anchor_date < first_futures_date
                      else "no futures prices for this delivery month on or before the anchor date")
            rows.append(dict(futures_date=pd.NaT, days_before_anchor=None, status="skipped", reason=reason))
            continue
        fdate = avail.max()
        lag = (anchor_date - fdate).days
        if lag > MAX_STALENESS_DAYS:
            rows.append(dict(futures_date=fdate, days_before_anchor=lag, status="skipped",
                             reason=f"last futures date is {lag} days before the anchor (> {MAX_STALENESS_DAYS})"))
        else:
            rows.append(dict(futures_date=fdate, days_before_anchor=lag, status="ok", reason=""))

    table = pd.concat([dates.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    table.insert(4, "anchor", anchor)
    table["days_before_anchor"] = table["days_before_anchor"].astype("Int64")
    return table


def futures_dates_available(fut: pd.DataFrame, settlement_type: str) -> pd.DataFrame:
    fut = fut[fut["type"] == settlement_type]
    return (fut[["delivery_month", "settlement_date"]].drop_duplicates()
            .assign(settlement_date=lambda d: pd.to_datetime(d["settlement_date"])))


def run_auction_dates():
    step = "auction_dates"
    crr_months = sorted(int(re.search(r"(\d{6})", p.name).group(1))
                        for p in DATA_DIR.glob(CRR_GLOB))
    cal = load_monthly_calendar()
    dates = cal[cal["delivery_month"].isin(crr_months)].sort_values("delivery_month").reset_index(drop=True)
    missing = sorted(set(crr_months) - set(dates["delivery_month"]))
    if missing:
        raise SystemExit(f"CRR months with no monthly auction in the calendar: {missing}")

    fut = pd.read_csv(saved_file("clean_futures", "futures_clean.csv.gz"),
                      usecols=["settlement_date", "delivery_month", "type"])
    fut_dates = futures_dates_available(fut, SETTLEMENT_TYPE)
    first_futures_date = fut_dates["settlement_date"].min()
    last_futures_date = fut_dates["settlement_date"].max()

    table = choose_futures_dates(dates, fut_dates, FUTURES_DATE_ANCHOR)

    check = table.loc[table["delivery_month"] == CHECK_MONTH].iloc[0]
    check_ok = check["bid_close"] == pd.Timestamp(CHECK_BID_CLOSE)
    if not check_ok:
        raise SystemExit(f"{CHECK_MONTH} bid close is {check['bid_close']:%Y-%m-%d}, expected {CHECK_BID_CLOSE}: stop.")
    ok = table[table["status"] == "ok"]
    skipped = table[table["status"] == "skipped"]
    order_ok = bool(((table["bid_close"] < table["results"])
                     & (table["results"] < pd.to_datetime(table["delivery_month"].astype(str), format="%Y%m"))).all())

    out = table.copy()
    for c in ["bid_close", "results", "futures_date"]:
        out[c] = out[c].dt.strftime("%Y-%m-%d")
    save_csv(out, step, "auction_dates")

    s = Summary(step, "Auction dates and futures dates")
    s.line(f"{len(table)} delivery months with CRR results ({table['delivery_month'].min()} to "
           f"{table['delivery_month'].max()}): {len(ok)} ok, {len(skipped)} skipped.")
    s.line(f"Futures date = last {SETTLEMENT_TYPE} settlement date on or before the "
           f"{FUTURES_DATE_ANCHOR.replace('_', ' ')} date; futures data covers "
           f"{first_futures_date:%Y-%m-%d} to {last_futures_date:%Y-%m-%d}.")
    s.line()
    s.heading("1. Full table")
    s.table(out.astype(object).fillna(""))
    s.heading("2. Checks")
    s.line(f"- April 2025 (202504) bid close = {check['bid_close']:%Y-%m-%d} (expected {CHECK_BID_CLOSE}): "
           f"{'ok' if check_ok else 'FAIL'}; futures date {check['futures_date']:%Y-%m-%d}.")
    s.line(f"- Bid close < results < delivery month start in every row: {'ok' if order_ok else 'FAIL'}.")
    lag_counts = ok["days_before_anchor"].astype(int).value_counts().sort_index()
    s.line("- Days between futures date and anchor (ok months): "
           + ", ".join(f"{k} days: {v}" for k, v in lag_counts.items()) + ".")
    s.heading("3. Skipped months")
    s.table(skipped[["delivery_month", "bid_close", "reason"]].assign(
        bid_close=skipped["bid_close"].dt.strftime("%Y-%m-%d")))
    s.heading("Judgement calls")
    s.line("- A futures date counts only if that delivery month has settlements of the chosen type on it, "
           "not just any trading on that day.")
    s.line("- The settlement on the bid-close day itself is allowed (on or before): results are posted "
           "days later, so that price cannot contain the CRR clearing price.")
    s.write()


# =====================================================================================================================
# Data processing: CRR obligation path prices (one price per month, block, source, sink)
# =====================================================================================================================
SPREAD_TOL = 1e-6


def read_month(path):
    month = int(re.search(r"(\d{6})", path.name).group(1))
    df = pd.read_csv(path, low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    for c in ["HedgeType", "TimeOfUse", "Bid24Hour", "Source", "Sink", "BidType", "CRRType"]:
        df[c] = df[c].astype(str).str.strip()
    start = pd.to_datetime(df["StartDate"], format="%m/%d/%Y")
    df["month_mismatch"] = start.dt.year * 100 + start.dt.month != month
    df["delivery_month"] = month
    return df


def run_crr_paths():
    step = "crr_paths"
    paths = sorted(DATA_DIR.glob(CRR_GLOB))
    kept, counts, types = [], [], []
    for path in paths:
        df = read_month(path)
        is_hedge = df["HedgeType"] == HEDGE_TYPE
        keep = is_hedge & ((df["Bid24Hour"] == "No") if EXCLUDE_BID24 else True)
        counts.append(dict(delivery_month=int(df["delivery_month"].iat[0]), raw_rows=len(df),
                           obligations=int(is_hedge.sum()),
                           obl_bid24_yes=int((is_hedge & (df["Bid24Hour"] == "Yes")).sum()),
                           kept=int(keep.sum()), start_month_mismatch=int(df["month_mismatch"].sum())))
        k = df.loc[keep]
        types.append(k.groupby(["BidType", "CRRType"]).size())
        kept.append(k[["delivery_month", "TimeOfUse", "Source", "Sink", "MW", "ShadowPricePerMWH", "BidType"]])

    counts = pd.DataFrame(counts)
    if counts["start_month_mismatch"].sum():
        raise SystemExit("Some rows have a StartDate outside the file's month: stop.")
    crr = pd.concat(kept, ignore_index=True)
    unknown_tou = set(crr["TimeOfUse"]) - set(BLOCKS)
    if unknown_tou:
        raise SystemExit(f"Unexpected TimeOfUse values: {unknown_tou}")

    key = ["delivery_month", "TimeOfUse", "Source", "Sink"]
    paths_df = (crr.groupby(key)
                .agg(price=("ShadowPricePerMWH", "first"), price_min=("ShadowPricePerMWH", "min"),
                     price_max=("ShadowPricePerMWH", "max"), awards=("MW", "size"), mw=("MW", "sum"),
                     sells=("BidType", lambda x: int((x == "SELL").sum())))
                .reset_index())
    paths_df["spread"] = paths_df["price_max"] - paths_df["price_min"]
    max_spread = float(paths_df["spread"].max())
    if max_spread > SPREAD_TOL:
        bad = paths_df.nlargest(5, "spread")
        raise SystemExit(f"Paths with more than one price (max spread {max_spread}):\n{bad}")
    self_paths = int((paths_df["Source"] == paths_df["Sink"]).sum())

    rev = paths_df.merge(paths_df[key + ["price"]].rename(columns={"Source": "Sink", "Sink": "Source", "price": "rev_price"}),
                         on=key)
    rev_err = (rev["price"] + rev["rev_price"]).abs()

    paths_df = paths_df.rename(columns={"TimeOfUse": "block", "Source": "source", "Sink": "sink"})
    paths_df.insert(2, "futures_block", paths_df["block"].map(BLOCK_MAP))
    paths_df = paths_df[["delivery_month", "block", "futures_block", "source", "sink", "price",
                         "awards", "sells", "mw", "spread"]]

    per = (paths_df.groupby(["delivery_month", "block"])
           .agg(paths=("price", "size"), awards=("awards", "sum"), max_spread=("spread", "max"))
           .reset_index())
    nodes = (pd.concat([paths_df[["delivery_month", "block", "source"]].rename(columns={"source": "node"}),
                        paths_df[["delivery_month", "block", "sink"]].rename(columns={"sink": "node"})])
             .drop_duplicates().groupby(["delivery_month", "block"]).size().rename("nodes").reset_index())
    per = per.merge(nodes, on=["delivery_month", "block"])
    per = per.rename(columns={"awards": "rows_kept"})[["delivery_month", "block", "rows_kept", "paths", "nodes", "max_spread"]]

    wide = per.pivot(index="delivery_month", columns="block", values=["rows_kept", "paths", "nodes"])
    wide.columns = [f"{b}_{m}" for m, b in wide.columns]
    wide = wide[[f"{b}_{m}" for b in BLOCKS for m in ["rows_kept", "paths", "nodes"]]]
    wide["max_spread"] = per.groupby("delivery_month")["max_spread"].max()
    wide = wide.reset_index()

    fut_locs = sorted(load_csv("clean_futures", "location_block_type")["location"].unique())
    touch = pd.concat([paths_df[["delivery_month", "block", "source"]].rename(columns={"source": "location"}),
                       paths_df[["delivery_month", "block", "sink"]].rename(columns={"sink": "location"})])
    touch = touch[touch["location"].isin(fut_locs)]
    loc_month = (touch.groupby(["location", "delivery_month"]).size().unstack(fill_value=0)
                 .reindex(index=fut_locs, columns=sorted(paths_df["delivery_month"].unique()), fill_value=0))
    n_months = loc_month.shape[1]
    loc_block_months = (touch.drop_duplicates(["location", "block", "delivery_month"])
                        .groupby(["location", "block"]).size().unstack(fill_value=0)
                        .reindex(index=fut_locs, columns=BLOCKS, fill_value=0))
    loc_summary = pd.DataFrame({
        "location": fut_locs,
        **{f"months_{b}": loc_block_months[b].to_numpy() for b in BLOCKS},
        "min_paths_in_a_month": loc_month.min(axis=1).to_numpy(),
        "median_paths_per_month": loc_month.median(axis=1).to_numpy(),
        "months_missing": [", ".join(str(m) for m in loc_month.columns[loc_month.loc[l] == 0]) or "-"
                           for l in fut_locs],
    })

    type_mix = pd.concat(types).groupby(level=[0, 1]).sum().rename("rows").reset_index()

    save_csv(paths_df, step, "crr_paths")
    save_csv(counts, step, "row_counts")
    save_csv(per, step, "month_block_summary")
    save_csv(loc_month.reset_index(), step, "futures_location_paths_by_month")
    save_csv(loc_summary, step, "futures_location_summary")

    s = Summary(step, "Clean CRR path prices")
    s.line(f"{len(paths)} auction files; kept {len(crr):,} of {counts['raw_rows'].sum():,} rows "
           f"({HEDGE_TYPE}, Bid24Hour == No) -> {len(paths_df):,} distinct paths "
           f"(month x block x source x sink).")
    s.line(f"Dropped {counts['obl_bid24_yes'].sum():,} obligation rows with Bid24Hour == Yes.")
    s.line()
    s.heading("1. Checks")
    s.line(f"- StartDate month = file month: {counts['start_month_mismatch'].sum()} rows differ (ok).")
    s.line(f"- One price per path: max within-path spread = {max_spread:.2e} $/MWh (ok, below {SPREAD_TOL}).")
    s.line(f"- Paths with source == sink: {self_paths}.")
    s.line(f"- Reverse pairs (A->B and B->A both cleared, same month and block): {len(rev) // 2:,}; "
           f"max |price(A->B) + price(B->A)| = {rev_err.max() if len(rev) else float('nan'):.2e}.")
    s.line("- Obligation rows kept, by BidType x CRRType:")
    s.table(type_mix)
    s.heading("2. Per delivery month and block: rows kept, distinct paths, distinct nodes")
    s.table(wide)
    s.heading("3. Futures locations as a source or sink")
    s.line(f"Months (of {n_months}) in which each futures location is on at least one cleared path, by block; "
           "full location x month path counts are in futures_location_paths_by_month.csv.")
    s.table(loc_summary)
    s.heading("Judgement calls")
    s.line("- BUY and SELL awards are pooled: both clear at the same path price, which the spread check confirms.")
    s.line(f"- 'Single price' tolerance is {SPREAD_TOL} $/MWh, since prices are written to 6 decimals.")
    s.write()


# =====================================================================================================================
# Data processing: node prices from the CRR path prices
# =====================================================================================================================

# Least squares on price(sink) - price(source) = path price for every cleared path, reference node fixed at 0.
# Nodes not connected to the reference through cleared paths get NaN.
def solve_block(paths: pd.DataFrame, ref: str):
    nodes = np.array(sorted(set(paths["source"]) | set(paths["sink"])))
    idx = {n: i for i, n in enumerate(nodes)}
    src = paths["source"].map(idx).to_numpy()
    snk = paths["sink"].map(idx).to_numpy()
    n_nodes, n_paths = len(nodes), len(paths)

    adj = sparse.coo_matrix((np.ones(n_paths), (src, snk)), shape=(n_nodes, n_nodes))
    n_comp, labels = connected_components(adj, directed=False)
    if ref not in idx:
        price = np.full(n_nodes, np.nan)
        connected = np.zeros(n_nodes, dtype=bool)
        resid = np.full(n_paths, np.nan)
        fit = dict(components=n_comp, ref_present=False, paths_used=0)
    else:
        connected = labels == labels[idx[ref]]
        use = connected[src]
        unknown = np.flatnonzero(connected & (nodes != ref))
        col = np.full(n_nodes, -1)
        col[unknown] = np.arange(len(unknown))

        rows = np.arange(use.sum())
        s_col, k_col = col[src[use]], col[snk[use]]
        r = np.concatenate([rows[k_col >= 0], rows[s_col >= 0]])
        c = np.concatenate([k_col[k_col >= 0], s_col[s_col >= 0]])
        v = np.concatenate([np.ones((k_col >= 0).sum()), -np.ones((s_col >= 0).sum())])
        A = sparse.csr_matrix((v, (r, c)), shape=(use.sum(), len(unknown)))
        b = paths["price"].to_numpy()[use]
        x = spsolve((A.T @ A).tocsc(), A.T @ b)

        price = np.full(n_nodes, np.nan)
        price[unknown] = x
        price[idx[ref]] = 0.0
        resid = np.full(n_paths, np.nan)
        resid[use] = price[snk[use]] - price[src[use]] - b
        fit = dict(components=n_comp, ref_present=True, paths_used=int(use.sum()))

    degree = np.bincount(np.concatenate([src, snk]), minlength=n_nodes)
    node_table = pd.DataFrame({"node": nodes, "price": price, "connected": connected, "paths": degree})
    return node_table, fit, resid


def run_node_prices():
    step = "node_prices"
    ref = REFERENCE_NODE
    paths = load_csv("crr_paths", "crr_paths")
    fut_locs = set(load_csv("clean_futures", "location_block_type")["location"])

    node_parts, fit_rows, resid_parts = [], [], []
    for (month, block), g in paths.groupby(["delivery_month", "block"], sort=True):
        g = g.reset_index(drop=True)
        nodes, fit, resid = solve_block(g, ref)
        nodes.insert(0, "block", block)
        nodes.insert(0, "delivery_month", month)
        node_parts.append(nodes)

        g = g.assign(fitted=g["price"] + resid, fit_error=resid)
        resid_parts.append(g)
        hub = g["source"].str.startswith("HB_") & g["sink"].str.startswith("HB_")
        hub_err = g.loc[hub, "fit_error"].abs()
        unconnected = nodes.loc[~nodes["connected"], "node"]
        fit_rows.append(dict(
            delivery_month=month, block=block, paths=len(g), nodes=len(nodes),
            unconnected_nodes=len(unconnected), components=fit["components"],
            ref_present=fit["ref_present"], paths_used=fit["paths_used"],
            max_abs_fit_error=float(np.nanmax(np.abs(resid))) if fit["paths_used"] else np.nan,
            rms_fit_error=float(np.sqrt(np.nanmean(resid ** 2))) if fit["paths_used"] else np.nan,
            hub_to_hub_paths=int(hub.sum()),
            hub_to_hub_max_error=float(hub_err.max()) if len(hub_err) else np.nan,
            futures_locations_unconnected=", ".join(sorted(fut_locs & set(unconnected))) or "-",
        ))

    node_prices = pd.concat(node_parts, ignore_index=True)
    fit = pd.DataFrame(fit_rows)
    resid = pd.concat(resid_parts, ignore_index=True)

    worst = float(fit["max_abs_fit_error"].max())
    hub_pairs = resid[resid["source"].str.startswith("HB_") & resid["sink"].str.startswith("HB_")]

    save_csv(node_prices, step, "node_prices")
    save_csv(fit, step, "fit_summary")
    save_csv(hub_pairs[["delivery_month", "block", "source", "sink", "price", "fitted", "fit_error"]],
             step, "hub_to_hub_check")

    s = Summary(step, "Node prices")
    s.line(f"Solved {len(fit)} month x block systems (reference {ref} = 0) with sparse least squares, "
           "one equation per cleared path.")
    s.line(f"Worst fit error over all paths: {worst:.2e} $/MWh (tolerance {NODE_FIT_TOL}).")
    s.line()
    s.heading("1. Per month and block")
    shown = fit.drop(columns=["ref_present", "paths_used"]).copy()
    for c in ["max_abs_fit_error", "rms_fit_error", "hub_to_hub_max_error"]:
        shown[c] = shown[c].map(lambda x: f"{x:.1e}")
    s.table(shown)
    s.heading("2. Checks")
    s.line(f"- Reference node present in every system: {'yes' if fit['ref_present'].all() else 'NO'}.")
    s.line(f"- Max absolute fit error below {NODE_FIT_TOL} in every system: "
           f"{'yes' if worst < NODE_FIT_TOL else 'NO'}.")
    s.line(f"- Hub-to-hub paths that cleared directly: {len(hub_pairs):,}; max |path price - "
           f"(pi_sink - pi_source)| = {hub_pairs['fit_error'].abs().max():.2e}.")
    s.line(f"- Systems with more than one connected component: {(fit['components'] > 1).sum()}; "
           f"unconnected nodes in total: {fit['unconnected_nodes'].sum()}; "
           f"futures locations ever unconnected: "
           f"{', '.join(sorted(set(', '.join(fit['futures_locations_unconnected']).split(', ')) - {'-'})) or 'none'}.")
    ex = hub_pairs[(hub_pairs["delivery_month"] == 202504) & (hub_pairs["block"] == "PeakWD")].head(6)
    s.line("- Example, April 2025 PeakWD hub-to-hub paths (cleared price vs solved difference):")
    s.table(ex[["source", "sink", "price", "fitted", "fit_error"]])
    s.heading("Judgement calls")
    s.line("- Least squares is solved through the normal equations (A'A x = A'b) with a sparse direct solver; "
           "the systems have under 1,000 nodes, so this is exact to machine precision.")
    s.line("- 'Hub' means a node name starting with HB_ (this includes HB_BUSAVG and HB_HUBAVG if they cleared).")
    s.write()

    if not fit["ref_present"].all() or worst >= NODE_FIT_TOL:
        raise SystemExit("Fit check failed: stop and review before going on.")


# =====================================================================================================================
# Data processing: futures prices on the futures date; liquidity and stale-price checks
# =====================================================================================================================
LETTER = {"on": "D", "2x16": "E", "7x8": "O"}


# Share of days on which two locations' daily price changes are identical (one is marked off the other).
def stale_pairs(window: pd.DataFrame) -> pd.DataFrame:
    px = window.pivot(index="settlement_date", columns="location", values="price").sort_index()
    d = px.diff().iloc[1:]
    locs = d.columns.to_numpy()
    v = d.to_numpy()
    both = ~np.isnan(v)[:, :, None] & ~np.isnan(v)[:, None, :]
    same = (np.abs(v[:, :, None] - v[:, None, :]) < STALE_CHANGE_TOL) & both
    flat = (np.abs(v[:, :, None]) < STALE_CHANGE_TOL) & (np.abs(v[:, None, :]) < STALE_CHANGE_TOL) & both
    n = both.sum(axis=0)
    i, j = np.triu_indices(len(locs), k=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({"A": locs[i], "B": locs[j], "days": n[i, j],
                             "share_identical": same.sum(axis=0)[i, j] / n[i, j],
                             "share_both_flat": flat.sum(axis=0)[i, j] / n[i, j]})


def basis_age(hist: pd.DataFrame, futures_date, ref: str) -> pd.DataFrame:
    px = hist.pivot(index="settlement_date", columns="location", values="price").sort_index()
    if ref not in px:
        return pd.DataFrame()
    spread = px.drop(columns=ref).sub(px[ref], axis=0)
    changed = spread.diff().abs() > STALE_CHANGE_TOL
    rows = []
    for loc in spread.columns:
        days = changed.index[changed[loc].to_numpy()]
        first = spread[loc].first_valid_index()
        if len(days):
            rows.append(dict(location=loc, last_change=days.max(), age_days=(futures_date - days.max()).days,
                             changed_in_history=True))
        else:
            rows.append(dict(location=loc, last_change=pd.NaT, age_days=(futures_date - first).days,
                             changed_in_history=False))
    return pd.DataFrame(rows)


def build_panel(dates: pd.DataFrame, fut: pd.DataFrame, locations: list) -> pd.DataFrame:
    grid = (dates[["delivery_month", "futures_date"]]
            .merge(pd.DataFrame({"futures_block": FUTURES_BLOCKS}), how="cross")
            .merge(pd.DataFrame({"location": locations}), how="cross"))
    on_date = fut.rename(columns={"block": "futures_block", "settlement_date": "futures_date"})
    panel = grid.merge(on_date[["delivery_month", "futures_date", "futures_block", "location",
                                "price", "open_interest", "volume", "lot_size"]],
                       on=["delivery_month", "futures_date", "futures_block", "location"], how="left")
    panel.insert(2, "block", panel["futures_block"].map(FUT_TO_TOU))
    panel["available"] = panel["price"].notna()
    return panel


def run_futures_panel():
    step = "futures_panel"
    dates = load_csv("auction_dates", "auction_dates", parse_dates=["futures_date"])
    dates = dates[dates["status"] == "ok"]
    fut = pd.read_csv(saved_file("clean_futures", "futures_clean.csv.gz"), parse_dates=["settlement_date"])
    fut = fut[(fut["type"] == SETTLEMENT_TYPE) & fut["block"].isin(FUTURES_BLOCKS)
              & fut["delivery_month"].isin(dates["delivery_month"])]
    all_locs = sorted(load_csv("clean_futures", "location_block_type")["location"].unique())

    panel = build_panel(dates, fut, all_locs)

    avail = panel[panel["available"]].copy()
    avail["letter"] = avail["futures_block"].map(LETTER)
    cells = (avail.groupby(["location", "delivery_month"])["letter"]
             .agg(lambda x: "".join(l if l in set(x) else "-" for l in "DEO")))
    avail_tbl = (cells.unstack().reindex(index=all_locs, columns=sorted(dates["delivery_month"]))
                 .fillna("---"))
    avail_tbl.columns = [str(c)[2:] for c in avail_tbl.columns]

    loc_block = (panel.groupby(["location", "block"])
                 .agg(months_with_price=("available", "sum"),
                      months_oi_positive=("open_interest", lambda x: int((x > 0).sum())),
                      months_volume_positive=("volume", lambda x: int((x > 0).sum())))
                 .reset_index())

    parts = []
    for r in dates.itertuples():
        start = r.futures_date - pd.Timedelta(days=STALE_WINDOW_DAYS)
        w = fut[(fut["delivery_month"] == r.delivery_month) & (fut["settlement_date"] >= start)
                & (fut["settlement_date"] <= r.futures_date)]
        for blk, g in w.groupby("block"):
            sp = stale_pairs(g)
            sp.insert(0, "block", FUT_TO_TOU[blk])
            sp.insert(0, "delivery_month", r.delivery_month)
            parts.append(sp)
    stale = pd.concat(parts, ignore_index=True)

    ref = REFERENCE_NODE
    ages = []
    for r in dates.itertuples():
        hist = fut[(fut["delivery_month"] == r.delivery_month) & (fut["settlement_date"] <= r.futures_date)]
        for blk, g in hist.groupby("block"):
            a = basis_age(g, r.futures_date, ref)
            if len(a):
                ages.append(a.assign(delivery_month=r.delivery_month, block=FUT_TO_TOU[blk]))
    ages = pd.concat(ages, ignore_index=True)
    age_tbl = (ages.groupby(["location", "block"])
               .agg(median_age_days=("age_days", "median"), max_age_days=("age_days", "max"),
                    months_never_changed=("changed_in_history", lambda x: int((~x).sum())),
                    months=("age_days", "size"))
               .reset_index())

    both_ways = pd.concat([stale.rename(columns={"A": "location", "B": "partner"}),
                           stale.rename(columns={"B": "location", "A": "partner"})])
    fam = (both_ways.groupby(["location", "block", "partner"])["share_identical"].mean().reset_index()
           .assign(is_hub=lambda d: d["partner"].str.startswith("HB_"))
           .sort_values(["location", "block", "share_identical", "is_hub", "partner"],
                        ascending=[True, True, False, False, True])
           .groupby(["location", "block"]).head(1))
    fam["share_identical"] = fam["share_identical"].round(2)
    stale["flagged"] = stale["share_identical"] > STALE_SHARE
    by_pair = (stale.groupby(["A", "B", "block"])
               .agg(months=("flagged", "size"), months_flagged=("flagged", "sum"),
                    mean_share_identical=("share_identical", "mean"),
                    mean_share_both_flat=("share_both_flat", "mean"))
               .reset_index().sort_values(["months_flagged", "mean_share_identical"], ascending=False))
    by_pair["mean_share_identical"] = by_pair["mean_share_identical"].round(2)
    by_pair["mean_share_both_flat"] = by_pair["mean_share_both_flat"].round(2)

    vs_ref = stale[(stale["A"] == ref) | (stale["B"] == ref)].copy()
    vs_ref["location"] = np.where(vs_ref["A"] == ref, vs_ref["B"], vs_ref["A"])
    vs_ref_tbl = (vs_ref.groupby(["location", "block"])["share_identical"].mean().unstack()
                  .reindex(columns=list(BLOCK_MAP)).round(2).reset_index())

    out = panel.copy()
    out["futures_date"] = out["futures_date"].dt.strftime("%Y-%m-%d")
    save_csv(out, step, "futures_panel")
    save_csv(avail_tbl.reset_index(), step, "availability")
    save_csv(loc_block, step, "location_block_liquidity")
    save_csv(stale, step, "stale_pairs_by_month")
    save_csv(by_pair, step, "stale_pairs_summary")
    save_csv(vs_ref_tbl, step, "stale_vs_reference")
    save_csv(ages.assign(last_change=ages["last_change"].dt.strftime("%Y-%m-%d")), step, "basis_age_by_month")
    save_csv(age_tbl, step, "basis_age_summary")
    save_csv(fam.drop(columns="is_hub"), step, "mark_families")

    s = Summary(step, "Futures panel at the auction date")
    n_cells = len(panel)
    s.line(f"{len(dates)} delivery months x {len(FUTURES_BLOCKS)} blocks x {len(all_locs)} locations = "
           f"{n_cells:,} cells; {int(panel['available'].sum()):,} have a {SETTLEMENT_TYPE} price on the futures date.")
    s.line()
    s.heading("1. Availability (location x delivery month)")
    s.line("Letters = blocks with a price on the futures date: D = PeakWD (on), E = PeakWE (2x16), O = Off-peak (7x8); "
           "'-' = missing.")
    s.table(avail_tbl.reset_index())
    s.heading("2. Open interest and volume on the futures date (months out of the usable ones)")
    lb = loc_block[loc_block["months_with_price"] > 0]
    s.table(lb.pivot(index="location", columns="block",
                     values=["months_with_price", "months_oi_positive", "months_volume_positive"])
            .reindex(columns=list(BLOCK_MAP), level=1).fillna(0).astype(int).reset_index())
    s.heading("3. Stale-price check")
    s.line(f"Window: {STALE_WINDOW_DAYS} calendar days up to the futures date (about 9 daily changes). "
           f"Identical = daily changes within {STALE_CHANGE_TOL} $/MWh. "
           f"Flagged = identical on more than {STALE_SHARE:.0%} of days.")
    s.line(f"Pair x month x block tests: {len(stale):,}; flagged: {int(stale['flagged'].sum()):,} "
           f"({stale['flagged'].mean():.0%}). Nearly every pair is flagged: locations are marked as a parent "
           "price plus a basis that is only updated now and then (see mark families and basis age below).")
    s.line("Pairs flagged most often (months flagged out of months tested):")
    s.table(by_pair.head(25))
    s.line(f"Average share of days on which each location's daily change equals {ref}'s "
           "(i.e. its spread to the reference does not move):")
    s.table(vs_ref_tbl)
    s.line("Mark families: the location each one moves identically with most often (mean share of days):")
    fam_tbl = fam.pivot(index="location", columns="block", values="partner").reindex(columns=list(BLOCK_MAP))
    fam_share = fam.pivot(index="location", columns="block", values="share_identical").reindex(columns=list(BLOCK_MAP))
    s.table(pd.DataFrame({b: fam_tbl[b].fillna("") + fam_share[b].map(lambda x: "" if pd.isna(x) else f" ({x:.2f})")
                          for b in BLOCK_MAP}).reset_index())
    s.line(f"Age of each location's spread to {ref} on the futures date (calendar days since it last changed, "
           "over all prior settlements of that delivery month):")
    s.table(age_tbl.pivot(index="location", columns="block", values="median_age_days")
            .reindex(columns=list(BLOCK_MAP)).add_prefix("median_").join(
            age_tbl.pivot(index="location", columns="block", values="months_never_changed")
            .reindex(columns=list(BLOCK_MAP)).add_prefix("never_changed_")).reset_index())
    s.line("never_changed = months in which the spread never moved in the whole listed history of the contract.")
    s.heading("Judgement calls")
    s.line(f"- 'Most days' is read as more than {STALE_SHARE:.0%}; days where both prices are unchanged "
           "count as identical and are also reported separately (share_both_flat).")
    s.line(f"- Tolerance {STALE_CHANGE_TOL} $/MWh allows for prices rounded to 4 decimals.")
    s.write()


# =====================================================================================================================
# Data processing: pair gaps
# =====================================================================================================================
# G(A->B) = futures spread (F_B - F_A) - CRR price (pi_B - pi_A). G > 0: the CRR is cheap relative to futures.
CHECK = dict(delivery_month=202504, block="PeakWD", A="HB_NORTH", B="HB_WEST",
             G=3.12, futures_spread=2.78, crr_price=-0.35)
CHECK_TOL = 0.02


def build_gaps(panel: pd.DataFrame, nodes: pd.DataFrame):
    panel = panel[panel["available"]]
    nodes = nodes[nodes["connected"] & nodes["price"].notna()]

    loc = panel.merge(nodes.rename(columns={"node": "location", "price": "pi"})[["delivery_month", "block", "location", "pi"]],
                      on=["delivery_month", "block", "location"], how="left")
    no_node = loc[loc["pi"].isna()]
    loc = loc.dropna(subset=["pi"])

    cols = ["delivery_month", "block", "futures_block", "futures_date", "location", "price", "pi",
            "open_interest", "volume"]
    a = loc[cols].rename(columns={"location": "A", "price": "F_A", "pi": "pi_A", "open_interest": "oi_A", "volume": "vol_A"})
    b = loc[cols].rename(columns={"location": "B", "price": "F_B", "pi": "pi_B", "open_interest": "oi_B", "volume": "vol_B"})
    gaps = a.merge(b, on=["delivery_month", "block", "futures_block", "futures_date"])
    gaps = gaps[gaps["A"] < gaps["B"]].copy()

    gaps["futures_spread"] = gaps["F_B"] - gaps["F_A"]
    gaps["crr_price"] = gaps["pi_B"] - gaps["pi_A"]
    gaps["G"] = gaps["futures_spread"] - gaps["crr_price"]
    gaps["liquid"] = (gaps["oi_A"] > 0) & (gaps["oi_B"] > 0)
    gaps = gaps[["delivery_month", "block", "futures_block", "futures_date", "A", "B", "F_A", "F_B",
                 "futures_spread", "pi_A", "pi_B", "crr_price", "G", "oi_A", "oi_B", "vol_A", "vol_B", "liquid"]]
    gaps = gaps.sort_values(["delivery_month", "block", "A", "B"]).reset_index(drop=True)
    return gaps, loc, no_node


def run_pair_gaps():
    step = "pair_gaps"
    panel = load_csv("futures_panel", "futures_panel")
    nodes = load_csv("node_prices", "node_prices")
    gaps, loc, no_node = build_gaps(panel, nodes)

    n_loc = loc.groupby(["delivery_month", "block"]).size()
    expected_pairs = int((n_loc * (n_loc - 1) // 2).sum())
    pairs_ok = expected_pairs == len(gaps)
    c = gaps[(gaps["delivery_month"] == CHECK["delivery_month"]) & (gaps["block"] == CHECK["block"])
             & (gaps["A"] == CHECK["A"]) & (gaps["B"] == CHECK["B"])]
    if len(c) != 1:
        raise SystemExit(f"Sanity-check pair not found: {CHECK}")
    c = c.iloc[0]
    check_ok = all(abs(c[k] - CHECK[k]) <= CHECK_TOL for k in ["G", "futures_spread", "crr_price"])

    per = (gaps.groupby(["delivery_month", "block"])
           .agg(all=("G", "size"), liquid=("liquid", "sum")).unstack("block"))
    per = per.reindex(columns=pd.MultiIndex.from_product([["all", "liquid"], list(BLOCK_MAP)]))
    per.columns = [f"{blk}_{v}" for v, blk in per.columns]
    per = per[[f"{b}_{v}" for b in BLOCK_MAP for v in ["all", "liquid"]]].fillna(0).astype(int).reset_index()

    def stats(d):
        return pd.Series({"n": len(d), "mean": d["G"].mean(), "std": d["G"].std(), "min": d["G"].min(),
                          "p25": d["G"].quantile(.25), "median": d["G"].median(), "p75": d["G"].quantile(.75),
                          "max": d["G"].max(), "mean_abs": d["G"].abs().mean(), "share_positive": (d["G"] > 0).mean()})
    by_block = pd.concat([gaps.groupby("block").apply(stats, include_groups=False).assign(version="all"),
                          gaps[gaps["liquid"]].groupby("block").apply(stats, include_groups=False).assign(version="liquid")])
    by_block = by_block.reset_index().reindex(columns=["version", "block", "n", "mean", "std", "min", "p25", "median",
                                                         "p75", "max", "mean_abs", "share_positive"])
    by_block["n"] = by_block["n"].astype(int)
    by_block = by_block.round(2)

    extremes = gaps.reindex(gaps["G"].abs().sort_values(ascending=False).index).head(10)

    var_share = (gaps.groupby(["A", "B", "block"])
                 .agg(sd_futures_spread=("futures_spread", "std"), sd_crr=("crr_price", "std"))
                 .reset_index())

    save_csv(gaps, step, "gaps")
    save_csv(per, step, "obs_per_month_block")
    save_csv(by_block, step, "gap_stats_by_block")
    save_csv(var_share, step, "spread_variability_by_pair")

    s = Summary(step, "Gaps")
    s.line(f"{len(gaps):,} gap observations (month x block x pair), {int(gaps['liquid'].sum()):,} liquid; "
           f"{gaps[['A', 'B']].drop_duplicates().shape[0]} distinct pairs over {gaps['delivery_month'].nunique()} months.")
    s.line(f"Location-month-blocks with a futures price but no node price (dropped): {len(no_node)}.")
    s.line()
    s.heading("1. Checks")
    s.line(f"- Every pair of available locations appears once: {len(gaps):,} rows vs {expected_pairs:,} expected "
           f"({'ok' if pairs_ok else 'MISMATCH'}).")
    s.line(f"- April 2025, PeakWD, {CHECK['A']} -> {CHECK['B']}: futures spread {c['futures_spread']:.4f} "
           f"(brief ~{CHECK['futures_spread']}), CRR price {c['crr_price']:.4f} (~{CHECK['crr_price']}), "
           f"G {c['G']:.4f} (~{CHECK['G']}): {'ok' if check_ok else 'MISMATCH'}.")
    s.line(f"  F_{CHECK['A']} = {c['F_A']:.4f}, F_{CHECK['B']} = {c['F_B']:.4f}, futures date {c['futures_date']}.")
    s.heading("2. Gap observations per month and block (all vs liquid)")
    s.table(per)
    s.heading("3. Summary statistics of G by block ($/MWh)")
    s.table(by_block)
    s.heading("4. Ten largest |G| (for inspection)")
    s.table(extremes[["delivery_month", "block", "A", "B", "F_A", "F_B", "futures_spread", "crr_price", "G", "liquid"]].round(3))
    s.heading("Judgement calls")
    s.line("- Open interest > 0 is a low bar for 'liquid': it says positions exist, not that the contract traded that day "
           "(volume is zero on most futures dates; see stage 5).")
    s.write()

    if not pairs_ok or not check_ok:
        raise SystemExit("Gap check failed: stop and review.")


# =====================================================================================================================
# t-tests: pairs of nodes
# =====================================================================================================================
# H0: mean G = 0 for each pair and block; Newey-West t, Bonferroni over all pairs (all gaps, and liquid gaps only).

# HAC s.e. of the mean (Bartlett weights); the n/(n-1) factor makes it equal s/sqrt(n) with 0 lags.
def newey_west_se(x: np.ndarray, lags: int) -> float:
    n = len(x)
    e = x - x.mean()
    s = e @ e / n
    for j in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - j / (lags + 1)) * (e[j:] @ e[:-j]) / n
    return float(np.sqrt(max(s, 0.0) / (n - 1)))


def safe_t(mean, se):
    if se > 0:
        return mean / se
    return np.inf * np.sign(mean) if mean != 0 else 0.0


def test_pair(g: pd.DataFrame) -> dict:
    g = g.sort_values("delivery_month")
    x = g["G"].to_numpy(dtype=float)
    n = len(x)
    out = dict(n_months=n, first_month=int(g["delivery_month"].min()), last_month=int(g["delivery_month"].max()),
               mean_gap=x.mean(), std_gap=x.std(ddof=1) if n > 1 else np.nan,
               mean_abs_gap=np.abs(x).mean(), share_liquid=g["liquid"].mean(),
               same_sign_share=(np.sign(x) == np.sign(x.mean())).mean())
    if n < MIN_MONTHS:
        return out | dict(t_plain=np.nan, t_nw=np.nan, p_raw=np.nan, status="insufficient data")
    t_plain = safe_t(x.mean(), x.std(ddof=1) / np.sqrt(n))
    t_nw = safe_t(x.mean(), newey_west_se(x, NW_LAGS))
    p_raw = 2 * stats.t.sf(abs(t_nw), df=n - 1)
    return out | dict(t_plain=t_plain, t_nw=t_nw, p_raw=p_raw, status="tested")


def benjamini_hochberg_count(p: np.ndarray, q: float) -> int:
    p = np.sort(p)
    m = len(p)
    passed = np.flatnonzero(p <= q * np.arange(1, m + 1) / m)
    return int(passed.max() + 1) if len(passed) else 0


def run_version(gaps: pd.DataFrame, version: str) -> tuple[pd.DataFrame, dict]:
    rows = []
    for (a, b, blk), g in gaps.groupby(["A", "B", "block"]):
        rows.append(dict(version=version, A=a, B=b, block=blk) | test_pair(g))
    res = pd.DataFrame(rows)
    tested = res["status"] == "tested"
    m = int(tested.sum())
    res["p_bonf"] = np.where(tested, np.minimum(res["p_raw"] * m, 1.0), np.nan)
    res["significant"] = tested & (res["p_bonf"] < ALPHA)
    ratio = res.loc[tested, "t_nw"] / res.loc[tested, "t_plain"]
    material = (ratio - 1).abs() > NW_MATERIAL_DIFF
    p_plain = 2 * stats.t.sf(res.loc[tested, "t_plain"].abs(), df=res.loc[tested, "n_months"] - 1)
    sig_plain = np.minimum(p_plain * m, 1.0) < ALPHA
    info = dict(version=version, pairs_blocks=len(res), m=m, insufficient=int((~tested).sum()),
                bonferroni_threshold=ALPHA / m if m else np.nan,
                n_significant=int(res["significant"].sum()),
                bh_count=benjamini_hochberg_count(res.loc[tested, "p_raw"].to_numpy(), BH_Q),
                nw_material=int(material.sum()), nw_ratio_median=float(ratio.median()),
                nw_ratio_p10=float(ratio.quantile(0.1)), nw_ratio_p90=float(ratio.quantile(0.9)),
                significance_changes=int((sig_plain != res.loc[tested, "significant"]).sum()))
    cols = ["version", "A", "B", "block", "status", "n_months", "mean_gap", "std_gap", "t_plain", "t_nw", "p_raw",
            "p_bonf", "significant", "same_sign_share", "mean_abs_gap", "share_liquid", "first_month", "last_month"]
    return res[cols], info


def run_pair_tests():
    step = "pair_tests"
    gaps = load_csv("pair_gaps", "gaps")
    all_res, all_info = run_version(gaps, "all")
    liq_res, liq_info = run_version(gaps[gaps["liquid"]], "liquid")
    results = pd.concat([all_res, liq_res], ignore_index=True)
    info = pd.DataFrame([all_info, liq_info])

    save_csv(results, step, "pair_tests")
    save_csv(info, step, "test_overview")

    s = Summary(step, "t-tests per pair and block")
    s.line(f"H0: mean gap = 0. Newey-West lags = {NW_LAGS}; minimum months = {MIN_MONTHS}; "
           f"Bonferroni at {ALPHA}; Benjamini-Hochberg at {BH_Q} as a footnote.")
    s.line()
    s.heading("1. Tests run and thresholds")
    shown = info[["version", "pairs_blocks", "insufficient", "m", "bonferroni_threshold", "n_significant"]].copy()
    shown["bonferroni_threshold"] = shown["bonferroni_threshold"].map(lambda x: f"{x:.2e}")
    s.table(shown)
    for i in info.itertuples():
        s.line(f"- {i.version}: {i.n_significant} of {i.m} pass Bonferroni at 5% (raw p < {i.bonferroni_threshold:.2e}).")

    fmt = lambda d: d.assign(**{c: d[c].round(3) for c in ["mean_gap", "std_gap", "t_plain", "t_nw", "same_sign_share",
                                                             "mean_abs_gap", "share_liquid"]},
                             p_raw=d["p_raw"].map(lambda x: f"{x:.1e}"), p_bonf=d["p_bonf"].map(lambda x: f"{x:.1e}"))
    show_cols = ["A", "B", "block", "n_months", "mean_gap", "std_gap", "t_plain", "t_nw", "p_raw", "p_bonf",
                 "same_sign_share", "mean_abs_gap", "share_liquid"]
    for res, name in [(liq_res, "liquid gaps"), (all_res, "all gaps")]:
        top = res[res["status"] == "tested"].reindex(
            res.loc[res["status"] == "tested", "t_nw"].abs().sort_values(ascending=False).index).head(20)
        s.heading(f"2. Top 20 by |NW t|: {name}")
        s.table(fmt(top)[show_cols])

    s.heading("3. Newey-West vs plain t")
    for i in info.itertuples():
        s.line(f"- {i.version}: NW/plain t ratio median {i.nw_ratio_median:.2f} (10th-90th pct "
               f"{i.nw_ratio_p10:.2f}-{i.nw_ratio_p90:.2f}); differs by more than {NW_MATERIAL_DIFF:.0%} in "
               f"{i.nw_material} of {i.m} tests; Bonferroni verdict would change in {i.significance_changes} tests "
               "if the plain t were used.")

    s.heading("Footnote: Benjamini-Hochberg")
    for i in info.itertuples():
        s.line(f"- {i.version}: {i.bh_count} of {i.m} tests pass BH at q = {BH_Q}.")

    s.heading("Judgement calls")
    s.line("- Months are taken in order without gaps; when a pair is missing a month (liquid version), the NW lags "
           "link the months either side of the hole.")
    s.line("- NW uses an n/(n-1) small-sample factor so that with 0 lags it equals the plain t; without it NW t would be "
           "~2.5% larger at n = 20 for no reason.")
    s.line("- Pair tests are not independent: every pair gap is the difference of two location-level gaps "
           f"(G_AB = g_B - g_A, with g measured against {REFERENCE_NODE}), so the significant pairs come from a "
           "much smaller number of location-level effects. Bonferroni is conservative here.")
    s.write()


# =====================================================================================================================
# Figures: significant pairs (ranked table, heatmaps, gap over time)
# =====================================================================================================================
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, BLUE_100 = "#257de0", "#cce3fd"
NOT_SIG = "#d4d4d4"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#0f4a96", "#6aabf1", "#efefef", "#f08a8b", "#b52a2b"])

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def ranked_table(tests: pd.DataFrame) -> pd.DataFrame:
    sig = tests[tests["significant"]].copy()
    sig["abs_mean_gap"] = sig["mean_gap"].abs()
    sig["exceeds_hurdle"] = sig["abs_mean_gap"] > COST_HURDLE
    sig["version_order"] = sig["version"].map({"liquid": 0, "all": 1})
    sig = sig.sort_values(["version_order", "abs_mean_gap"], ascending=[True, False])
    return sig[["version", "A", "B", "block", "mean_gap", "t_nw", "t_plain", "p_raw", "p_bonf", "n_months",
                "same_sign_share", "share_liquid", "exceeds_hurdle"]].reset_index(drop=True)


def heatmap(tests_all: pd.DataFrame, tests_liq: pd.DataFrame, block: str, vmax: float, path):
    t = tests_all[tests_all["block"] == block]
    locs = sorted(set(t["A"]) | set(t["B"]))
    n = len(locs)
    pos = {l: i for i, l in enumerate(locs)}
    liq_sig = set(map(tuple, tests_liq.loc[tests_liq["significant"] & (tests_liq["block"] == block), ["A", "B"]].to_numpy()))

    fig, ax = plt.subplots(figsize=(0.42 * n + 3.2, 0.42 * n + 1.8))
    ax.grid(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_visible(False)
    norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
    for r in t.itertuples():
        i, j = pos[r.A], pos[r.B]
        color = DIVERGING(norm(r.mean_gap)) if r.significant else NOT_SIG
        ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white", linewidth=1.5))
        if r.significant:
            dark = abs(r.mean_gap) > 0.55 * vmax
            ax.text(j + 0.5, i + 0.5, f"{r.mean_gap:+.1f}", ha="center", va="center", fontsize=6.5,
                    color="white" if dark else INK)
            if (r.A, r.B) in liq_sig:
                ax.add_patch(plt.Rectangle((j + 0.06, i + 0.06), 0.88, 0.88, facecolor="none",
                                           edgecolor=INK, linewidth=1.4))
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_xticks(np.arange(n) + 0.5, locs, rotation=50, ha="left", fontsize=7.5)
    ax.set_yticks(np.arange(n) + 0.5, locs, fontsize=7.5)
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_ylabel("A (source)")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=DIVERGING)
    cb = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("Mean gap G, $/MWh", color=INK2)
    cb.outline.set_visible(False)
    ax.set_title(f"{block}: mean gap per pair, A (row) → B (column), Bonferroni-significant cells only",
                 loc="left", fontsize=11, fontweight="bold", pad=78)
    ax.text(0, n + 0.4,
            "G = futures spread (F_B − F_A) − CRR price (π_B − π_A), averaged over delivery months.\n"
            "Red: futures above the CRR (CRR cheap). Blue: futures below. Grey: not significant after Bonferroni "
            "(all-gaps test).\nBlack outline: also significant using liquid gaps only.",
            fontsize=7.5, color=INK2, ha="left", va="top")
    fig.savefig(path)
    plt.close(fig)


def gap_series(gaps: pd.DataFrame, top: pd.DataFrame, path):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey=True)
    for ax, r in zip(axes.flat, top.itertuples()):
        g = gaps[(gaps["A"] == r.A) & (gaps["B"] == r.B) & (gaps["block"] == r.block)].sort_values("delivery_month")
        if r.version == "liquid":
            g = g[g["liquid"]]
        x = pd.to_datetime(g["delivery_month"].astype(str), format="%Y%m")
        y = g["G"].to_numpy()
        n = len(y)
        se = newey_west_se(y, NW_LAGS)
        half = stats.t.ppf(0.975, n - 1) * se
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.fill_between([x.min(), x.max()], y.mean() - half, y.mean() + half, color=BLUE_100, linewidth=0)
        ax.axhline(y.mean(), color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.plot(x, y, color=BLUE, linewidth=1.6, marker="o", markersize=4,
                markeredgecolor="white", markeredgewidth=0.8)
        ax.set_title(f"{r.A} → {r.B}, {r.block}", loc="left", fontsize=9.5, fontweight="bold", pad=16)
        ax.text(0.0, 1.02, f"mean {y.mean():+.2f}, NW t {r.t_nw:.1f}, n {n}, liquid {r.share_liquid:.0%}",
                transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
    for ax in axes[:, 0]:
        ax.set_ylabel("Gap G, $/MWh")
    for ax in axes[-1, :]:
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle("Gap over time: the six significant pairs with the largest |mean gap|",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.03)
    fig.text(0.01, 0.985, "Blue line: monthly gap. Dashed line: mean. Shaded band: 95% confidence interval for the mean "
             f"(Newey-West s.e., {NW_LAGS} lags). Positive = futures spread above the CRR price.",
             fontsize=8, color=INK2, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_pair_figures():
    step = "pair_figures"
    gaps = load_csv("pair_gaps", "gaps")
    tests = load_csv("pair_tests", "pair_tests")
    tests_all = tests[tests["version"] == "all"]
    tests_liq = tests[tests["version"] == "liquid"]

    ranked = ranked_table(tests)
    save_csv(ranked, step, "significant_pairs_ranked")
    out = figures_dir()

    sig_all = tests_all[tests_all["significant"]]
    vmax = float(np.ceil(sig_all["mean_gap"].abs().max())) if len(sig_all) else 1.0
    heat_files = []
    for blk in BLOCK_MAP:
        f = out / f"stage8_heatmap_{blk.lower().replace('-', '')}.png"
        heatmap(tests_all, tests_liq, blk, vmax, f)
        heat_files.append(f.name)

    top = (sig_all.assign(abs_mean=sig_all["mean_gap"].abs()).sort_values("abs_mean", ascending=False).head(6))
    gap_series(gaps, top, out / "stage8_gap_over_time_top6.png")

    s = Summary(step, "Evidence of consistent mispricing")
    n_liq, n_all = int((ranked["version"] == "liquid").sum()), int((ranked["version"] == "all").sum())
    s.line(f"Bonferroni-significant pairs: {n_liq} (liquid gaps), {n_all} (all gaps). "
           f"Cost hurdle |mean gap| > ${COST_HURDLE:.2f}/MWh.")
    s.line()
    fmt = ranked.assign(mean_gap=ranked["mean_gap"].round(2), t_nw=ranked["t_nw"].round(2),
                        t_plain=ranked["t_plain"].round(2), p_raw=ranked["p_raw"].map(lambda x: f"{x:.1e}"),
                        p_bonf=ranked["p_bonf"].map(lambda x: f"{x:.1e}"),
                        same_sign_share=ranked["same_sign_share"].round(2), share_liquid=ranked["share_liquid"].round(2))
    s.heading("1. Ranked significant pairs: liquid gaps")
    s.table(fmt[fmt["version"] == "liquid"].drop(columns="version"))
    s.heading("1b. Ranked significant pairs: all gaps")
    s.table(fmt[fmt["version"] == "all"].drop(columns="version"))
    below = ranked[~ranked["exceeds_hurdle"]]
    s.line(f"Significant but below the ${COST_HURDLE:.2f} hurdle: {len(below)} "
           f"({', '.join(f'{r.A}-{r.B} {r.block}' for r in below.itertuples()) or 'none'}).")

    s.heading("2. Figures")
    s.line(f"Figures are in {FIGURES_DIR}.")
    s.line(f"- {', '.join(heat_files)}: one heatmap per block, row = A, column = B, colour = mean gap where the "
           "all-gaps test is Bonferroni-significant (grey otherwise), outlined if also significant on liquid gaps.")
    s.line(f"  Same colour scale (±{vmax:.0f} $/MWh) in all three so blocks can be compared; values are printed "
           "in significant cells.")
    s.line("- stage8_gap_over_time_top6.png: monthly gap for the six significant pairs with the largest |mean gap|, "
           "with the mean (dashed) and its 95% NW band.")
    s.line("  Shared y-axis so the size of the gaps can be compared across pairs.")
    s.line()
    s.line("Top 6 pairs in the time-series figure:")
    s.table(top[["A", "B", "block", "mean_gap", "t_nw", "same_sign_share", "share_liquid"]].round(2))
    s.heading("Judgement calls")
    s.line("- Heatmaps and the top-6 figure use the all-gaps tests (they cover every location); liquid-only "
           "significance is shown by the outline.")
    s.line("- Static PNGs (no hover layer); exact values are in significant_pairs_ranked.csv and stage 7's pair_tests.csv.")
    s.write()


# =====================================================================================================================
# t-tests: single nodes
# =====================================================================================================================
# Node gap g_n = (F_n - F_ref) - (pi_n - pi_ref) with ref = REFERENCE_NODE, so a pair gap is G(A->B) = g_B - g_A.
# H0: mean g_n = 0 for each node and block; Newey-West t, Bonferroni within each block.
GREY = "#bdbdbd"
PAIR_CHECK_TOL = 1e-6


def node_type(node: str) -> str:
    return "hub" if node.startswith("HB_") else "load zone" if node.startswith("LZ_") else "other"


def node_gaps(panel: pd.DataFrame, nodes: pd.DataFrame, ref: str) -> pd.DataFrame:
    panel = panel[panel["available"]]
    nodes = nodes[nodes["connected"] & nodes["price"].notna()]
    loc = panel.merge(nodes.rename(columns={"node": "location", "price": "pi"})[
        ["delivery_month", "block", "location", "pi"]], on=["delivery_month", "block", "location"], how="inner")
    ref_rows = (loc[loc["location"] == ref][["delivery_month", "block", "price", "pi"]]
                .rename(columns={"price": "F_ref", "pi": "pi_ref"}))
    g = (loc[loc["location"] != ref].merge(ref_rows, on=["delivery_month", "block"], how="inner")
         .rename(columns={"location": "node", "price": "F_n", "pi": "pi_n"}))
    g["futures_spread"] = g["F_n"] - g["F_ref"]
    g["crr_price"] = g["pi_n"] - g["pi_ref"]
    g["g"] = g["futures_spread"] - g["crr_price"]
    cols = ["delivery_month", "block", "futures_date", "node", "F_n", "F_ref", "futures_spread", "pi_n", "pi_ref",
            "crr_price", "g", "open_interest", "volume"]
    return g[cols].sort_values(["block", "node", "delivery_month"]).reset_index(drop=True)


def node_test(d: pd.DataFrame) -> dict:
    d = d.sort_values("delivery_month")
    x = d["g"].to_numpy(dtype=float)
    n = len(x)
    out = dict(n_months=n, mean_g=x.mean(), std_g=x.std(ddof=1) if n > 1 else np.nan,
               same_sign_share=(np.sign(x) == np.sign(x.mean())).mean())
    if n < MIN_MONTHS:
        return out | dict(t_plain=np.nan, t_nw=np.nan, se_nw=np.nan, p_raw=np.nan, ci95_low=np.nan, ci95_high=np.nan,
                          status="insufficient data")
    se = newey_west_se(x, NW_LAGS)
    t_nw = safe_t(x.mean(), se)
    half = stats.t.ppf(0.975, n - 1) * se
    return out | dict(t_plain=safe_t(x.mean(), x.std(ddof=1) / np.sqrt(n)), t_nw=t_nw, se_nw=se,
                      p_raw=2 * stats.t.sf(abs(t_nw), n - 1), ci95_low=x.mean() - half, ci95_high=x.mean() + half,
                      status="tested")


def auction_holders(locations: set) -> pd.DataFrame:
    parts = []
    for path in sorted(DATA_DIR.glob(CRR_GLOB)):
        df = read_month(path)
        keep = (df["HedgeType"] == HEDGE_TYPE) & (df["BidType"] == HOLDERS_BID_TYPE)
        if EXCLUDE_BID24:
            keep &= df["Bid24Hour"] == "No"
        k = df.loc[keep, ["delivery_month", "TimeOfUse", "Source", "Sink", "AccountHolder"]].copy()
        k["AccountHolder"] = k["AccountHolder"].astype(str).str.strip()
        ends = pd.concat([k.rename(columns={"Source": "node"}).drop(columns="Sink"),
                          k.rename(columns={"Sink": "node"}).drop(columns="Source")])
        ends = ends[ends["node"].isin(locations)]
        parts.append(ends.groupby(["delivery_month", "TimeOfUse", "node"])["AccountHolder"].nunique()
                     .rename("holders").reset_index())
    return pd.concat(parts, ignore_index=True).rename(columns={"TimeOfUse": "block"})


def node_gap_bars(tests: pd.DataFrame, path, ref: str):
    t = tests[tests["status"] == "tested"]
    n_max = t.groupby("block").size().max()
    fig, axes = plt.subplots(1, 3, figsize=(13, 0.32 * n_max + 2.4), sharex=True)
    for ax, blk in zip(axes, BLOCKS):
        d = t[t["block"] == blk].sort_values("mean_g")
        y = np.arange(len(d)) + (n_max - len(d))
        colors = np.where(d["significant"], BLUE, GREY)
        ax.barh(y, d["mean_g"], height=0.62, color=colors, zorder=2)
        ax.errorbar(d["mean_g"], y, xerr=[d["mean_g"] - d["ci_bonf_low"], d["ci_bonf_high"] - d["mean_g"]], fmt="none",
                    ecolor=INK2, elinewidth=1, capsize=2.5, zorder=3)
        ax.axvline(0, color=AXIS, linewidth=1, zorder=1)
        ax.set_yticks(y, d["node"], fontsize=8)
        ax.set_ylim(-0.7, n_max - 0.3)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{blk}", loc="left", fontsize=10.5, fontweight="bold", pad=18)
        ts = d["t_star"].round(2).unique()
        t_txt = f"{ts[0]:.2f}" if len(ts) == 1 else f"{ts.min():.2f}-{ts.max():.2f}"
        df_txt = "/".join(str(int(v)) for v in sorted((d["n_months"] - 1).unique()))
        ax.text(0, 1.02, f"m = {int(d['m'].iat[0])}, t* = {t_txt} (df {df_txt}); "
                f"{int(d['significant'].sum())} of {len(d)} significant",
                transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
        ax.set_xlabel("Mean node gap g, $/MWh")
    fig.legend(handles=[Patch(color=BLUE, label="Bonferroni-significant"), Patch(color=GREY, label="Not significant")],
               loc="upper right", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(1.0, 1.04))
    fig.suptitle(f"Mean node gap relative to {ref}, with Bonferroni-adjusted Newey-West intervals", x=0.01,
                 ha="left", fontsize=12, fontweight="bold", y=1.06)
    fig.text(0.01, 1.005, f"g = futures spread (F_node − F_{ref}) − CRR price (π_node − π_{ref}), averaged over "
             f"delivery months. Positive: futures price the node higher relative to {ref} than the CRR auction does.\n"
             f"Interval = mean ± t* × NW s.e., t* from the t-distribution at 1 − {ALPHA}/(2m), "
             "m = node tests in the block. Blue exactly when the interval excludes zero.",
             fontsize=8, color=INK2, ha="left", va="top")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def node_gap_series(ng: pd.DataFrame, top: pd.DataFrame, path, ref: str):
    n = len(top)
    ncols = min(n, 3)
    nrows = int(np.ceil(n / 3))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.2 * nrows + 0.6), sharex=True, sharey=True,
                             squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax, r in zip(axes.flat, top.itertuples()):
        d = ng[(ng["node"] == r.node) & (ng["block"] == r.block)].sort_values("delivery_month")
        x = pd.to_datetime(d["delivery_month"].astype(str), format="%Y%m")
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.fill_between([x.min(), x.max()], r.ci95_low, r.ci95_high, color=BLUE_100, linewidth=0)
        ax.axhline(r.mean_g, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
        ax.plot(x, d["g"], color=BLUE, linewidth=1.6, marker="o", markersize=4, markeredgecolor="white",
                markeredgewidth=0.8)
        ax.set_title(f"{ref} → {r.node}, {r.block}", loc="left", fontsize=9.5, fontweight="bold", pad=16)
        ax.text(0.0, 1.02, f"mean {r.mean_g:+.2f}, NW t {r.t_nw:.1f}, n {r.n_months}, "
                f"same sign {r.same_sign_share:.0%}", transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
    for ax in axes[:, 0]:
        ax.set_ylabel("Node gap g, $/MWh")
    for ax in axes[-1, :]:
        ax.tick_params(axis="x", rotation=45)
    fig.suptitle(f"Monthly node gap relative to {ref}: Bonferroni-significant nodes", x=0.01, ha="left",
                 fontsize=12, fontweight="bold", y=1.03)
    fig.text(0.01, 0.985, "Blue line: monthly gap. Dashed line: mean. Shaded band: 95% confidence interval for the mean "
             f"(Newey-West s.e., {NW_LAGS} lags). Positive = futures price the node higher relative to {ref} "
             "than the CRR auction.", fontsize=8, color=INK2, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_node_tests():
    step = "node_tests"
    ref = REFERENCE_NODE
    panel = load_csv("futures_panel", "futures_panel")
    nodes = load_csv("node_prices", "node_prices")
    gaps = load_csv("pair_gaps", "gaps")
    pair_tests = load_csv("pair_tests", "pair_tests")

    ng = node_gaps(panel, nodes, ref)
    with_ref = gaps[(gaps["A"] == ref) | (gaps["B"] == ref)].copy()
    with_ref["node"] = np.where(with_ref["A"] == ref, with_ref["B"], with_ref["A"])
    with_ref["g_pair"] = np.where(with_ref["A"] == ref, with_ref["G"], -with_ref["G"])
    cmp = ng.merge(with_ref[["delivery_month", "block", "node", "g_pair"]], on=["delivery_month", "block", "node"],
                   how="outer", indicator=True)
    unmatched = int((cmp["_merge"] != "both").sum())
    max_diff = float((cmp["g"] - cmp["g_pair"]).abs().max())
    check1_ok = unmatched == 0 and max_diff < 1e-9

    pt = pair_tests[(pair_tests["version"] == "all") & (pair_tests["A"] != ref) & (pair_tests["B"] != ref)]
    picks = (pt.assign(abs_mean=pt["mean_gap"].abs()).sort_values("abs_mean", ascending=False)
             .groupby("block", sort=False).head(1))
    node_means = ng.groupby(["block", "node"])["g"].mean()
    pair_rows = []
    for r in picks.itertuples():
        pg = gaps[(gaps["A"] == r.A) & (gaps["B"] == r.B) & (gaps["block"] == r.block)]["G"].mean()
        nd = node_means[(r.block, r.B)] - node_means[(r.block, r.A)]
        pair_rows.append(dict(block=r.block, A=r.A, B=r.B, mean_pair_gap=pg, mean_g_B_minus_mean_g_A=nd,
                              abs_diff=abs(pg - nd)))
    pair_check = pd.DataFrame(pair_rows)
    check2_ok = bool((pair_check["abs_diff"] < PAIR_CHECK_TOL).all())
    if not (check1_ok and check2_ok):
        raise SystemExit("Node gaps do not reproduce the pair gaps: stop and review.")

    rows = [dict(block=b, node=n) | node_test(d) for (b, n), d in ng.groupby(["block", "node"])]
    tests = pd.DataFrame(rows)
    tested = tests["status"] == "tested"
    if NODE_BONFERRONI_SCOPE == "block":
        tests["m"] = tested.groupby(tests["block"]).transform("sum").astype(int)
    else:
        tests["m"] = int(tested.sum())
    tests["p_bonf"] = np.where(tested, np.minimum(tests["p_raw"] * tests["m"], 1.0), np.nan)
    tests["significant"] = tested & (tests["p_bonf"] < ALPHA)
    # Bonferroni interval mean +/- t* x NW s.e.: it excludes 0 exactly when the Bonferroni p < ALPHA
    tests["t_star"] = np.where(tested, stats.t.ppf(1 - ALPHA / (2 * tests["m"]), tests["n_months"] - 1), np.nan)
    tests["ci_bonf_low"] = tests["mean_g"] - tests["t_star"] * tests["se_nw"]
    tests["ci_bonf_high"] = tests["mean_g"] + tests["t_star"] * tests["se_nw"]
    excludes_zero = (tests["ci_bonf_low"] > 0) | (tests["ci_bonf_high"] < 0)
    if not (excludes_zero == tests["significant"]).all():
        raise SystemExit("Bonferroni intervals and significance flags disagree: stop and review.")
    tests["type"] = tests["node"].map(node_type)
    tests["block"] = pd.Categorical(tests["block"], BLOCKS, ordered=True)
    tests = (tests.assign(abs_mean=tests["mean_g"].abs()).sort_values(["block", "abs_mean"], ascending=[True, False])
             .drop(columns="abs_mean").reset_index(drop=True))
    tests["block"] = tests["block"].astype(str)

    holders = auction_holders(set(ng["node"]))
    ng = ng.merge(holders, on=["delivery_month", "block", "node"], how="left")
    no_holders = ng[ng["holders"].isna() | (ng["holders"] <= 0)]
    if len(no_holders):
        raise SystemExit(f"{len(no_holders)} node-months have no {HOLDERS_BID_TYPE} auction holders, "
                         "so log(H) is undefined: stop and review.\n"
                         + no_holders[["delivery_month", "block", "node"]].head(20).to_string())
    if ng["open_interest"].isna().any():
        raise SystemExit("Some node-months have no open interest: stop and review.")
    chars = (ng.groupby(["block", "node"])
             .agg(mean_open_interest=("open_interest", "mean"),
                  share_months_oi_positive=("open_interest", lambda x: (x > 0).mean()),
                  mean_holders=("holders", "mean"))
             .reset_index())
    chars = tests[["block", "node", "mean_g", "significant", "type"]].merge(chars, on=["block", "node"])

    save_csv(ng, step, "node_gaps")
    save_csv(tests, step, "node_tests")
    save_csv(chars, step, "node_characteristics")
    save_csv(pair_check, step, "pair_decomposition_check")
    fig_dir = figures_dir()
    node_gap_bars(tests, fig_dir / "node_gaps.png", ref)
    sig_tests = tests[tests["significant"]].assign(abs_mean=lambda d: d["mean_g"].abs()).sort_values(
        "abs_mean", ascending=False)
    top = sig_tests.head(MAX_TIMESERIES_PANELS)
    if len(top):
        node_gap_series(ng, top, fig_dir / "node_gap_timeseries.png", ref)

    s = Summary(step, "Node-level analysis")
    s.line(f"Node gap g_n = (F_n - F_{ref}) - (pi_n - pi_{ref}) = gap on the pair {ref} -> n. "
           f"Outputs in {out_dir(step)}.")
    s.line()
    s.heading("1. Step 1 checks")
    s.line(f"- {len(ng):,} node gaps ({ng['node'].nunique()} nodes, {ng['delivery_month'].nunique()} months, "
           f"3 blocks); matched one-to-one with the stage 6 pairs that include {ref}: "
           f"{'ok' if unmatched == 0 else f'{unmatched} unmatched'}; max |g - stage 6| = {max_diff:.1e}.")
    s.line(f"- Pair = difference of node gaps, for the largest non-{ref} pair in each block "
           f"(tolerance {PAIR_CHECK_TOL}): {'ok' if check2_ok else 'FAIL'}.")
    s.table(pair_check.assign(abs_diff=pair_check["abs_diff"].map(lambda x: f"{x:.1e}")).round(6))

    s.heading("2. Node t-tests (sorted by |mean g| within block)")
    s.line(f"Bonferroni scope: {'per block (m = node tests in that block)' if NODE_BONFERRONI_SCOPE == 'block' else 'all blocks together'}.")
    cnt = (tests.groupby("block", sort=False)
           .agg(m=("m", "first"), t_star=("t_star", "first"), significant=("significant", "sum"))
           .reindex(BLOCKS).reset_index())
    cnt["raw_p_threshold"] = (ALPHA / cnt["m"]).map(lambda x: f"{x:.2e}")
    s.table(cnt.round(3))
    s.line("t* = critical |NW t| (n - 1 = 24 df); a node is significant exactly when its Bonferroni interval "
           "mean ± t* x NW s.e. excludes zero.")
    show = tests.copy()
    show["p_raw"] = show["p_raw"].map(lambda x: f"{x:.1e}")
    show["p_bonf"] = show["p_bonf"].map(lambda x: f"{x:.1e}")
    for blk in BLOCKS:
        s.line(f"{blk}:")
        s.table(show[show["block"] == blk][["node", "type", "n_months", "mean_g", "std_g", "t_plain", "t_nw", "p_raw",
                                            "p_bonf", "significant", "same_sign_share"]].round(3))

    s.heading("3. Node characteristics (sorted by |mean g| within block)")
    s.line("mean_open_interest: futures open interest on the futures date (contracts); mean_holders: distinct "
           f"account holders on awarded {HOLDERS_BID_TYPE} obligations with the node as source or sink.")
    for blk in BLOCKS:
        s.line(f"{blk}:")
        s.table(chars[chars["block"] == blk].drop(columns="block").round(2))

    s.heading("4. Plain-English summary")
    for blk in BLOCKS:
        d = tests[(tests["block"] == blk) & tests["significant"]]
        if len(d):
            names = ", ".join(f"{r.node} ({r.mean_g:+.2f})" for r in d.itertuples())
            types = d["type"].value_counts()
            s.line(f"- {blk}: significant nodes {names}; types: "
                   + ", ".join(f"{k} {v}" for k, v in types.items()) + ".")
        else:
            s.line(f"- {blk}: no node is significant.")

    s.heading("Figures")
    s.line("- node_gaps.png: mean g per node with Bonferroni-adjusted NW intervals (per block m and t* in each panel "
           "subtitle); a bar is blue exactly when its interval excludes zero.")
    s.line(f"- node_gap_timeseries.png: monthly g for the {len(top)} significant node-blocks with the largest |mean g|"
           + (f" ({len(sig_tests) - len(top)} more significant ones not shown)" if len(sig_tests) > len(top) else "")
           + ".")

    s.heading("Judgement calls")
    if NODE_BONFERRONI_SCOPE == "block":
        s.line("- Bonferroni m = number of node tests in the same block ("
               + ", ".join(f"{int(r.m)} {r.block}" for r in cnt.itertuples())
               + "): each block is treated as its own family of tests.")
    else:
        s.line(f"- Bonferroni m = all {int(tests['m'].iat[0])} node-block tests together.")
    s.line(f"- Open interest is the node's own futures open interest on the futures date, not the minimum with {ref}.")
    s.line("- The pair-check pairs are the non-reference pairs with the largest |mean gap| in each block.")
    s.write()


# =====================================================================================================================
# Regressions: node gaps on auction and futures factors
# =====================================================================================================================
# Per block: g on log(H), log(1 + OI) and log(MWh per award), node fixed effects, SE clustered by delivery month.
# Model A: all nodes. Model B: Bonferroni-significant nodes. Then the decomposition of the mean squared gap and
# a robustness check with OI averaged over OI_AVG_TRADING_DAYS.
MWH = "log(MWh per award)"
TERMS = {"log(H)": "log_H", "log(1+OI)": "log1p_OI", MWH: "log_mwh_award"}
TEX_LABELS = {"log(H)": r"$\log H$", "log(1+OI)": r"$\log(1+\mathrm{OI})$",
              MWH: r"$\log(\mathrm{MWh\ per\ award})$"}
MODELS = {"A": "all nodes", "B": "Bonferroni-significant nodes"}
VAR_TOL = 1e-12


def nerc_holidays(year: int) -> set:
    def nth_weekday(month, weekday, n):
        days = [date(year, month, d) for d in range(1, calendar.monthrange(year, month)[1] + 1)
                if date(year, month, d).weekday() == weekday]
        return days[n]
    fixed = [date(year, 1, 1), date(year, 7, 4), date(year, 12, 25)]
    fixed = [d + timedelta(days=1) if d.weekday() == 6 else d for d in fixed]
    return set(fixed) | {nth_weekday(5, 0, -1), nth_weekday(9, 0, 0), nth_weekday(11, 3, 3)}


def calendar_count(month: int) -> dict:
    y, m = divmod(month, 100)
    days = [date(y, m, d) for d in range(1, calendar.monthrange(y, m)[1] + 1)]
    hol = nerc_holidays(y)
    weekdays = sum(d.weekday() < 5 for d in days)
    weekday_hol = sum(d.weekday() < 5 and d in hol for d in days)
    dst = -1 if m == 3 else 1 if m == 11 else 0
    return dict(weekday_holidays=weekday_hol, dst_hour_change=dst,
                hours={"PeakWD": 16 * (weekdays - weekday_hol), "PeakWE": 16 * (len(days) - weekdays + weekday_hol),
                       "Off-peak": 8 * len(days)})


def hours_check(fut: pd.DataFrame, months: list) -> pd.DataFrame:
    f = fut[fut["delivery_month"].isin(months) & fut["block"].isin(FUT_TO_TOU)]
    lots = f.groupby(["delivery_month", "block"])["lot_size"].agg(lot_size_values="nunique", lot_size="first")
    lots = lots.reset_index()
    lots["block"] = lots["block"].map(FUT_TO_TOU)
    rows = []
    for r in lots.itertuples():
        c = calendar_count(r.delivery_month)
        cal = c["hours"][r.block]
        diff = int(r.lot_size - cal)
        dst = c["dst_hour_change"] if r.block == "Off-peak" else 0
        rows.append(dict(delivery_month=r.delivery_month, block=r.block, lot_size=int(r.lot_size),
                         lot_size_values=int(r.lot_size_values), calendar_hours=cal,
                         weekday_nerc_holidays=c["weekday_holidays"], diff=diff,
                         explained_by_dst=diff != 0 and diff == dst))
    out = pd.DataFrame(rows)
    out["block"] = pd.Categorical(out["block"], BLOCKS, ordered=True)
    return out.sort_values(["delivery_month", "block"]).reset_index(drop=True)


def auction_factors(nodes: set, hours: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    months = {m for m, _ in hours}
    parts, dates, files = [], [], []
    for path in sorted(DATA_DIR.glob(CRR_GLOB)):
        df = read_month(path)
        month = int(df["delivery_month"].iat[0])
        files.append(dict(delivery_month=month, file=path.name))
        if month not in months:
            continue
        keep = (df["HedgeType"] == HEDGE_TYPE) & (df["BidType"] == HOLDERS_BID_TYPE)
        if EXCLUDE_BID24:
            keep &= df["Bid24Hour"] == "No"
        k = df.loc[keep, ["TimeOfUse", "Source", "Sink", "AccountHolder", "MW", "StartDate", "EndDate"]].copy()
        k["AccountHolder"] = k["AccountHolder"].astype(str).str.strip()
        k["award"] = np.arange(len(k))
        k["hours"] = [hours[(month, b)] for b in k["TimeOfUse"]]
        k["mwh"] = k["MW"] * k["hours"]
        start = pd.to_datetime(k["StartDate"], format="%m/%d/%Y")
        end = pd.to_datetime(k["EndDate"], format="%m/%d/%Y")
        first = pd.Timestamp(month // 100, month % 100, 1)
        last = first + pd.offsets.MonthEnd(0)
        for blk, d in k.groupby("TimeOfUse"):
            dates.append(dict(delivery_month=month, block=blk, awards=len(d),
                              start_dates=start[d.index].nunique(), end_dates=end[d.index].nunique(),
                              covers_whole_month=bool((start[d.index] == first).all() and (end[d.index] == last).all()),
                              distinct_hours=d["hours"].nunique()))
        ends = pd.concat([k.assign(node=k["Source"]), k.assign(node=k["Sink"])])
        ends = ends[ends["node"].isin(nodes)].drop_duplicates(["award", "node"])
        agg = (ends.groupby(["TimeOfUse", "node"])
               .agg(holders=("AccountHolder", "nunique"), awards=("award", "size"), total_mwh=("mwh", "sum"),
                    distinct_hours=("hours", "nunique"))
               .reset_index().rename(columns={"TimeOfUse": "block"}))
        parts.append(agg.assign(delivery_month=month))
    return (pd.concat(parts, ignore_index=True), pd.DataFrame(dates), pd.DataFrame(files))


def open_interest(fut: pd.DataFrame, rows: pd.DataFrame, n_days: int) -> pd.DataFrame:
    days = np.sort(fut["settlement_date"].unique())
    windows = []
    for m, fd in rows[["delivery_month", "futures_date"]].drop_duplicates().itertuples(index=False):
        w = days[days <= np.datetime64(fd)][-n_days:]
        windows.append(pd.DataFrame({"delivery_month": m, "futures_date": fd, "settlement_date": w,
                                     "window_days": len(w)}))
    windows = pd.concat(windows, ignore_index=True)
    f = fut[(fut["type"] == SETTLEMENT_TYPE) & fut["block"].isin(FUT_TO_TOU)
            & fut["location"].isin(rows["node"].unique())]
    f = f.assign(block=f["block"].map(FUT_TO_TOU)).rename(columns={"location": "node"})
    x = windows.merge(f[["delivery_month", "settlement_date", "block", "node", "open_interest"]],
                      on=["delivery_month", "settlement_date"], how="inner")
    keys = ["delivery_month", "futures_date", "block", "node"]
    avg = (x.groupby(keys).agg(oi_avg=("open_interest", "mean"), oi_avg_days=("open_interest", "size"),
                                window_days=("window_days", "first"),
                                window_start=("settlement_date", "min")).reset_index())
    on_date = (x[x["settlement_date"] == x["futures_date"]][keys + ["open_interest"]]
               .rename(columns={"open_interest": "oi"}))
    return avg.merge(on_date, on=keys, how="outer")


# Within (demeaned) OLS, SE clustered by `cluster`, scaled by G/(G-1) x (N-1)/(N-K-F); p from t with G-1 df.
def fe_cluster(y: np.ndarray, X: np.ndarray, entity: np.ndarray, cluster: np.ndarray) -> dict:
    yd = y - pd.Series(y).groupby(entity).transform("mean").to_numpy()
    Xd = X - pd.DataFrame(X).groupby(entity).transform("mean").to_numpy()
    n, k = Xd.shape
    f = len(np.unique(entity))
    codes, uniq = pd.factorize(pd.Series(cluster))
    g = len(uniq)
    bread = np.linalg.inv(Xd.T @ Xd)
    beta = bread @ Xd.T @ yd
    e = yd - Xd @ beta
    sums = np.zeros((g, k))
    np.add.at(sums, codes, Xd * e[:, None])
    cov = g / (g - 1) * (n - 1) / (n - k - f) * bread @ (sums.T @ sums) @ bread
    se = np.sqrt(np.diag(cov))
    t = beta / se
    return dict(beta=beta, se=se, t=t, p=2 * stats.t.sf(np.abs(t), g - 1), rows=n, nodes=f, clusters=g,
                within_r2=1 - (e @ e) / (yd @ yd))


def stars(p: float) -> str:
    return "**" if p < 0.01 else "*" if p < 0.05 else ""


def demean(d: pd.DataFrame, col: str) -> pd.Series:
    return d[col] - d.groupby("node")[col].transform("mean")


def within_corr(d: pd.DataFrame) -> float:
    a, b = demean(d, "log_H"), demean(d, "log_mwh_award")
    if a.std() < VAR_TOL or b.std() < VAR_TOL:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def variation(d: pd.DataFrame, model: str, blk: str) -> list:
    return [dict(model=model, block=blk, regressor=t, nodes=d["node"].nunique(),
                 nodes_with_variation=int((d.groupby("node")[c].std(ddof=0) > VAR_TOL).sum()))
            for t, c in TERMS.items()]


def fit(d: pd.DataFrame, terms: list, oi_col: str) -> tuple[dict, pd.DataFrame]:
    cols = [oi_col if t == "log(1+OI)" else TERMS[t] for t in terms]
    no_var = [t for t, c in zip(terms, cols) if demean(d, c).std(ddof=0) < VAR_TOL]
    if no_var:
        raise SystemExit(f"{', '.join(no_var)} has no within-node variation in this sample, so its coefficient is "
                         "not identified: stop and review.")
    X = d[cols].to_numpy(dtype=float)
    y = d["g"].to_numpy(dtype=float)
    r = fe_cluster(y, X, d["node"].to_numpy(), d["delivery_month"].to_numpy())
    b = r["beta"]
    node_mean_g = d.groupby("node")["g"].transform("mean").to_numpy()
    node_mean_X = d.groupby("node")[cols].transform("mean").to_numpy()
    parts = pd.DataFrame({"node": d["node"].to_numpy(), "g": y,
                          "alpha": node_mean_g - node_mean_X @ b,
                          "node_mean_g": node_mean_g,
                          "factors": (X - node_mean_X) @ b})
    parts["resid"] = y - parts["alpha"] - X @ b
    return r, parts


def run_models(panel: pd.DataFrame, oi_col: str, keep_mwh: dict) -> tuple[pd.DataFrame, dict]:
    rows, pieces = [], {}
    for model in MODELS:
        for blk in BLOCKS:
            d = panel[(panel["block"] == blk) & ((model == "A") | panel["significant"])]
            terms = [t for t in TERMS if t != MWH or keep_mwh[(model, blk)]]
            r, parts = fit(d, terms, oi_col)
            pieces[(model, blk)] = parts
            for i, t in enumerate(terms):
                rows.append(dict(model=model, block=blk, term=t, coef=r["beta"][i], se_cluster=r["se"][i],
                                 t=r["t"][i], p=r["p"][i], rows=r["rows"], nodes=r["nodes"], clusters=r["clusters"],
                                 within_r2=r["within_r2"]))
    res = pd.DataFrame(rows)
    # Bonferroni within each model: m = number of factor coefficients over the three blocks
    res["m_bonf"] = res.groupby("model")["term"].transform("size")
    res["p_bonf"] = np.minimum(res["p"] * res["m_bonf"], 1.0)
    cols = ["model", "block", "term", "coef", "se_cluster", "t", "p", "m_bonf", "p_bonf"]
    return res[cols + [c for c in res.columns if c not in cols]], pieces


DECOMP = {"common": "Common level", "between": "Between-node", "factors": "Factors", "residual": "Residual"}


# (1/N) sum g^2 = common level + between-node + factors + residual; every cross term is zero.
def decomposition(parts: pd.DataFrame) -> dict:
    g = parts["g"]
    grand = g.mean()
    months = parts.groupby("node").size()
    out = dict(rows=len(parts), nodes=parts["node"].nunique(), balanced=bool(months.nunique() == 1),
               grand_mean=grand, mean_sq_g=(g ** 2).mean(),
               common=grand ** 2,
               between=((parts["node_mean_g"] - grand) ** 2).mean(),
               factors=(parts["factors"] ** 2).mean(),
               residual=(parts["resid"] ** 2).mean())
    for k in DECOMP:
        out[f"{k}_share"] = out[k] / out["mean_sq_g"]
    out["sum_share"] = sum(out[f"{k}_share"] for k in DECOMP)
    out["sum_minus_100pct"] = out["sum_share"] - 1
    return out


def cell(r) -> tuple[str, str]:
    if r is None:
        return "", ""
    st = stars(r["p"])
    return f"${r['coef']:.3f}" + (f"^{{{st}}}" if st else "") + "$", f"$({r['se_cluster']:.3f})$"


def tex_escape(text: str) -> str:
    return text.replace("_", "\\_").replace("%", "\\%")


def regression_notes(var_tbl: pd.DataFrame, factor_stats: pd.DataFrame, panel: pd.DataFrame,
                     res: pd.DataFrame) -> str:
    b = panel[panel["significant"]]
    oi_nodes = {blk: sorted(d.loc[d.groupby("node")["oi"].transform("std").fillna(0) > VAR_TOL, "node"].unique())
                for blk, d in b.groupby("block")}
    counts = var_tbl[(var_tbl["model"] == "B") & (var_tbl["regressor"] == "log(1+OI)")].set_index("block")
    assert all(len(oi_nodes.get(blk, [])) == counts.loc[blk, "nodes_with_variation"] for blk in BLOCKS)
    listing = "; ".join(f"{blk}: {', '.join(oi_nodes.get(blk, [])) or 'none'}" for blk in BLOCKS)
    if all(len(oi_nodes.get(blk, [])) == 1 for blk in BLOCKS):
        n1 = (f"(i) In Panel B, $\\log(1+\\mathrm{{OI}})$ varies at only one node per block ({listing}), "
              "so that coefficient is identified from a single node.")
    else:
        n1 = (f"(i) In Panel B, $\\log(1+\\mathrm{{OI}})$ varies only at these nodes ({listing}), "
              "so that coefficient is identified from them alone.")
    zero = factor_stats[(factor_stats["sample"] == "A") & (factor_stats["factor"] == "OI (lots)")].set_index("block")
    shares = [f"{100 * zero.loc[blk, 'share_zero']:.0f}%" for blk in BLOCKS]
    n2 = (f"(ii) OI is zero in {', '.join(shares[:-1])} and {shares[-1]} of Panel A rows "
          f"({', '.join(BLOCKS)}).")
    clusters = sorted(res["clusters"].astype(int).unique())
    n3 = ("(iii) Node fixed effects; standard errors clustered by delivery month "
          f"({' / '.join(str(c) for c in clusters)} clusters) in parentheses. $^{{*}}$ $p<0.05$, $^{{**}}$ $p<0.01$.")
    return tex_escape("Notes: " + " ".join([n1, n2, n3]))


def latex_regressions(res: pd.DataFrame, notes: str = "") -> str:
    ncol = len(BLOCKS)
    lines = [
        "% Generated by analysis.py (stage 9c). Needs \\usepackage{booktabs}.",
        f"% Dependent variable: node gap g (signed, $/MWh) relative to {REFERENCE_NODE}; "
        "one row per node x delivery month.",
        "% Node fixed effects; standard errors clustered by delivery month in parentheses.",
        "% * p<0.05, ** p<0.01 (t-distribution, clusters - 1 degrees of freedom).",
        f"% Empty cell: log(MWh per award) dropped because |within-node corr with log H| >= "
        f"{FACTOR_MAX_WITHIN_CORR}.",
        "\\begin{tabular}{l" + "c" * ncol + "}",
        "\\toprule",
        " & " + " & ".join(BLOCKS) + " \\\\",
    ]
    for model, title in [("A", "Panel A: all nodes"), ("B", "Panel B: Bonferroni-significant nodes")]:
        lines += ["\\midrule", f"\\multicolumn{{{ncol + 1}}}{{l}}{{\\textit{{{title}}}}} \\\\", "\\addlinespace"]
        m = res[res["model"] == model]
        for t in TERMS:
            coef, se = zip(*[cell(next(iter(m[(m["block"] == b) & (m["term"] == t)].to_dict("records")), None))
                             for b in BLOCKS])
            lines.append(f"{TEX_LABELS[t]} & " + " & ".join(coef) + " \\\\")
            lines.append(" & " + " & ".join(se) + " \\\\")
        fit_rows = {b: m[m["block"] == b].iloc[0] for b in BLOCKS}
        lines += ["\\addlinespace",
                  "Observations & " + " & ".join(str(int(fit_rows[b]["rows"])) for b in BLOCKS) + " \\\\",
                  "Nodes & " + " & ".join(str(int(fit_rows[b]["nodes"])) for b in BLOCKS) + " \\\\",
                  "Clusters & " + " & ".join(str(int(fit_rows[b]["clusters"])) for b in BLOCKS) + " \\\\",
                  "Within $R^2$ & " + " & ".join(f"{fit_rows[b]['within_r2']:.3f}" for b in BLOCKS) + " \\\\"]
    lines.append("\\bottomrule")
    if notes:
        wrapped = textwrap.wrap(notes, 62, break_long_words=False, break_on_hyphens=False)
        lines += [f"\\multicolumn{{{ncol + 1}}}{{l}}{{\\footnotesize {w}}} \\\\" for w in wrapped]
    lines.append("\\end{tabular}")
    return "\n".join(lines) + "\n"


def latex_decomposition(dec: pd.DataFrame) -> str:
    d = dec[dec["model"] == "B"].set_index("block")
    lines = [
        "% Generated by analysis.py (stage 9c). Needs \\usepackage{booktabs}.",
        "% Model B (Bonferroni-significant nodes): shares (%) of the mean squared node gap (1/N) sum g^2.",
        "% Common level: (grand mean of g)^2; between-node: (node mean g - grand mean)^2; factors: fitted factor part",
        "% demeaned by node, squared; residual: e^2; each averaged over the node-month rows of the block.",
        "\\begin{tabular}{l" + "c" * len(BLOCKS) + "}",
        "\\toprule",
        " & " + " & ".join(BLOCKS) + " \\\\",
        "\\midrule",
    ]
    for k, label in DECOMP.items():
        lines.append(f"{label} & " + " & ".join(f"{100 * d.loc[b, k + '_share']:.1f}" for b in BLOCKS) + " \\\\")
    lines += ["\\midrule", "Total & " + " & ".join(f"{100 * d.loc[b, 'sum_share']:.1f}" for b in BLOCKS) + " \\\\",
              "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def readable(res: pd.DataFrame, model: str) -> pd.DataFrame:
    m = res[res["model"] == model]
    out = {}
    for b in BLOCKS:
        d = m[m["block"] == b].set_index("term")
        col = []
        for t in TERMS:
            if t in d.index:
                r = d.loc[t]
                col += [f"{r['coef']:.3f} ({r['se_cluster']:.3f}){stars(r['p'])}", f"p {r['p']:.3f}",
                        f"Bonf. p {r['p_bonf']:.3f}"]
            else:
                col += ["dropped", "", ""]
        r = d.iloc[0]
        col += [str(int(r["rows"])), str(int(r["nodes"])), str(int(r["clusters"])), f"{r['within_r2']:.3f}"]
        out[b] = col
    index = [x for t in TERMS for x in (t, "", "")] + ["Observations", "Nodes", "Clusters", "Within R2"]
    return pd.DataFrame(out, index=index).reset_index().rename(columns={"index": "term"})


def run_regressions():
    step = "regressions"
    ref = REFERENCE_NODE
    ng = load_csv("node_tests", "node_gaps", parse_dates=["futures_date"])
    tests = load_csv("node_tests", "node_tests")
    fut = pd.read_csv(saved_file("clean_futures", "futures_clean.csv.gz"), parse_dates=["settlement_date"])

    keys = ["node", "delivery_month", "block"]
    panel = ng[["delivery_month", "block", "futures_date", "node", "g", "open_interest", "holders"]].copy()
    dups = int(panel.duplicated(keys).sum())
    dates_per_month = panel.groupby("delivery_month")["futures_date"].nunique()
    if dups or ref in set(panel["node"]) or dates_per_month.max() != 1:
        raise SystemExit(f"Row check failed ({dups} duplicate node-month-block rows, reference included: "
                         f"{ref in set(panel['node'])}, futures dates per month: {dates_per_month.max()}): "
                         "stop and review.")
    if NODE_BONFERRONI_SCOPE != "block":
        raise SystemExit("Node tests are not per-block Bonferroni (NODE_BONFERRONI_SCOPE): stop.")
    sig = tests.set_index(["block", "node"])["significant"].astype(bool)
    panel["significant"] = [bool(sig[(b, n)]) for b, n in zip(panel["block"], panel["node"])]
    row_counts = (panel.groupby("block")
                  .agg(rows=("g", "size"), nodes=("node", "nunique"), months=("delivery_month", "nunique"),
                       significant_nodes=("node", lambda x: x[panel.loc[x.index, "significant"]].nunique()),
                       significant_rows=("significant", "sum"))
                  .reindex(BLOCKS).reset_index())
    row_counts["duplicate_rows"] = 0

    months = sorted(panel["delivery_month"].unique())
    hrs = hours_check(fut, months)
    if (hrs["lot_size_values"] > 1).any():
        raise SystemExit("Lot Size differs across locations or types within a month and block: stop and review.\n"
                         + hrs[hrs["lot_size_values"] > 1].to_string())
    hours = {(r.delivery_month, r.block): r.lot_size for r in hrs.itertuples()}
    fac, crr_dates, files = auction_factors(set(panel["node"]), hours)
    file_count = files.groupby("delivery_month").size()
    if (file_count.reindex(months).fillna(0) != 1).any():
        raise SystemExit("Not exactly one auction file per delivery month: stop and review.")
    same_hours = bool(crr_dates["covers_whole_month"].all() and (crr_dates["distinct_hours"] == 1).all()
                      and (fac["distinct_hours"] == 1).all())
    if not same_hours:
        raise SystemExit("Some CRRs in a sum do not cover the whole month (different hours): stop and review.\n"
                         + crr_dates[~crr_dates["covers_whole_month"]].to_string())
    panel = panel.merge(fac.drop(columns="distinct_hours"), on=["delivery_month", "block", "node"], how="left",
                        suffixes=("_node_tests", ""))
    if panel["holders"].isna().any():
        raise SystemExit(f"{int(panel['holders'].isna().sum())} node-months have no auction awards, so log(H) and "
                         "log(MWh per award) are undefined: stop and review.")
    h_diff = int((panel["holders"] != panel["holders_node_tests"]).sum())
    if h_diff:
        raise SystemExit(f"H differs from the node-test holder count in {h_diff} rows: stop and review.")
    panel["hours"] = [hours[(m, b)] for m, b in zip(panel["delivery_month"], panel["block"])]
    panel["mwh_per_award"] = panel["total_mwh"] / panel["awards"]

    oi = open_interest(fut, panel, OI_AVG_TRADING_DAYS)
    panel = panel.merge(oi, on=["delivery_month", "futures_date", "block", "node"], how="left")
    if panel["oi"].isna().any():
        raise SystemExit("Some node-months have no futures row on the futures date: stop and review.")
    oi_diff = float((panel["oi"] - panel["open_interest"]).abs().max())
    if oi_diff > 0:
        raise SystemExit(f"OI on the futures date differs from the futures-panel open interest (max {oi_diff}): stop.")
    short = panel[panel["oi_avg_days"] < OI_AVG_TRADING_DAYS]
    panel = panel.drop(columns=["open_interest", "holders_node_tests"])
    panel["log_H"] = np.log(panel["holders"])
    panel["log1p_OI"] = np.log1p(panel["oi"])
    panel["log_mwh_award"] = np.log(panel["mwh_per_award"])
    panel["log1p_OI_avg"] = np.log1p(panel["oi_avg"])
    panel = panel[["delivery_month", "block", "futures_date", "node", "significant", "g", "holders", "awards",
                   "hours", "total_mwh", "mwh_per_award", "oi", "oi_avg", "oi_avg_days", "window_start",
                   "log_H", "log1p_OI", "log_mwh_award", "log1p_OI_avg"]]
    panel["block"] = pd.Categorical(panel["block"], BLOCKS, ordered=True)
    panel = panel.sort_values(["block", "node", "delivery_month"]).reset_index(drop=True)
    panel["block"] = panel["block"].astype(str)

    stat_rows = []
    for model, label in MODELS.items():
        for blk in BLOCKS:
            d = panel[(panel["block"] == blk) & ((model == "A") | panel["significant"])]
            for name, col in [("H", "holders"), ("OI (lots)", "oi"), ("MWh per award", "mwh_per_award"),
                              ("awards", "awards"), ("total MWh", "total_mwh")]:
                stat_rows.append(dict(sample=model, block=blk, factor=name, min=d[col].min(),
                                      median=d[col].median(), max=d[col].max(),
                                      share_zero=(d[col] == 0).mean()))
    factor_stats = pd.DataFrame(stat_rows)

    coll, var_rows, keep_mwh = [], [], {}
    for model in MODELS:
        for blk in BLOCKS:
            d = panel[(panel["block"] == blk) & ((model == "A") | panel["significant"])]
            r = within_corr(d)
            keep_mwh[(model, blk)] = bool(np.isfinite(r) and abs(r) < FACTOR_MAX_WITHIN_CORR)
            coll.append(dict(model=model, block=blk, rows=len(d), nodes=d["node"].nunique(),
                             within_corr_logH_logMWh=r, mwh_per_award_kept=keep_mwh[(model, blk)]))
            var_rows += variation(d, model, blk)
    coll = pd.DataFrame(coll)
    var_tbl = pd.DataFrame(var_rows)

    res, pieces = run_models(panel, "log1p_OI", keep_mwh)

    dec = pd.DataFrame([dict(model=m, block=b) | decomposition(pieces[(m, b)]) for m in ["B", "A"] for b in BLOCKS])
    sum_check = float(dec["sum_minus_100pct"].abs().max())
    if sum_check > 1e-9:
        raise SystemExit("The four parts of the mean squared gap do not add to 100% (max |sum - 100%| = "
                         f"{sum_check:.1e}): stop and review.\n" + dec.to_string())
    fe_rows = []
    for blk in BLOCKS:
        p = pieces[("B", blk)]
        for node, d in p.groupby("node"):
            fe_rows.append(dict(block=blk, node=node, months=len(d), mean_g=d["g"].mean(), fitted_fe=d["alpha"].iat[0],
                                mean_factor_part=d["g"].mean() - d["alpha"].iat[0]))
    fe = pd.DataFrame(fe_rows)

    rob, _ = run_models(panel, "log1p_OI_avg", keep_mwh)
    cmp = res.merge(rob[["model", "block", "term", "coef", "se_cluster", "p"]], on=["model", "block", "term"],
                    suffixes=("", "_oi_avg"))
    cmp["sign_change"] = np.sign(cmp["coef"]) != np.sign(cmp["coef_oi_avg"])
    cmp["sig5_change"] = (cmp["p"] < ALPHA) != (cmp["p_oi_avg"] < ALPHA)
    cmp = cmp[["model", "block", "term", "coef", "se_cluster", "p", "coef_oi_avg", "se_cluster_oi_avg", "p_oi_avg",
               "sign_change", "sig5_change"]]

    save_csv(panel, step, "factor_panel")
    save_csv(row_counts, step, "row_checks")
    save_csv(hrs, step, "hours_check")
    save_csv(crr_dates, step, "crr_dates_check")
    save_csv(factor_stats, step, "factor_summary")
    save_csv(coll, step, "collinearity")
    save_csv(var_tbl, step, "regressor_variation")
    save_csv(res, step, "regressions")
    save_csv(dec, step, "variance_decomposition")
    save_csv(fe, step, "fixed_effects")
    save_csv(rob, step, "regressions_oi_avg")
    save_csv(cmp, step, "robustness_oi_avg")
    tex_reg = tables_dir() / "regressions.tex"
    notes = regression_notes(var_tbl, factor_stats, panel, res)
    tex_reg.write_text(latex_regressions(res, notes))
    tex_dec = tables_dir() / "variance_decomposition.tex"
    tex_dec.write_text(latex_decomposition(dec))

    s = Summary(step, "Final factor regressions")
    s.line(f"g = node gap relative to {ref} (stage 9). Factors from that month's auction: awarded "
           f"{HEDGE_TYPE} {HOLDERS_BID_TYPE} rows, Bid24Hour == No, node as Source or Sink. "
           f"Outputs in {out_dir(step)}.")
    s.line()
    s.heading("1. Row checks")
    s.line(f"- One row per node x delivery month x block: {dups} duplicates; one futures date per delivery month; "
           f"one auction file per delivery month ({len(months)} months, {months[0]}-{months[-1]}); {ref} excluded.")
    s.table(row_counts)

    s.heading("2. Factor checks")
    mism = hrs[hrs["diff"] != 0]
    s.line(f"- Hours: futures Lot Size has one value per month and block across all locations and types. "
           f"Calendar count (PeakWD = non-holiday weekdays x 16, PeakWE = (weekend days + weekday NERC holidays) "
           f"x 16, Off-peak = days x 8) differs from Lot Size in {len(mism)} of {len(hrs)} month-blocks"
           + (f"; all {int(mism['explained_by_dst'].sum())} are Off-peak months with a daylight-saving change "
              "(March -1 h, November +1 h)." if len(mism) and mism["explained_by_dst"].all() else ":"))
    if len(mism):
        s.table(mism.drop(columns=["lot_size_values"]))
    s.line(f"  Hours used: Lot Size. Weekday NERC holidays found in: "
           + ", ".join(str(m) for m in sorted(hrs.loc[hrs["weekday_nerc_holidays"] > 0, "delivery_month"].unique()))
           + ".")
    s.line(f"- Same hours within each sum: every award used has StartDate = first and EndDate = last day of its "
           f"delivery month ({len(crr_dates)} month-blocks, {int(crr_dates['awards'].sum()):,} awards): "
           f"{'confirmed' if same_hours else 'FAILED'}.")
    s.line(f"- H matches the stage 9 holder count in every row; OI on the futures date matches stage 5/9 exactly.")
    s.line("- Factor summary statistics (OI in lots; MWh per award = sum of MW x hours / awards):")
    for model, label in MODELS.items():
        s.line(f"Model {model} sample ({label}):")
        fs = factor_stats[(factor_stats["sample"] == model) & factor_stats["factor"].isin(["H", "OI (lots)",
                                                                                           "MWh per award"])]
        s.table(fs.drop(columns="sample").round(2))

    s.heading("3. Within-node correlation of log(H) and log(MWh per award)")
    s.line(f"Rule: drop log(MWh per award) from a model if |r| >= {FACTOR_MAX_WITHIN_CORR}.")
    s.table(coll.round(3))
    for r in coll[~coll["mwh_per_award_kept"]].itertuples():
        s.line(f"- Model {r.model} {r.block}: dropped, within-node r = {r.within_corr_logH_logMWh:+.3f}.")

    s.heading("4. Model A: all nodes (node FE, SE clustered by delivery month)")
    s.line("g = node FE + b1 log(H) + b2 log(1 + OI) + b3 log(MWh per award) + e. Cell: coef (clustered SE), "
           "* p < 0.05, ** p < 0.01 on the unadjusted p; p from t with clusters - 1 df. Bonf. p = p x "
           f"{int(res.loc[res['model'] == 'A', 'm_bonf'].iat[0])} (factor coefficients in the model), capped at 1.")
    s.table(readable(res, "A"))
    s.heading("5. Model B: Bonferroni-significant nodes only")
    for blk in BLOCKS:
        s.line(f"- {blk}: " + ", ".join(sorted(panel.loc[(panel['block'] == blk) & panel['significant'], 'node']
                                                .unique())))
    s.line(f"Bonf. p = p x {int(res.loc[res['model'] == 'B', 'm_bonf'].iat[0])}, capped at 1.")
    s.table(readable(res, "B"))
    s.line("Nodes with any month-to-month variation in each regressor:")
    vt = var_tbl.assign(cell=var_tbl["nodes_with_variation"].astype(str) + " of " + var_tbl["nodes"].astype(str))
    s.table(vt.pivot_table(index=["model", "regressor"], columns="block", values="cell", aggfunc="first")
            [BLOCKS].reset_index())

    s.heading("6. Decomposition of the mean squared gap (Model B)")
    s.line("(1/N) sum g^2 = common level (grand mean)^2 + between-node (1/N) sum (node mean - grand mean)^2 "
           "+ factors (1/N) sum (demeaned fitted factor part)^2 + residual (1/N) sum e^2; N = node-month rows.")

    def dec_table(model):
        d = dec[dec["model"] == model].set_index("block").reindex(BLOCKS)
        rows = {label: [f"{100 * d.loc[b, k + '_share']:.1f}%" for b in BLOCKS] for k, label in DECOMP.items()}
        rows["Total"] = [f"{100 * d.loc[b, 'sum_share']:.1f}%" for b in BLOCKS]
        rows["Mean g^2 ($/MWh)^2"] = [f"{d.loc[b, 'mean_sq_g']:.2f}" for b in BLOCKS]
        rows["Grand mean g"] = [f"{d.loc[b, 'grand_mean']:+.2f}" for b in BLOCKS]
        rows["Rows / nodes"] = [f"{int(d.loc[b, 'rows'])} / {int(d.loc[b, 'nodes'])}" for b in BLOCKS]
        return pd.DataFrame(rows, index=BLOCKS).T.reset_index().rename(columns={"index": "share"})

    s.table(dec_table("B"))
    bal = dec.groupby("model")["balanced"].all()
    s.line("Sum check (four shares add to 100%): "
           + "; ".join(f"Model {m}: " + ", ".join(f"{r.block} {100 * r.sum_share:.6f}%" for r in
                                                  dec[dec["model"] == m].itertuples()) for m in ["B", "A"])
           + f". Max |sum - 100%| = {sum_check:.1e}. Balanced panel (same months for every node): "
           + ", ".join(f"Model {m} {'yes' if bal[m] else 'no'}" for m in ["B", "A"]) + ".")
    s.line("Model A (all nodes), in variance_decomposition.csv:")
    s.table(dec_table("A"))
    s.line("Fitted node fixed effects next to mean g (Model B) are in fixed_effects.csv.")

    s.heading(f"7. Robustness: OI averaged over {OI_AVG_TRADING_DAYS} trading days up to the futures date")
    s.line(f"Trading days = settlement dates in the futures data, on or before the futures date. "
           + (f"{short['delivery_month'].nunique()} delivery month(s) have fewer days in the data: "
              + ", ".join(f"{int(m)} ({int(d)} days from {pd.Timestamp(w).date()})" for m, d, w in
                          short[["delivery_month", "oi_avg_days", "window_start"]].drop_duplicates().itertuples(
                              index=False))
              + "; their average uses the days available." if len(short) else "Every window has all days."))
    flagged = cmp[cmp["sign_change"] | cmp["sig5_change"]]
    show = cmp.copy()
    for c in ["p", "p_oi_avg"]:
        show[c] = show[c].map(lambda x: f"{x:.3f}")
    s.table(show.round(3))
    if len(flagged):
        for r in flagged.itertuples():
            s.line(f"- Model {r.model} {r.block} {r.term}: "
                   + ("sign changes " if r.sign_change else "")
                   + (f"significance at 5% changes (p {r.p:.3f} -> {r.p_oi_avg:.3f})" if r.sig5_change else "")
                   + ".")
    else:
        s.line("- No coefficient changes sign or significance at 5%.")

    s.heading("8. Plain-English answer (data-driven parts)")
    for r in dec[dec["model"] == "B"].itertuples():
        s.line(f"- {r.block}, Model B, share of mean g^2: common level {r.common_share:.0%}, between-node "
               f"{r.between_share:.0%}, factors {r.factors_share:.1%}, residual {r.residual_share:.0%}.")
    for t in TERMS:
        a = res[(res["model"] == "A") & (res["term"] == t)]
        b = res[(res["model"] == "B") & (res["term"] == t)]
        sig_a = ", ".join(f"{r.block} {r.coef:+.2f}{stars(r.p)}" for r in a.itertuples()) or "dropped"
        sig_b = ", ".join(f"{r.block} {r.coef:+.2f}{stars(r.p)}" for r in b.itertuples()) or "dropped"
        s.line(f"- {t}: Model A {sig_a}; Model B {sig_b}.")

    s.heading("Outputs")
    s.line(f"- LaTeX: {tex_reg} (Panels A and B), {tex_dec}.")
    s.line("- CSVs: factor_panel (one row per node-month-block with all factors), row_checks, hours_check, "
           "crr_dates_check, factor_summary, collinearity, regressor_variation, regressions, variance_decomposition, "
           "fixed_effects, regressions_oi_avg, robustness_oi_avg.")

    s.heading("Judgement calls")
    s.line("- Hours = futures Lot Size (as specified); the calendar count is only a cross-check.")
    s.line("- A path with the node as both Source and Sink would count once for that node (none expected).")
    s.line("- Trading days for the OI average are the dates in the futures data; a month whose window starts before "
           "the data does uses the days available.")
    s.line("- Decomposition averages over node-month rows (divide by N), so nodes count by their number of months.")
    s.line("- Bonferroni for the factor coefficients counts every coefficient in the model across the three blocks "
           "(3 x 3 = 9); the stars in the tables use the unadjusted p.")
    s.line("- Within (node-demeaned) OLS; clustered-SE scaling G/(G-1) x (N-1)/(N-K-F), counting the node fixed "
           "effects (F) because nodes are not nested in the month clusters; p from t with G-1 df.")
    s.write()


# =====================================================================================================================
# Report figures and tables (outputs/figures/final/, outputs/tables/node_results.tex)
# =====================================================================================================================
PUB_INK = "#1a1a1a"
PUB_AXIS = "#4d4d4d"
PUB_GRID = "#e3e3e3"
PUB_BLUE = BLUE
PUB_GREY = "#c8c8c8"
PUB_GREY_CELL = "#e6e6e6"
PUB_DIVERGING = LinearSegmentedColormap.from_list("pub_div", ["#0f4a96", "#6aabf1", "#f7f7f7", "#f08a8b", "#b52a2b"])


def pub_font() -> str:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next(f for f in PUB_FONTS if f in installed)


def pub_rc(font: str) -> dict:
    return {
        "font.family": "serif", "font.serif": [font, "DejaVu Serif"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "figure.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
        "text.color": PUB_INK, "axes.labelcolor": PUB_INK, "axes.titlecolor": PUB_INK,
        "xtick.color": PUB_AXIS, "ytick.color": PUB_AXIS, "xtick.labelcolor": PUB_INK, "ytick.labelcolor": PUB_INK,
        "axes.edgecolor": PUB_AXIS, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
        "savefig.dpi": PUB_DPI, "savefig.bbox": None, "pdf.fonttype": 42, "ps.fonttype": 42,
        "legend.frameon": False,
    }


# cmr10 draws '_' as a dot accent and has no minus sign, so codes and numbers are set in mathtext.
def code_label(code: str, mathtext: bool) -> str:
    return r"$\mathrm{" + code.replace("_", r"\_") + "}$" if mathtext else code


def num_label(x: float, mathtext: bool) -> str:
    return f"${x:.1f}$" if mathtext else f"{x:.1f}".replace("-", "\u2212")


def text_on(rgba) -> str:
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    return "white" if 1.05 / (lum + 0.05) > (lum + 0.05) / 0.05 else PUB_INK


def save_pub(fig, stem: str, tight: bool) -> dict:
    FINAL_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    kw = dict(bbox_inches="tight", pad_inches=0.02) if tight else {}
    fig.savefig(FINAL_FIGURES_DIR / f"{stem}.pdf", metadata={"CreationDate": None}, **kw)
    fig.savefig(FINAL_FIGURES_DIR / f"{stem}.png", dpi=PUB_DPI, **kw)
    plt.close(fig)
    h, w = plt.imread(FINAL_FIGURES_DIR / f"{stem}.png").shape[:2]
    return dict(figure=stem, width_in=w / PUB_DPI, height_in=h / PUB_DPI)


def pub_node_gaps(tests: pd.DataFrame, mathtext: bool):
    t = tests[tests["status"] == "tested"]
    n_max = int(t.groupby("block").size().max())
    lim = float(np.ceil(t[["ci_bonf_low", "ci_bonf_high"]].abs().to_numpy().max() / 5) * 5)
    fig, axes = plt.subplots(1, len(BLOCKS), figsize=(PUB_WIDTH_IN, 0.17 * n_max + 0.85), sharex=True,
                             layout="constrained")
    for ax, blk in zip(axes, BLOCKS):
        d = t[t["block"] == blk].sort_values("mean_g", ascending=False)
        y = n_max - 1 - np.arange(len(d))
        ax.barh(y, d["mean_g"], height=0.66, color=np.where(d["significant"], PUB_BLUE, PUB_GREY), zorder=2)
        ax.errorbar(d["mean_g"], y, xerr=[d["mean_g"] - d["ci_bonf_low"], d["ci_bonf_high"] - d["mean_g"]],
                    fmt="none", ecolor=PUB_INK, elinewidth=0.6, capsize=1.6, capthick=0.6, zorder=3)
        ax.axvline(0, color=PUB_INK, linewidth=0.6, zorder=2.5)
        ax.set_yticks(y, [code_label(n, mathtext) for n in d["node"]])
        ax.set_ylim(-0.6, n_max - 0.4)
        ax.set_xlim(-lim, lim)
        ax.set_xticks([-lim, 0, lim])
        ax.set_xticks([-lim / 2, lim / 2], minor=True)
        ax.tick_params(axis="x", which="minor", length=2, width=0.6)
        ax.tick_params(axis="y", length=0, pad=2, labelsize=PUB_NODE_LABEL_PT)
        ax.grid(axis="x", which="both", color=PUB_GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_title(blk, pad=4)
    fig.supxlabel(r"Mean gap (\$/MWh)")
    fig.legend(handles=[Patch(color=PUB_BLUE, label="Bonferroni-significant"),
                        Patch(color=PUB_GREY, label="Not significant")],
               loc="outside upper center", ncol=2, handlelength=1.2, handleheight=0.8, columnspacing=1.6)
    return fig, lim


# Upper triangle, rows = source A, columns = sink B; the empty last row and first column are dropped.
def pub_heatmap(pairs: pd.DataFrame, block: str, vmax: float, mathtext: bool):
    d = pairs[pairs["block"] == block]
    locs = sorted(set(d["A"]) | set(d["B"]))
    rows, cols = locs[:-1], locs[1:]
    r_pos, c_pos = {l: i for i, l in enumerate(rows)}, {l: j for j, l in enumerate(cols)}
    n = len(rows)
    grid = n * HEAT_CELL_IN
    left, right, top, bottom = 1.3, 1.1, 1.2, 0.1
    fig = plt.figure(figsize=(left + grid + right, bottom + grid + top))
    W, H = fig.get_size_inches()
    ax = fig.add_axes((left / W, bottom / H, grid / W, grid / H))
    norm = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax)
    for r in d.itertuples():
        i, j = r_pos[r.A], c_pos[r.B]
        if j < i:
            raise SystemExit(f"Pair {r.A} -> {r.B} would fall in the lower triangle: stop and review.")
        color = PUB_DIVERGING(norm(r.mean_gap)) if r.significant_block else PUB_GREY_CELL
        ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white", linewidth=0.8))
        if r.significant_block:
            ax.text(j + 0.5, i + 0.5, num_label(r.mean_gap, mathtext), ha="center", va="center",
                    fontsize=HEAT_VALUE_PT, color=text_on(color))
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xticks(np.arange(n) + 0.5, [code_label(c, mathtext) for c in cols], rotation=45, ha="left",
                  rotation_mode="anchor")
    ax.set_yticks(np.arange(n) + 0.5, [code_label(r, mathtext) for r in rows])
    ax.tick_params(length=0, pad=2, labelsize=PUB_NODE_LABEL_PT)
    ax.set_xlabel("Sink (B)", labelpad=6)
    ax.set_ylabel("Source (A)")
    cb_h = min(grid, HEAT_CBAR_IN)
    cax = fig.add_axes(((left + grid + 0.12) / W, (bottom + grid - cb_h) / H, 0.09 / W, cb_h / H))
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=PUB_DIVERGING), cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(width=0.6, length=2.5)
    cb.set_label(r"Mean gap (\$/MWh)")
    return fig


def fmt_p(p: float) -> str:
    return "$<0.001$" if p < 0.001 else f"${p:.3f}$"


def latex_node_results(res: pd.DataFrame) -> str:
    lines = [
        "% Generated by analysis.py (stage 11). Needs \\usepackage{booktabs}.",
        f"% Node gap g relative to {REFERENCE_NODE} ($/MWh), mean over delivery months. Bonferroni interval: mean +/- t* x",
        f"% Newey-West s.e. ({NW_LAGS} lags), t* at 1 - {ALPHA}/(2m) with n - 1 df; Bonferroni p = raw p x m (m = node",
        "% tests in the block). Same sign: share of months with the same sign as the mean. Bold: Bonferroni-significant.",
        "\\begin{tabular}{lrcrrr}",
        "\\toprule",
        "Node & Mean gap & Bonferroni interval & NW $t$ & Bonferroni $p$ & Same sign (\\%) \\\\",
    ]
    for blk in BLOCKS:
        d = res[res["block"] == blk]
        lines += ["\\midrule", f"\\multicolumn{{6}}{{l}}{{\\textit{{{blk}}} ($m = {int(d['m'].iat[0])}$)}} \\\\",
                  "\\addlinespace"]
        for r in d.itertuples():
            node = tex_escape(r.node)
            lines.append(" & ".join([f"\\textbf{{{node}}}" if r.significant else node, f"${r.mean_g:.2f}$",
                                     f"$[{r.ci_bonf_low:.2f},\\ {r.ci_bonf_high:.2f}]$", f"${r.t_nw:.2f}$",
                                     fmt_p(r.p_bonf), f"{100 * r.same_sign_share:.0f}"]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def captions_md(node_m: dict, pair_m: dict, vmax: float, months: tuple) -> str:
    n_months, first, last = months
    period = f"the {n_months} monthly auctions from {first} to {last}"
    ref = REFERENCE_NODE.replace("_", "\\_")
    lines = [
        "# Draft captions for the final figures",
        "",
        "Generated by analysis.py (stage 11). Include the heatmaps at natural size (no width= option) so every cell "
        "and label keeps its printed size; node_gaps is exactly the full text width "
        f"({PUB_WIDTH_IN} in).",
        "",
        "## node_gaps.pdf",
        "",
        "```latex",
        "\\caption{Mean node gap by block. For each location $n$, the node gap is the futures-implied price minus the "
        f"CRR auction price of the obligation from {ref} to $n$ (\\$/MWh), averaged over {period}; a positive gap "
        f"means futures price the node higher relative to {ref} than the CRR auction does. Error bars are "
        f"Newey--West intervals ({NW_LAGS} lags) with a Bonferroni correction within each block "
        f"($m = {node_m['PeakWD']}$ PeakWD, ${node_m['PeakWE']}$ PeakWE and ${node_m['Off-peak']}$ Off-peak node "
        "tests); blue bars are significant at the 5\\% level after the correction and grey bars are not.}",
        "```",
    ]
    for blk in BLOCKS:
        stem = f"heatmap_{blk.lower().replace('-', '')}"
        lines += [
            "",
            f"## {stem}.pdf",
            "",
            "```latex",
            f"\\caption{{Mean gap for each CRR path in the {blk} block, from source A (row) to sink B (column), "
            f"averaged over {period}. The gap is the futures-implied value of the path minus its CRR auction price: "
            "red (positive) means futures price B higher relative to A than the CRR auction does and blue (negative) "
            f"the reverse, on a colour scale of $\\pm{vmax:.0f}$ \\$/MWh shared by all three blocks. Coloured cells, "
            "with the gap printed in \\$/MWh, are significant at the 5\\% level after a Bonferroni correction over "
            f"the $m = {pair_m[blk]}$ pairs tested in the block (Newey--West $t$-tests, {NW_LAGS} lags); light grey "
            "cells are not.}",
            "```",
        ]
    return "\n".join(lines) + "\n"


def run_report_figures():
    step = "report_figures"
    pairs = load_csv("pair_tests", "pair_tests")
    tests = load_csv("node_tests", "node_tests")
    ng = load_csv("node_tests", "node_gaps")

    pairs = pairs[pairs["version"] == "all"].copy()
    tested = pairs["status"] == "tested"
    pairs["m_block"] = tested.groupby(pairs["block"]).transform("sum").astype(int)
    pairs["p_bonf_block"] = np.where(tested, np.minimum(pairs["p_raw"] * pairs["m_block"], 1.0), np.nan)
    pairs["significant_block"] = tested & (pairs["p_bonf_block"] < ALPHA)
    pairs = pairs.rename(columns={"p_bonf": "p_bonf_all", "significant": "significant_all"})
    changed = pairs[pairs["significant_block"] != pairs["significant_all"]]
    sig_counts = (pairs.groupby("block")
                  .agg(m_block=("m_block", "first"), significant_before=("significant_all", "sum"),
                       significant_after=("significant_block", "sum"))
                  .reindex(BLOCKS).reset_index())
    sig_counts["m_before"] = int(tested.sum())
    sig_counts["newly_significant"] = [int(((changed["block"] == b) & changed["significant_block"]).sum())
                                       for b in BLOCKS]
    sig_counts["no_longer_significant"] = [int(((changed["block"] == b) & ~changed["significant_block"]).sum())
                                           for b in BLOCKS]
    sig_counts = sig_counts[["block", "m_before", "significant_before", "m_block", "significant_after",
                             "newly_significant", "no_longer_significant"]]
    sig_pairs = pairs[pairs["significant_block"]]
    vmax = float(np.ceil(sig_pairs["mean_gap"].abs().max())) if len(sig_pairs) else 1.0

    tests = tests[tests["status"] == "tested"].copy()
    tests["block"] = pd.Categorical(tests["block"], BLOCKS, ordered=True)
    node_res = (tests.sort_values(["block", "mean_g"], ascending=[True, False])
                [["block", "node", "type", "n_months", "mean_g", "std_g", "se_nw", "t_nw", "p_raw", "m", "p_bonf",
                  "significant", "t_star", "ci_bonf_low", "ci_bonf_high", "same_sign_share"]].reset_index(drop=True))
    node_res["block"] = node_res["block"].astype(str)

    w = (ng[(ng["block"] == CLUSTER_BLOCK) & ng["node"].isin(CLUSTER_NODES)]
         .pivot(index="delivery_month", columns="node", values="g"))
    missing = [n for n in CLUSTER_NODES if n not in w.columns]
    if missing:
        raise SystemExit(f"No {CLUSTER_BLOCK} node gaps for {', '.join(missing)}: stop and review.")
    corr_rows = []
    for i, a in enumerate(CLUSTER_NODES):
        for b in CLUSTER_NODES[i + 1:]:
            both = w[[a, b]].dropna()
            corr_rows.append(dict(block=CLUSTER_BLOCK, node_a=a, node_b=b, months=len(both),
                                  correlation=both[a].corr(both[b])))
    corr = pd.DataFrame(corr_rows)

    font = pub_font()
    mathtext = font == "cmr10"
    sizes = []
    font_log = logging.getLogger("fontTools")             # embedding cmr10 logs harmless timestamp warnings
    font_log_level = font_log.level
    font_log.setLevel(logging.ERROR)
    with plt.rc_context(pub_rc(font)):
        fig, xlim = pub_node_gaps(tests.assign(block=tests["block"].astype(str)), mathtext)
        sizes.append(save_pub(fig, "node_gaps", tight=False))
        for blk in BLOCKS:
            fig = pub_heatmap(pairs, blk, vmax, mathtext)
            sizes.append(save_pub(fig, f"heatmap_{blk.lower().replace('-', '')}", tight=True))
    font_log.setLevel(font_log_level)
    sizes = pd.DataFrame(sizes)
    too_wide = sizes[sizes["width_in"] > PUB_WIDTH_IN + 0.005]
    if len(too_wide):
        raise SystemExit("Figures wider than the text width: stop and review.\n" + too_wide.to_string())

    months = sorted(ng["delivery_month"].unique())
    month_name = lambda m: pd.Timestamp(year=m // 100, month=m % 100, day=1).strftime("%B %Y")
    node_m = node_res.groupby("block")["m"].first().astype(int).to_dict()
    pair_m = sig_counts.set_index("block")["m_block"].to_dict()
    cap = captions_md(node_m, pair_m, vmax, (len(months), month_name(months[0]), month_name(months[-1])))
    (FINAL_FIGURES_DIR / "captions.md").write_text(cap)

    save_csv(pairs[["block", "A", "B", "n_months", "mean_gap", "t_nw", "p_raw", "p_bonf_all", "significant_all",
                    "m_block", "p_bonf_block", "significant_block", "same_sign_share"]], step, "pair_significance")
    save_csv(sig_counts, step, "heatmap_significance_counts")
    save_csv(node_res, step, "node_results")
    save_csv(corr, step, "cluster_correlation")
    save_csv(sizes, step, "figure_sizes")
    tex_nodes = tables_dir() / "node_results.tex"
    tex_nodes.write_text(latex_node_results(node_res))

    s = Summary(step, "Publication figures")
    s.line(f"Figures in {FINAL_FIGURES_DIR} (PDF + PNG at {PUB_DPI} dpi); CSVs in {out_dir(step)}.")
    s.heading("1. Figures")
    s.line(f"Font: {font}{' (Computer Modern; location codes and numbers set in mathtext roman)' if mathtext else ''}"
           f"; location codes {PUB_NODE_LABEL_PT} pt, other tick labels 9 pt, axis and panel labels 10 pt.")
    s.table(sizes.round(2))
    s.line(f"- node_gaps: x range ±{xlim:.0f} $/MWh in every panel; intervals are the stage 9 Bonferroni intervals.")
    s.line(f"- heatmaps: cell {HEAT_CELL_IN} in in every file; colour limits ±{vmax:.0f} $/MWh in all three "
           "(largest |mean gap| among significant cells, rounded up).")
    s.heading("2. Heatmap significance: Bonferroni across all pairs vs within each block")
    s.table(sig_counts)
    s.line("Cells that change:")
    s.table(changed[["block", "A", "B", "mean_gap", "p_raw", "p_bonf_all", "p_bonf_block", "significant_block"]]
            .assign(p_raw=lambda d: d["p_raw"].map(lambda x: f"{x:.1e}"),
                    p_bonf_all=lambda d: d["p_bonf_all"].map(lambda x: f"{x:.3f}"),
                    p_bonf_block=lambda d: d["p_bonf_block"].map(lambda x: f"{x:.3f}")).round(2))
    s.heading("3. Same-sign share of the significant nodes")
    s.table(node_res[node_res["significant"]][["block", "node", "mean_g", "p_bonf", "same_sign_share"]]
            .assign(p_bonf=lambda d: d["p_bonf"].map(lambda x: f"{x:.1e}")).round(3))
    s.line(f"All {len(node_res)} node-blocks: node_results.csv and {tex_nodes}.")
    s.heading(f"4. Correlation of monthly {CLUSTER_BLOCK} node gaps")
    s.table(corr.round(4))
    s.heading("5. Captions")
    s.line(f"Draft captions in {FINAL_FIGURES_DIR / 'captions.md'}.")
    s.heading("Judgement calls")
    if mathtext:
        s.line("- Computer Modern is matplotlib's cmr10, whose text font draws '_' as a dot accent and has no minus "
               "sign; location codes and numbers are therefore set in mathtext roman (also Computer Modern).")
    s.line("- Diverging scale: the reference blue-red pair with its midpoint lightened (#f7f7f7) so that significant "
           "cells near zero differ from the not-significant grey; every significant cell also shows its value.")
    s.line("- Heatmap grid drops the empty last row and first column of the node x node matrix; node order unchanged.")
    s.line("- Heatmaps are trimmed to their contents, so their widths differ (fixed cell size); node_gaps is exactly "
           f"{PUB_WIDTH_IN} in wide.")
    s.line("- One legend above the node-gap panels. node_results.tex is a new table: no node results .tex existed.")
    s.line("- Pair significance per block uses the stage 7 all-gaps raw p-values; the liquid-only outline is dropped.")
    s.write()


# =====================================================================================================================
# Run
# =====================================================================================================================
STEPS = {
    "inventory": run_inventory,
    "clean_futures": run_clean_futures,
    "auction_dates": run_auction_dates,
    "crr_paths": run_crr_paths,
    "node_prices": run_node_prices,
    "futures_panel": run_futures_panel,
    "pair_gaps": run_pair_gaps,
    "pair_tests": run_pair_tests,
    "pair_figures": run_pair_figures,
    "node_tests": run_node_tests,
    "regressions": run_regressions,
    "report_figures": run_report_figures,
}


def main():
    parser = argparse.ArgumentParser(description="CRR auction prices vs futures-implied CRR prices.")
    parser.add_argument("steps", nargs="*", metavar="step",
                        help=f"steps to run, in the order given (default: all): {', '.join(STEPS)}")
    args = parser.parse_args()
    unknown = [s for s in args.steps if s not in STEPS]
    if unknown:
        parser.error(f"unknown step(s) {', '.join(unknown)}; choose from {', '.join(STEPS)}")
    for step in args.steps or list(STEPS):
        print(f"Running {step}\n")
        STEPS[step]()
        print()


if __name__ == "__main__":
    main()
