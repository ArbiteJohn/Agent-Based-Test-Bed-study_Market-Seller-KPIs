"""
Run the market model over multiple years, compute RSI, HHI & LI,
and aggregate monthly/yearly.
"""

import sys
sys.path.append(r"C:\\Users\\mjulschm\\Documents\\diss\\diss_neu")
from services.market import model

import pandas as pd
import numpy as np
import logging
import warnings
from datetime import timedelta
from collections import Counter

warnings.simplefilter("ignore", category=FutureWarning)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# feature toggles
ENABLE_KPI_TIMESTEP = False     # if True -> writes data_results_*.csv
ENABLE_RSI_TIMESTEP = False     # if True -> writes data_results_rsi_*.csv
ENABLE_HHI_TIMESTEP = False     # if True -> writes data_results_hhi_*.csv
ENABLE_LI_TIMESTEP = False      # if True -> writes data_results_li_*.csv

RSI_FILL_ON_FAILURE = True      # if True -> reuse last-good RSI/HHI/LI when step fails
SIM_YEARS = 3                   # simulation length starting from model.current_date

# failure streak controls
STOP_ON_FAIL_STREAK = True
MAX_FAIL_STREAK = 96            # threshold for consecutive failures (example: 96 * 15min = 1 day)


# ------------------------------
# Failure tracking (month/year) + streak limit
# ------------------------------

class FailureStats:
    def __init__(self):
        self.total_ok = 0
        self.total_fail = 0
        self.total_filled = 0

        self.consecutive_fail = 0
        self.observed_max_fail_streak = 0

        # (Y,M) -> dict, Y -> dict
        self.by_month = {}
        self.by_year = {}

    def _get_rec(self, dct, key):
        return dct.setdefault(key, {
            "ok": 0,
            "fail": 0,
            "filled": 0,
            "max_fail_streak": 0,
        })

    def record(self, dt, ok: bool, filled: bool):
        """
        ok=True  -> successful model.step and real KPI computed
        ok=False -> model.step exception
        filled=True -> KPI snapshot fill used on failure (last_good_result)
        """
        Y, M = dt.year, dt.month

        mrec = self._get_rec(self.by_month, (Y, M))
        yrec = self._get_rec(self.by_year, Y)

        if ok:
            self.total_ok += 1
            mrec["ok"] += 1
            yrec["ok"] += 1
            self.consecutive_fail = 0
        else:
            self.total_fail += 1
            mrec["fail"] += 1
            yrec["fail"] += 1

            self.consecutive_fail += 1
            if self.consecutive_fail > self.observed_max_fail_streak:
                self.observed_max_fail_streak = self.consecutive_fail

            if self.consecutive_fail > mrec["max_fail_streak"]:
                mrec["max_fail_streak"] = self.consecutive_fail
            if self.consecutive_fail > yrec["max_fail_streak"]:
                yrec["max_fail_streak"] = self.consecutive_fail

            if filled:
                self.total_filled += 1
                mrec["filled"] += 1
                yrec["filled"] += 1

    def month_df(self) -> pd.DataFrame:
        rows = []
        for (Y, M), rec in sorted(self.by_month.items()):
            rows.append({
                "Year": Y,
                "Month": M,
                "OK steps": rec["ok"],
                "Fail steps": rec["fail"],
                "Filled-on-failure steps": rec["filled"],
                "Max fail streak (month)": rec["max_fail_streak"],
            })
        return pd.DataFrame(rows)

    def year_df(self) -> pd.DataFrame:
        rows = []
        for Y, rec in sorted(self.by_year.items()):
            rows.append({
                "Year": Y,
                "OK steps": rec["ok"],
                "Fail steps": rec["fail"],
                "Filled-on-failure steps": rec["filled"],
                "Max fail streak (year)": rec["max_fail_streak"],
            })
        return pd.DataFrame(rows)


# ------------------------------
# Generic KPI writer
# ------------------------------

class EntryWriter:
    def __init__(self, base_filename="data_results"):
        self.base_filename = base_filename
        self.file_index = 0
        self.current_file = self._open_new_file()
        self.current_entry_count = 0

    def _open_new_file(self):
        filename = f"{self.base_filename}_{self.file_index}.csv"
        return open(filename, "w", encoding="utf-8", newline="")

    def write_entry(self, results):
        try:
            entry = pd.DataFrame([[
                results["date"].strftime("%d.%m.%Y %H:%M"),
                len(results["supply"].loc[results["supply"]["Energy [kWh]"] > 0, "Energy [kWh]"]),
                len(results["demand"].loc[results["demand"]["Energy [kWh]"] > 0, "Energy [kWh]"]),
                results["demand"]["Energy [kWh]"].sum(),
                results["Node_results"]["Energy [kWh]"][model.slack],
                results["supply"].loc[
                    results["supply"]["AgentType"].isin(["res", "storage", "charging_station"]),
                    "Energy [kWh]"
                ].sum(),
                results["Node_results"]["Nodal Price [€/kWh]"].min(),
                results["Node_results"]["Nodal Price [€/kWh]"].max(),
                results["Node_results"]["Nodal Price [€/kWh]"].mean(),
                results["Node_results"]["Congestion Price Component [€/kWh]"].min(),
                results["Node_results"]["Congestion Price Component [€/kWh]"].max(),
                results["Node_results"]["Congestion Price Component [€/kWh]"].mean(),
                results["Node_results"]["Loss Price Component [€/kWh]"].min(),
                results["Node_results"]["Loss Price Component [€/kWh]"].max(),
                results["Node_results"]["Loss Price Component [€/kWh]"].mean(),
            ]], columns=[
                "Date",
                "Active Agents Supply",
                "Active Agents Demand",
                "Total Energy Traded [kWh]",
                "Energy Exchange External Grid",
                "Local Energy Supply [kWh]",
                "Nodal Price min [€/kWh]",
                "Nodal Price max [€/kWh]",
                "Nodal Price mean [€/kWh]",
                "Congestion Price Component min [€/kWh]",
                "Congestion Price Component max [€/kWh]",
                "Congestion Price Component mean [€/kWh]",
                "Loss Price Component min [€/kWh]",
                "Loss Price Component max [€/kWh]",
                "Loss Price Component mean [€/kWh]",
            ])

            dt = results["date"]
            if dt.day == 1 and dt.hour == 0 and dt.minute == 0 and dt.second == 0:
                self.current_file.close()
                self.file_index += 1
                self.current_file = self._open_new_file()
                self.current_entry_count = 0

            if self.current_entry_count == 0:
                self.current_file.write(";".join(entry.columns) + "\n")
                self.current_entry_count += 1

            self.current_file.write(";".join(map(str, entry.loc[0].tolist())) + "\n")
        except Exception:
            logger.error("Error writing KPI entry", exc_info=True)

    def close(self):
        if self.current_file:
            self.current_file.close()


# ------------------------------
# RSI helpers + metrics
# ------------------------------

def _rsi_get_pivotal_demand(results, prefer_fixed=True) -> float:
    dmd = results.get("demand")
    try:
        if dmd is None or not isinstance(dmd, pd.DataFrame):
            return 0.0
        if prefer_fixed and "Fixed [kWh]" in dmd.columns:
            return float(dmd["Fixed [kWh]"].sum())
        if "Energy [kWh]" in dmd.columns:
            return float(dmd["Energy [kWh]"].sum())
        kwh_cols = [c for c in dmd.columns if "kWh" in c]
        return float(dmd[kwh_cols].sum().sum()) if kwh_cols else 0.0
    except Exception:
        logger.error("RSI demand extraction failed; defaulting to 0.", exc_info=True)
        return 0.0


def _rsi_derive_capacities_by_seller(results, seller_col=None) -> dict:
    s = results.get("supply")
    if not isinstance(s, pd.DataFrame):
        raise TypeError("results['supply'] must be a DataFrame for RSI.")

    if seller_col and seller_col in s.columns:
        col = seller_col
    else:
        candidates = ["Agent ID", "GenCo", "Owner", "AgentID", "Agent", "Name", "ID", "AgentType"]
        col = next((c for c in candidates if c in s.columns), None)
        if col is None:
            s = s.copy()
            s["__Seller"] = s.index.astype(str)
            col = "__Seller"
            logger.warning("RSI: No seller column found; synthesizing '%s'.", col)

    if "Available [kWh]" in s.columns:
        caps = s.groupby(col)["Available [kWh]"].sum()
    elif "Pmax [kW]" in s.columns:
        try:
            hours = float(getattr(model.timestep, "total_seconds")() / 3600.0)
        except Exception:
            logger.error("RSI: model.timestep missing/invalid; assuming 1 hour.", exc_info=True)
            hours = 1.0
        caps = s.groupby(col)["Pmax [kW]"].sum() * hours
    elif "Energy [kWh]" in s.columns:
        logger.warning("RSI: Using 'Energy [kWh]' as capacity proxy; add 'Available [kWh]' or 'Pmax [kW]' for accuracy.")
        caps = s.groupby(col)["Energy [kWh]"].sum()
    else:
        raise KeyError("RSI: need 'Available [kWh]' or 'Pmax [kW]' or (proxy) 'Energy [kWh]' in results['supply'].")

    return {k: float(v) for k, v in caps.items()}


def _rsi_per_seller(capacities: dict, demand_kWh: float):
    total_cap = float(sum(capacities.values()))
    rows = []
    for seller, cap in capacities.items():
        if demand_kWh > 0:
            rsi = (total_cap - float(cap)) / demand_kWh
        else:
            rsi = float("inf")
        rows.append({"Seller": seller, "RSI": rsi, "Pivotal(<1)": rsi < 1.0})
    rows.sort(key=lambda r: r["RSI"])
    return rows


def _rsi_for_subset(capacities: dict, demand_kWh: float, subset: list):
    if demand_kWh <= 0:
        return float("inf")
    total_cap = float(sum(capacities.values()))
    cap_S = float(sum(capacities.get(s, 0.0) for s in subset)) if subset else 0.0
    return (total_cap - cap_S) / demand_kWh


def _compute_rsi_metrics(results):
    dt = results["date"]
    demand = _rsi_get_pivotal_demand(results, prefer_fixed=True)
    capacities = _rsi_derive_capacities_by_seller(results, seller_col="Agent ID")
    per_seller = _rsi_per_seller(capacities, demand)

    rsi_min = per_seller[0]["RSI"] if per_seller else float("inf")
    by_cap = sorted(capacities.items(), key=lambda kv: kv[1], reverse=True)
    largest = [by_cap[0][0]] if by_cap else []
    top2 = [g for g, _ in by_cap[:2]]

    rsi_big1 = _rsi_for_subset(capacities, demand, largest) if largest else float("inf")
    rsi_top2 = _rsi_for_subset(capacities, demand, top2) if len(top2) == 2 else float("inf")
    pivotal_count = sum(1 for r in per_seller if r["RSI"] < 1.0)

    atype_map = {}
    sup = results.get("supply")
    if isinstance(sup, pd.DataFrame) and "AgentType" in sup.columns and "Agent ID" in sup.columns:
        tmp = sup[["Agent ID", "AgentType"]].dropna().drop_duplicates(subset=["Agent ID"])
        atype_map = dict(zip(tmp["Agent ID"].astype(str), tmp["AgentType"]))
    else:
        ag = results.get("agents")
        if isinstance(ag, pd.DataFrame) and "Agent Type" in ag.columns and "Agent ID" in ag.columns:
            tmp = ag[["Agent ID", "Agent Type"]].dropna().drop_duplicates(subset=["Agent ID"])
            atype_map = dict(zip(tmp["Agent ID"].astype(str), tmp["Agent Type"]))

    largest_id = str(largest[0]) if largest else ""
    top2_ids_list = [str(x) for x in top2]
    largest_type = atype_map.get(largest_id, "")
    top2_types_list = [atype_map.get(x, "") for x in top2_ids_list]

    return {
        "Date": dt,
        "RSI min (all sellers)": rsi_min,
        "RSI (largest seller)": rsi_big1,
        "RSI (top-2 sellers)": rsi_top2,
        "Pivotal sellers count": pivotal_count,
        "Largest seller Agent ID": largest_id,
        "Largest seller Agent Type": largest_type,
        "Top-2 Agent IDs (by capacity)": ",".join(top2_ids_list),
        "Top-2 Agent Types (by capacity)": ",".join(top2_types_list),
        "_top2_ids_list": top2_ids_list,
        "_top2_types_list": top2_types_list,
    }


class RSIMonthlyAggregator:
    def __init__(self):
        self.m = {}
        self.y = {}

    def add(self, metrics: dict):
        from math import isfinite
        dt = metrics["Date"]
        Y, M = dt.year, dt.month
        key = (Y, M)

        rec = self.m.setdefault(key, {
            "sum_min": 0.0, "sum_big1": 0.0, "sum_top2": 0.0, "sum_piv": 0.0,
            "n": 0,
            "largest_id": Counter(), "largest_type": Counter(),
            "top2_id": Counter(), "top2_type": Counter(),
            "month_name": dt.strftime("%b")
        })
        for k, src in [("sum_min", "RSI min (all sellers)"),
                       ("sum_big1", "RSI (largest seller)"),
                       ("sum_top2", "RSI (top-2 sellers)"),
                       ("sum_piv", "Pivotal sellers count")]:
            v = float(metrics[src])
            rec[k] += (v if isfinite(v) else 0.0)
        rec["n"] += 1
        if metrics["Largest seller Agent ID"]:
            rec["largest_id"][metrics["Largest seller Agent ID"]] += 1
        if metrics["Largest seller Agent Type"]:
            rec["largest_type"][metrics["Largest seller Agent Type"]] += 1
        for x in metrics["_top2_ids_list"]:
            if x:
                rec["top2_id"][x] += 1
        for x in metrics["_top2_types_list"]:
            if x:
                rec["top2_type"][x] += 1

        yrec = self.y.setdefault(Y, {
            "sum_min": 0.0, "sum_big1": 0.0, "sum_top2": 0.0, "sum_piv": 0.0,
            "n": 0,
            "largest_id": Counter(), "largest_type": Counter(),
            "top2_id": Counter(), "top2_type": Counter()
        })
        for k, src in [("sum_min", "RSI min (all sellers)"),
                       ("sum_big1", "RSI (largest seller)"),
                       ("sum_top2", "RSI (top-2 sellers)"),
                       ("sum_piv", "Pivotal sellers count")]:
            v = float(metrics[src])
            yrec[k] += (v if isfinite(v) else 0.0)
        yrec["n"] += 1
        if metrics["Largest seller Agent ID"]:
            yrec["largest_id"][metrics["Largest seller Agent ID"]] += 1
        if metrics["Largest seller Agent Type"]:
            yrec["largest_type"][metrics["Largest seller Agent Type"]] += 1
        for x in metrics["_top2_ids_list"]:
            if x:
                yrec["top2_id"][x] += 1
        for x in metrics["_top2_types_list"]:
            if x:
                yrec["top2_type"][x] += 1

    def finish(self, fail_month_df: pd.DataFrame, fail_year_df: pd.DataFrame):
        m_rows = []
        for (Y, M), rec in sorted(self.m.items()):
            n = max(1, rec["n"])
            top2_ids = ",".join([k for k, _ in rec["top2_id"].most_common(2)])
            top2_types = ",".join([k for k, _ in rec["top2_type"].most_common(2)])
            m_rows.append({
                "Year": Y, "Month": M, "MonthName": rec["month_name"],
                "RSI min (all sellers)": rec["sum_min"] / n,
                "RSI (largest seller)": rec["sum_big1"] / n,
                "RSI (top-2 sellers)": rec["sum_top2"] / n,
                "Pivotal sellers count": rec["sum_piv"] / n,
                "Largest seller Agent ID": (rec["largest_id"].most_common(1)[0][0] if rec["largest_id"] else ""),
                "Largest seller Agent Type": (rec["largest_type"].most_common(1)[0][0] if rec["largest_type"] else ""),
                "Top-2 Agent IDs (by capacity)": top2_ids,
                "Top-2 Agent Types (by capacity)": top2_types,
            })
        dfm = pd.DataFrame(m_rows).sort_values(["Year", "Month"])
        dfm = dfm.merge(fail_month_df, on=["Year", "Month"], how="left")
        dfm.to_csv("rsi_monthly_by_year.csv", sep=";", index=False)

        y_rows = []
        for Y, rec in sorted(self.y.items()):
            n = max(1, rec["n"])
            top2_ids = ",".join([k for k, _ in rec["top2_id"].most_common(2)])
            top2_types = ",".join([k for k, _ in rec["top2_type"].most_common(2)])
            y_rows.append({
                "Year": Y,
                "RSI min (all sellers)": rec["sum_min"] / n,
                "RSI (largest seller)": rec["sum_big1"] / n,
                "RSI (top-2 sellers)": rec["sum_top2"] / n,
                "Pivotal sellers count": rec["sum_piv"] / n,
                "Largest seller Agent ID": (rec["largest_id"].most_common(1)[0][0] if rec["largest_id"] else ""),
                "Largest seller Agent Type": (rec["largest_type"].most_common(1)[0][0] if rec["largest_type"] else ""),
                "Top-2 Agent IDs (by capacity)": top2_ids,
                "Top-2 Agent Types (by capacity)": top2_types,
            })
        dfy = pd.DataFrame(y_rows)
        dfy = dfy.merge(fail_year_df, on=["Year"], how="left")
        dfy.to_csv("rsi_yearly_avg.csv", sep=";", index=False)


# ------------------------------
# HHI metrics + aggregation
# ------------------------------

def _compute_hhi_metrics(results):
    dt = results["date"]

    ag = results.get("agents")
    if isinstance(ag, pd.DataFrame) and "Agent ID" in ag.columns and "Energy sold [kWh]" in ag.columns:
        df = ag[["Agent ID", "Agent Type", "Energy sold [kWh]"]].copy()
        qty_col = "Energy sold [kWh]"
        type_col = "Agent Type"
    else:
        s = results.get("supply")
        if not (isinstance(s, pd.DataFrame) and "Agent ID" in s.columns and "Energy [kWh]" in s.columns):
            return {
                "Date": dt,
                "HHI (0-1)": float("nan"),
                "HHI (0-10000)": float("nan"),
                "CR1 (largest share)": float("nan"),
                "CR2 (top-2 share)": float("nan"),
                "Active sellers count (HHI)": 0,
                "Largest seller Agent ID (HHI)": "",
                "Largest seller Agent Type (HHI)": "",
                "Top-2 Agent IDs (HHI)": "",
                "Top-2 Agent Types (HHI)": "",
            }
        df = s[["Agent ID", "AgentType", "Energy [kWh]"]].copy()
        qty_col = "Energy [kWh]"
        type_col = "AgentType"

    df[qty_col] = df[qty_col].fillna(0.0)
    df = df[df[qty_col] > 0.0].copy()

    total_q = float(df[qty_col].sum())
    if total_q <= 0.0 or df.empty:
        return {
            "Date": dt,
            "HHI (0-1)": 0.0,
            "HHI (0-10000)": 0.0,
            "CR1 (largest share)": 0.0,
            "CR2 (top-2 share)": 0.0,
            "Active sellers count (HHI)": 0,
            "Largest seller Agent ID (HHI)": "",
            "Largest seller Agent Type (HHI)": "",
            "Top-2 Agent IDs (HHI)": "",
            "Top-2 Agent Types (HHI)": "",
        }

    df["share"] = df[qty_col] / total_q
    df["share_pct"] = df["share"] * 100.0

    hhi_0_1 = float((df["share"] ** 2).sum())
    hhi_0_10000 = float((df["share_pct"] ** 2).sum())

    df = df.sort_values("share", ascending=False)
    active_sellers = int(len(df))

    cr1 = float(df["share"].iloc[0]) if active_sellers >= 1 else 0.0
    cr2 = float(df["share"].iloc[:2].sum()) if active_sellers >= 2 else cr1

    largest_id = str(df["Agent ID"].iloc[0]) if active_sellers >= 1 else ""
    largest_type = str(df[type_col].iloc[0]) if active_sellers >= 1 else ""
    top2_ids_list = [str(x) for x in df["Agent ID"].iloc[:2].tolist()]
    top2_types_list = [str(x) for x in df[type_col].iloc[:2].tolist()]

    return {
        "Date": dt,
        "HHI (0-1)": hhi_0_1,
        "HHI (0-10000)": hhi_0_10000,
        "CR1 (largest share)": cr1,
        "CR2 (top-2 share)": cr2,
        "Active sellers count (HHI)": active_sellers,
        "Largest seller Agent ID (HHI)": largest_id,
        "Largest seller Agent Type (HHI)": largest_type,
        "Top-2 Agent IDs (HHI)": ",".join(top2_ids_list),
        "Top-2 Agent Types (HHI)": ",".join(top2_types_list),
    }


class HHIMonthlyAggregator:
    def __init__(self):
        self.m = {}
        self.y = {}

    def add(self, metrics: dict):
        from math import isfinite
        dt = metrics["Date"]
        Y, M = dt.year, dt.month
        key = (Y, M)

        rec = self.m.setdefault(key, {
            "sum_hhi": 0.0, "sum_hhi10000": 0.0,
            "sum_cr1": 0.0, "sum_cr2": 0.0,
            "sum_active": 0.0, "n": 0,
            "month_name": dt.strftime("%b"),
            "largest_id": Counter(), "largest_type": Counter(),
            "top2_id": Counter(), "top2_type": Counter(),
        })

        for k, src in [
            ("sum_hhi", "HHI (0-1)"),
            ("sum_hhi10000", "HHI (0-10000)"),
            ("sum_cr1", "CR1 (largest share)"),
            ("sum_cr2", "CR2 (top-2 share)"),
            ("sum_active", "Active sellers count (HHI)"),
        ]:
            v = float(metrics.get(src, float("nan")))
            rec[k] += (v if isfinite(v) else 0.0)
        rec["n"] += 1

        lid = str(metrics.get("Largest seller Agent ID (HHI)", "")).strip()
        ltype = str(metrics.get("Largest seller Agent Type (HHI)", "")).strip()
        if lid:
            rec["largest_id"][lid] += 1
        if ltype:
            rec["largest_type"][ltype] += 1

        ids = [x.strip() for x in str(metrics.get("Top-2 Agent IDs (HHI)", "")).split(",") if x.strip()]
        tys = [x.strip() for x in str(metrics.get("Top-2 Agent Types (HHI)", "")).split(",") if x.strip()]
        for x in ids:
            rec["top2_id"][x] += 1
        for x in tys:
            rec["top2_type"][x] += 1

        yrec = self.y.setdefault(Y, {
            "sum_hhi": 0.0, "sum_hhi10000": 0.0,
            "sum_cr1": 0.0, "sum_cr2": 0.0,
            "sum_active": 0.0, "n": 0,
            "largest_id": Counter(), "largest_type": Counter(),
            "top2_id": Counter(), "top2_type": Counter(),
        })
        for k, src in [
            ("sum_hhi", "HHI (0-1)"),
            ("sum_hhi10000", "HHI (0-10000)"),
            ("sum_cr1", "CR1 (largest share)"),
            ("sum_cr2", "CR2 (top-2 share)"),
            ("sum_active", "Active sellers count (HHI)"),
        ]:
            v = float(metrics.get(src, float("nan")))
            yrec[k] += (v if isfinite(v) else 0.0)
        yrec["n"] += 1

        if lid:
            yrec["largest_id"][lid] += 1
        if ltype:
            yrec["largest_type"][ltype] += 1
        for x in ids:
            yrec["top2_id"][x] += 1
        for x in tys:
            yrec["top2_type"][x] += 1

    def finish(self, fail_month_df: pd.DataFrame, fail_year_df: pd.DataFrame):
        m_rows = []
        for (Y, M), rec in sorted(self.m.items()):
            n = max(1, rec["n"])
            m_rows.append({
                "Year": Y, "Month": M, "MonthName": rec["month_name"],
                "HHI (0-1)": rec["sum_hhi"] / n,
                "HHI (0-10000)": rec["sum_hhi10000"] / n,
                "CR1 (largest share)": rec["sum_cr1"] / n,
                "CR2 (top-2 share)": rec["sum_cr2"] / n,
                "Active sellers count (HHI)": rec["sum_active"] / n,
                "Largest seller Agent ID (mode)": (rec["largest_id"].most_common(1)[0][0] if rec["largest_id"] else ""),
                "Largest seller Agent Type (mode)": (rec["largest_type"].most_common(1)[0][0] if rec["largest_type"] else ""),
                "Top-2 Agent IDs (mode)": ",".join([k for k, _ in rec["top2_id"].most_common(2)]),
                "Top-2 Agent Types (mode)": ",".join([k for k, _ in rec["top2_type"].most_common(2)]),
            })
        dfm = pd.DataFrame(m_rows).sort_values(["Year", "Month"])
        dfm = dfm.merge(fail_month_df, on=["Year", "Month"], how="left")
        dfm.to_csv("hhi_monthly_by_year.csv", sep=";", index=False)

        y_rows = []
        for Y, rec in sorted(self.y.items()):
            n = max(1, rec["n"])
            y_rows.append({
                "Year": Y,
                "HHI (0-1)": rec["sum_hhi"] / n,
                "HHI (0-10000)": rec["sum_hhi10000"] / n,
                "CR1 (largest share)": rec["sum_cr1"] / n,
                "CR2 (top-2 share)": rec["sum_cr2"] / n,
                "Active sellers count (HHI)": rec["sum_active"] / n,
                "Largest seller Agent ID (mode)": (rec["largest_id"].most_common(1)[0][0] if rec["largest_id"] else ""),
                "Largest seller Agent Type (mode)": (rec["largest_type"].most_common(1)[0][0] if rec["largest_type"] else ""),
                "Top-2 Agent IDs (mode)": ",".join([k for k, _ in rec["top2_id"].most_common(2)]),
                "Top-2 Agent Types (mode)": ",".join([k for k, _ in rec["top2_type"].most_common(2)]),
            })
        dfy = pd.DataFrame(y_rows)
        dfy = dfy.merge(fail_year_df, on=["Year"], how="left")
        dfy.to_csv("hhi_yearly_avg.csv", sep=";", index=False)


# ------------------------------
# Lerner Index helpers + aggregation
# ------------------------------

def _li_per_seller(results):
    agents = results.get("agents")
    if not isinstance(agents, pd.DataFrame):
        raise TypeError("results['agents'] must be a DataFrame for Lerner index.")

    df = agents.copy()

    if "Energy sold [kWh]" not in df.columns:
        raise KeyError("agents DataFrame missing 'Energy sold [kWh]'")
    df = df[df["Energy sold [kWh]"] > 0]

    price_col = "Nodal Price [€/kWh]"
    mc_col = "Bid price [€/kWh]"
    missing = [c for c in (price_col, mc_col) if c not in df.columns]
    if missing:
        raise KeyError(f"agents DataFrame missing columns needed for Lerner index: {missing}")

    df["LMP [€/kWh]"] = pd.to_numeric(df[price_col], errors="coerce")
    df["MC [€/kWh]"] = pd.to_numeric(df[mc_col], errors="coerce")

    with np.errstate(divide="ignore", invalid="ignore"):
        df["LI"] = np.where(
            df["LMP [€/kWh]"] != 0,
            (df["LMP [€/kWh]"] - df["MC [€/kWh]"]) / df["LMP [€/kWh]"],
            np.nan,
        )

    cols = ["Agent ID", "Agent Type", "Energy sold [kWh]", "LMP [€/kWh]", "MC [€/kWh]", "LI"]
    if "Node" in df.columns:
        cols.insert(2, "Node")
    return df[cols]


def _compute_li_metrics(results):
    dt = results["date"]

    try:
        per_seller = _li_per_seller(results)
    except Exception:
        logger.error("Failed to compute per-seller Lerner index.", exc_info=True)
        return {
            "Date": dt,
            "LI energy-weighted avg": float("nan"),
            "LI simple avg": float("nan"),
            "LI max": float("nan"),
            "LI min": float("nan"),
            "Sellers with LI>0": 0,
            "Sellers with LI>0.1": 0,
            "Seller count (Energy>0)": 0,
            "Max LI Agent ID": "",
            "Max LI Agent Type": "",
            "Min LI Agent ID": "",
            "Min LI Agent Type": "",
        }

    if per_seller.empty:
        return {
            "Date": dt,
            "LI energy-weighted avg": float("nan"),
            "LI simple avg": float("nan"),
            "LI max": float("nan"),
            "LI min": float("nan"),
            "Sellers with LI>0": 0,
            "Sellers with LI>0.1": 0,
            "Seller count (Energy>0)": 0,
            "Max LI Agent ID": "",
            "Max LI Agent Type": "",
            "Min LI Agent ID": "",
            "Min LI Agent Type": "",
        }

    energy = pd.to_numeric(per_seller["Energy sold [kWh]"], errors="coerce").fillna(0.0)
    li = pd.to_numeric(per_seller["LI"], errors="coerce")

    total_energy = float(energy.sum())
    li_energy_wavg = float(np.nansum(li * energy) / total_energy) if total_energy > 0 else float("nan")

    li_avg = float(li.mean()) if not li.empty else float("nan")
    li_max = float(li.max()) if not li.empty else float("nan")
    li_min = float(li.min()) if not li.empty else float("nan")
    sellers_pos = int((li > 0).sum())
    sellers_pos_10 = int((li > 0.1).sum())
    seller_count = int(per_seller.shape[0])

    try:
        idx_max = li.idxmax()
        idx_min = li.idxmin()
        max_id = per_seller.loc[idx_max, "Agent ID"]
        max_type = per_seller.loc[idx_max, "Agent Type"]
        min_id = per_seller.loc[idx_min, "Agent ID"]
        min_type = per_seller.loc[idx_min, "Agent Type"]
    except Exception:
        max_id = ""
        max_type = ""
        min_id = ""
        min_type = ""

    return {
        "Date": dt,
        "LI energy-weighted avg": li_energy_wavg,
        "LI simple avg": li_avg,
        "LI max": li_max,
        "LI min": li_min,
        "Sellers with LI>0": sellers_pos,
        "Sellers with LI>0.1": sellers_pos_10,
        "Seller count (Energy>0)": seller_count,
        "Max LI Agent ID": max_id,
        "Max LI Agent Type": max_type,
        "Min LI Agent ID": min_id,
        "Min LI Agent Type": min_type,
    }


class LIMonthlyAggregator:
    def __init__(self):
        self.m = {}
        self.y = {}

    def add(self, metrics: dict):
        from math import isfinite

        dt = metrics["Date"]
        Y, M = dt.year, dt.month
        key = (Y, M)

        rec = self.m.setdefault(key, {
            "sum_li_ewa": 0.0, "sum_li_avg": 0.0, "sum_li_max": 0.0, "sum_li_min": 0.0,
            "sum_pos": 0.0, "sum_pos10": 0.0, "sum_count": 0.0,
            "n": 0,
            "month_name": dt.strftime("%b"),
            "max_id": Counter(), "max_type": Counter(),
            "min_id": Counter(), "min_type": Counter(),
        })

        for k, src in [
            ("sum_li_ewa", "LI energy-weighted avg"),
            ("sum_li_avg", "LI simple avg"),
            ("sum_li_max", "LI max"),
            ("sum_li_min", "LI min"),
            ("sum_pos", "Sellers with LI>0"),
            ("sum_pos10", "Sellers with LI>0.1"),
            ("sum_count", "Seller count (Energy>0)"),
        ]:
            v = float(metrics.get(src, float("nan")))
            rec[k] += (v if isfinite(v) else 0.0)
        rec["n"] += 1

        max_id = str(metrics.get("Max LI Agent ID", "")).strip()
        max_type = str(metrics.get("Max LI Agent Type", "")).strip()
        min_id = str(metrics.get("Min LI Agent ID", "")).strip()
        min_type = str(metrics.get("Min LI Agent Type", "")).strip()
        if max_id:
            rec["max_id"][max_id] += 1
        if max_type:
            rec["max_type"][max_type] += 1
        if min_id:
            rec["min_id"][min_id] += 1
        if min_type:
            rec["min_type"][min_type] += 1

        yrec = self.y.setdefault(Y, {
            "sum_li_ewa": 0.0, "sum_li_avg": 0.0, "sum_li_max": 0.0, "sum_li_min": 0.0,
            "sum_pos": 0.0, "sum_pos10": 0.0, "sum_count": 0.0,
            "n": 0,
            "max_id": Counter(), "max_type": Counter(),
            "min_id": Counter(), "min_type": Counter(),
        })
        for k, src in [
            ("sum_li_ewa", "LI energy-weighted avg"),
            ("sum_li_avg", "LI simple avg"),
            ("sum_li_max", "LI max"),
            ("sum_li_min", "LI min"),
            ("sum_pos", "Sellers with LI>0"),
            ("sum_pos10", "Sellers with LI>0.1"),
            ("sum_count", "Seller count (Energy>0)"),
        ]:
            v = float(metrics.get(src, float("nan")))
            yrec[k] += (v if isfinite(v) else 0.0)
        yrec["n"] += 1

        if max_id:
            yrec["max_id"][max_id] += 1
        if max_type:
            yrec["max_type"][max_type] += 1
        if min_id:
            yrec["min_id"][min_id] += 1
        if min_type:
            yrec["min_type"][min_type] += 1

    def finish(self, fail_month_df: pd.DataFrame, fail_year_df: pd.DataFrame):
        m_rows = []
        for (Y, M), rec in sorted(self.m.items()):
            n = max(1, rec["n"])
            m_rows.append({
                "Year": Y, "Month": M, "MonthName": rec["month_name"],
                "LI energy-weighted avg": rec["sum_li_ewa"] / n,
                "LI simple avg": rec["sum_li_avg"] / n,
                "LI max": rec["sum_li_max"] / n,
                "LI min": rec["sum_li_min"] / n,
                "Sellers with LI>0": rec["sum_pos"] / n,
                "Sellers with LI>0.1": rec["sum_pos10"] / n,
                "Seller count (Energy>0)": rec["sum_count"] / n,
                "Max LI Agent ID (mode)": (rec["max_id"].most_common(1)[0][0] if rec["max_id"] else ""),
                "Max LI Agent Type (mode)": (rec["max_type"].most_common(1)[0][0] if rec["max_type"] else ""),
                "Min LI Agent ID (mode)": (rec["min_id"].most_common(1)[0][0] if rec["min_id"] else ""),
                "Min LI Agent Type (mode)": (rec["min_type"].most_common(1)[0][0] if rec["min_type"] else ""),
            })
        dfm = pd.DataFrame(m_rows).sort_values(["Year", "Month"])
        dfm = dfm.merge(fail_month_df, on=["Year", "Month"], how="left")
        dfm.to_csv("li_monthly_by_year.csv", sep=";", index=False)

        y_rows = []
        for Y, rec in sorted(self.y.items()):
            n = max(1, rec["n"])
            y_rows.append({
                "Year": Y,
                "LI energy-weighted avg": rec["sum_li_ewa"] / n,
                "LI simple avg": rec["sum_li_avg"] / n,
                "LI max": rec["sum_li_max"] / n,
                "LI min": rec["sum_li_min"] / n,
                "Sellers with LI>0": rec["sum_pos"] / n,
                "Sellers with LI>0.1": rec["sum_pos10"] / n,
                "Seller count (Energy>0)": rec["sum_count"] / n,
                "Max LI Agent ID (mode)": (rec["max_id"].most_common(1)[0][0] if rec["max_id"] else ""),
                "Max LI Agent Type (mode)": (rec["max_type"].most_common(1)[0][0] if rec["max_type"] else ""),
                "Min LI Agent ID (mode)": (rec["min_id"].most_common(1)[0][0] if rec["min_id"] else ""),
                "Min LI Agent Type (mode)": (rec["min_type"].most_common(1)[0][0] if rec["min_type"] else ""),
            })
        dfy = pd.DataFrame(y_rows)
        dfy = dfy.merge(fail_year_df, on=["Year"], how="left")
        dfy.to_csv("li_yearly_avg.csv", sep=";", index=False)


# ------------------------------
# Optional per-timestep writers (unchanged, omitted for brevity)
# ------------------------------

class RSIMetricsWriter:
    def __init__(self, base_filename="data_results_rsi"):
        self.base_filename = base_filename
        self.file_index = 0
        self.current_file = self._open_new_file()
        self.current_entry_count = 0

    def _open_new_file(self):
        filename = f"{self.base_filename}_{self.file_index}.csv"
        return open(filename, "w", encoding="utf-8", newline="")

    def write_rsi(self, results):
        try:
            dt = results["date"]
            if dt.day == 1 and dt.hour == 0 and dt.minute == 0 and dt.second == 0:
                self.current_file.close()
                self.file_index += 1
                self.current_file = self._open_new_file()
                self.current_entry_count = 0

            demand = _rsi_get_pivotal_demand(results, prefer_fixed=True)
            capacities = _rsi_derive_capacities_by_seller(results, seller_col="Agent ID")
            per_seller = _rsi_per_seller(capacities, demand)

            rsi_min = per_seller[0]["RSI"] if per_seller else float("inf")
            by_cap = sorted(capacities.items(), key=lambda kv: kv[1], reverse=True)
            largest = [by_cap[0][0]] if by_cap else []
            top2 = [g for g, _ in by_cap[:2]]
            rsi_big1 = _rsi_for_subset(capacities, demand, largest) if largest else float("inf")
            rsi_top2 = _rsi_for_subset(capacities, demand, top2) if len(top2) == 2 else float("inf")
            pivotal_count = sum(1 for r in per_seller if r["RSI"] < 1.0)

            entry = pd.DataFrame([[
                dt.strftime("%d.%m.%Y %H:%M"),
                rsi_min,
                rsi_big1,
                rsi_top2,
                pivotal_count,
                (largest[0] if largest else ""),
                ",".join(map(str, top2)) if len(top2) else ""
            ]], columns=[
                "Date",
                "RSI min (all sellers)",
                "RSI (largest seller)",
                "RSI (top-2 sellers)",
                "Pivotal sellers count",
                "Largest seller Agent ID",
                "Top-2 Agent IDs (by capacity)"
            ])

            if self.current_entry_count == 0:
                self.current_file.write(";".join(entry.columns) + "\n")
                self.current_entry_count += 1

            self.current_file.write(";".join(map(str, entry.loc[0].tolist())) + "\n")

        except Exception:
            logger.error("Error writing RSI entry", exc_info=True)

    def close(self):
        if self.current_file:
            self.current_file.close()


class HHIMetricsWriter:
    def __init__(self, base_filename="data_results_hhi"):
        self.base_filename = base_filename
        self.file_index = 0
        self.current_file = self._open_new_file()
        self.current_entry_count = 0

    def _open_new_file(self):
        filename = f"{self.base_filename}_{self.file_index}.csv"
        return open(filename, "w", encoding="utf-8", newline="")

    def write_hhi(self, results):
        try:
            dt = results["date"]
            if dt.day == 1 and dt.hour == 0 and dt.minute == 0 and dt.second == 0:
                self.current_file.close()
                self.file_index += 1
                self.current_file = self._open_new_file()
                self.current_entry_count = 0

            metrics = _compute_hhi_metrics(results)

            entry = pd.DataFrame([[
                dt.strftime("%d.%m.%Y %H:%M"),
                metrics["HHI (0-1)"],
                metrics["HHI (0-10000)"],
                metrics["CR1 (largest share)"],
                metrics["CR2 (top-2 share)"],
                metrics["Active sellers count (HHI)"],
                metrics["Largest seller Agent ID (HHI)"],
                metrics["Largest seller Agent Type (HHI)"],
                metrics["Top-2 Agent IDs (HHI)"],
                metrics["Top-2 Agent Types (HHI)"],
            ]], columns=[
                "Date",
                "HHI (0-1)",
                "HHI (0-10000)",
                "CR1 (largest share)",
                "CR2 (top-2 share)",
                "Active sellers count (HHI)",
                "Largest seller Agent ID (HHI)",
                "Largest seller Agent Type (HHI)",
                "Top-2 Agent IDs (HHI)",
                "Top-2 Agent Types (HHI)",
            ])

            if self.current_entry_count == 0:
                self.current_file.write(";".join(entry.columns) + "\n")
                self.current_entry_count += 1

            self.current_file.write(";".join(map(str, entry.loc[0].tolist())) + "\n")

        except Exception:
            logger.error("Error writing HHI entry", exc_info=True)

    def close(self):
        if self.current_file:
            self.current_file.close()


class LIMetricsWriter:
    def __init__(self, base_filename="data_results_li"):
        self.base_filename = base_filename
        self.file_index = 0
        self.current_file = self._open_new_file()
        self.current_entry_count = 0

    def _open_new_file(self):
        filename = f"{self.base_filename}_{self.file_index}.csv"
        return open(filename, "w", encoding="utf-8", newline="")

    def write_li(self, results):
        try:
            dt = results["date"]
            if dt.day == 1 and dt.hour == 0 and dt.minute == 0 and dt.second == 0:
                self.current_file.close()
                self.file_index += 1
                self.current_file = self._open_new_file()
                self.current_entry_count = 0

            metrics = _compute_li_metrics(results)

            entry = pd.DataFrame([[
                dt.strftime("%d.%m.%Y %H:%M"),
                metrics["LI energy-weighted avg"],
                metrics["LI simple avg"],
                metrics["LI max"],
                metrics["LI min"],
                metrics["Sellers with LI>0"],
                metrics["Sellers with LI>0.1"],
                metrics["Seller count (Energy>0)"],
                metrics["Max LI Agent ID"],
                metrics["Max LI Agent Type"],
                metrics["Min LI Agent ID"],
                metrics["Min LI Agent Type"],
            ]], columns=[
                "Date",
                "LI energy-weighted avg",
                "LI simple avg",
                "LI max",
                "LI min",
                "Sellers with LI>0",
                "Sellers with LI>0.1",
                "Seller count (Energy>0)",
                "Max LI Agent ID",
                "Max LI Agent Type",
                "Min LI Agent ID",
                "Min LI Agent Type",
            ])

            if self.current_entry_count == 0:
                self.current_file.write(";".join(entry.columns) + "\n")
                self.current_entry_count += 1

            self.current_file.write(";".join(map(str, entry.loc[0].tolist())) + "\n")

        except Exception:
            logger.error("Error writing Lerner (LI) entry", exc_info=True)

    def close(self):
        if self.current_file:
            self.current_file.close()


# ------------------------------
# Main run
# ------------------------------

def _end_date_plus_years(start, years: int):
    try:
        return start.replace(year=start.year + years, hour=23, minute=59, second=59, microsecond=0)
    except ValueError:
        return start + timedelta(days=365 * years)


def main():
    writer = EntryWriter() if ENABLE_KPI_TIMESTEP else None
    rsi_writer = RSIMetricsWriter() if ENABLE_RSI_TIMESTEP else None
    hhi_writer = HHIMetricsWriter() if ENABLE_HHI_TIMESTEP else None
    li_writer = LIMetricsWriter() if ENABLE_LI_TIMESTEP else None

    rsi_monthly = RSIMonthlyAggregator()
    hhi_monthly = HHIMonthlyAggregator()
    li_monthly = LIMonthlyAggregator()

    failstats = FailureStats()

    END = _end_date_plus_years(model.current_date, SIM_YEARS)
    logger.info("Simulation start: %s | target end: %s | timestep: %s",
                model.current_date, END, getattr(model, "timestep", None))

    n = 0
    ok_steps = 0
    fail_steps = 0
    last_good_result = None

    while model.current_date < END:
        prev_date = model.current_date
        try:
            model.step()
            result = model.results[int(model.stepcount)]
            dt = result.get("date", model.current_date)

            if isinstance(result.get("supply"), pd.DataFrame):
                if writer:
                    writer.write_entry(result)
                if rsi_writer:
                    rsi_writer.write_rsi(result)
                if hhi_writer:
                    hhi_writer.write_hhi(result)
                if li_writer:
                    li_writer.write_li(result)

                rsi_monthly.add(_compute_rsi_metrics(result))
                hhi_monthly.add(_compute_hhi_metrics(result))
                li_monthly.add(_compute_li_metrics(result))

                last_good_result = result
                ok_steps += 1
                failstats.record(dt, ok=True, filled=False)
            else:
                logger.error("Bad result object at %s — skipping write.", model.current_date)
                ok_steps += 1
                failstats.record(model.current_date, ok=True, filled=False)

        except Exception:
            fail_steps += 1

            # advance time even on failure
            model.stepcount += 1
            model.current_date += model.timestep
            dt = model.current_date

            filled_used = False
            if RSI_FILL_ON_FAILURE and last_good_result is not None:
                fake = dict(last_good_result)
                fake["date"] = dt
                try:
                    rsi_monthly.add(_compute_rsi_metrics(fake))
                    hhi_monthly.add(_compute_hhi_metrics(fake))
                    li_monthly.add(_compute_li_metrics(fake))
                    logger.warning("RSI/HHI/LI filled using last snapshot for %s", dt)
                    filled_used = True
                except Exception:
                    logger.error("RSI/HHI/LI fill failed at %s", dt, exc_info=True)

            failstats.record(dt, ok=False, filled=filled_used)

            logger.error("model.step() failed at %s (ok=%d, fail=%d, streak=%d, max_streak=%d).",
                         prev_date, ok_steps, fail_steps,
                         failstats.consecutive_fail, failstats.observed_max_fail_streak,
                         exc_info=True)

            if STOP_ON_FAIL_STREAK and failstats.consecutive_fail >= MAX_FAIL_STREAK:
                logger.error("Stopping due to MAX_FAIL_STREAK limit: %d", MAX_FAIL_STREAK)
                break

        if model.current_date == prev_date:
            logger.warning("Date did not advance; forcing +timestep from %s", prev_date)
            model.current_date += model.timestep

        if n % 1000 == 0:
            logger.info("Progress: step %d | date %s (ok=%d, fail=%d, streak=%d, max_streak=%d)",
                        n, model.current_date, ok_steps, fail_steps,
                        failstats.consecutive_fail, failstats.observed_max_fail_streak)
        n += 1

    if writer:
        writer.close()
    if rsi_writer:
        rsi_writer.close()
    if hhi_writer:
        hhi_writer.close()
    if li_writer:
        li_writer.close()

    fail_month_df = failstats.month_df()
    fail_year_df = failstats.year_df()

    rsi_monthly.finish(fail_month_df, fail_year_df)
    hhi_monthly.finish(fail_month_df, fail_year_df)
    li_monthly.finish(fail_month_df, fail_year_df)

    pd.DataFrame([{
        "ok_steps": ok_steps,
        "fail_steps": fail_steps,
        "observed_max_fail_streak": failstats.observed_max_fail_streak,
        "max_fail_streak_limit": MAX_FAIL_STREAK,
        "stop_on_fail_streak": STOP_ON_FAIL_STREAK,
        "ended_at": model.current_date,
        "target_end": END,
    }]).to_csv("run_summary.csv", sep=";", index=False)

    fail_month_df.to_csv("failures_monthly.csv", sep=";", index=False)
    fail_year_df.to_csv("failures_yearly.csv", sep=";", index=False)

    logger.info("Done. Wrote KPI CSVs + run_summary.csv + failures_monthly.csv + failures_yearly.csv")


if __name__ == "__main__":
    main()
