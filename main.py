# -*- coding: utf-8 -*-
"""
Created on Wed Oct  4 13:44:41 2023
@autor: mjulschm
"""

from mpi4py import MPI
import gc
import pandas as pd
import numpy as np
import time
import argparse
from datetime import datetime, timezone
from collections import Counter
import os
import sys
import math
import logging

import os
import numpy as np
import pandas as pd
from collections import defaultdict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from mpi4py import MPI
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
except ImportError:
    comm = None
    rank = 0
    size = 1


def month_add(dt, months):
    y = dt.year + (dt.month - 1 + months) // 12
    m = (dt.month - 1 + months) % 12 + 1
    return dt.replace(year=y, month=m, day=1)


# =========================
# RSI HELPERS
# =========================

def _rsi_get_pivotal_demand(results):
    dmd = results.get("demand")
    if not isinstance(dmd, pd.DataFrame) or dmd.empty:
        return 0.0

    if "Energy [kWh]" in dmd.columns:
        return float(dmd["Energy [kWh]"].sum())

    return 0.0


def _rsi_derive_capacities_by_seller(results, seller_col="Agent ID"):
    s = results.get("supply")
    if not isinstance(s, pd.DataFrame) or s.empty:
        return {}

    if seller_col not in s.columns:
        return {}

    if "Energy [kWh]" not in s.columns:
        return {}

    # Cleared supply energy used as proxy for seller capacity
    caps = s.groupby(seller_col)["Energy [kWh]"].sum()
    return {k: float(v) for k, v in caps.items()}


def _rsi_per_seller(capacities, demand_kWh):
    total_cap = float(sum(capacities.values()))
    rows = []

    for seller, cap in capacities.items():
        if demand_kWh > 0:
            rsi = (total_cap - float(cap)) / demand_kWh
        else:
            rsi = float("inf")

        rows.append({
            "Seller": seller,
            "RSI": rsi,
            "Pivotal(<1)": rsi < 1.0
        })

    rows.sort(key=lambda r: r["RSI"])
    return rows


def _rsi_for_subset(capacities, demand_kWh, subset):
    if demand_kWh <= 0:
        return float("inf")

    total_cap = float(sum(capacities.values()))
    cap_subset = float(sum(capacities.get(s, 0.0) for s in subset)) if subset else 0.0
    return (total_cap - cap_subset) / demand_kWh


def _compute_rsi_metrics(results, current_date):
    demand = _rsi_get_pivotal_demand(results)
    capacities = _rsi_derive_capacities_by_seller(results, seller_col="Agent ID")
    per_seller = _rsi_per_seller(capacities, demand)

    if not capacities or not per_seller:
        return {
            "Date": current_date,
            "RSI min (all sellers)": float("nan"),
            "RSI (largest seller)": float("nan"),
            "RSI (top-2 sellers)": float("nan"),
            "Pivotal sellers count": 0,
            "Largest seller Agent ID": "",
            "Largest seller Agent Type": "",
            "Top-2 Agent IDs (by capacity)": "",
            "Top-2 Agent Types (by capacity)": "",
            "_top2_ids_list": [],
            "_top2_types_list": []
        }

    by_cap = sorted(capacities.items(), key=lambda kv: kv[1], reverse=True)
    largest = [by_cap[0][0]] if by_cap else []
    top2 = [g for g, _ in by_cap[:2]]

    atype_map = {}
    sup = results.get("supply")
    if isinstance(sup, pd.DataFrame) and "Agent Type" in sup.columns and "Agent ID" in sup.columns:
        tmp = sup[["Agent ID", "Agent Type"]].dropna().drop_duplicates(subset=["Agent ID"])
        atype_map = dict(zip(tmp["Agent ID"].astype(str), tmp["Agent Type"]))
    elif isinstance(sup, pd.DataFrame) and "AgentType" in sup.columns and "Agent ID" in sup.columns:
        tmp = sup[["Agent ID", "AgentType"]].dropna().drop_duplicates(subset=["Agent ID"])
        atype_map = dict(zip(tmp["Agent ID"].astype(str), tmp["AgentType"]))

    largest_id = str(largest[0]) if largest else ""
    top2_ids_list = [str(x) for x in top2]
    largest_type = atype_map.get(largest_id, "")
    top2_types_list = [atype_map.get(x, "") for x in top2_ids_list]

    return {
        "Date": current_date,
        "RSI min (all sellers)": per_seller[0]["RSI"],
        "RSI (largest seller)": _rsi_for_subset(capacities, demand, largest),
        "RSI (top-2 sellers)": _rsi_for_subset(capacities, demand, top2) if len(top2) == 2 else float("nan"),
        "Pivotal sellers count": sum(1 for r in per_seller if r["RSI"] < 1.0),
        "Largest seller Agent ID": largest_id,
        "Largest seller Agent Type": largest_type,
        "Top-2 Agent IDs (by capacity)": ",".join(top2_ids_list),
        "Top-2 Agent Types (by capacity)": ",".join(top2_types_list),
        "_top2_ids_list": top2_ids_list,
        "_top2_types_list": top2_types_list,
    }


# =========================
# RSI MONTHLY / YEARLY AGGREGATOR
# =========================

class RSIMonthlyAggregator:
    def __init__(self):
        self.month_data = {}
        self.year_data = {}

    def add(self, metrics):
        dt = metrics["Date"]
        y, m = dt.year, dt.month
        mkey = (y, m)

        if mkey not in self.month_data:
            self.month_data[mkey] = {
                "sum_min": 0.0,
                "sum_big1": 0.0,
                "sum_top2": 0.0,
                "sum_piv": 0.0,
                "count": 0,
                "largest_ids": Counter(),
                "largest_types": Counter(),
                "top2_ids": Counter(),
                "top2_types": Counter(),
                "month_name": dt.strftime("%b")
            }

        rec = self.month_data[mkey]

        if pd.notna(metrics["RSI min (all sellers)"]):
            rec["sum_min"] += metrics["RSI min (all sellers)"]
        if pd.notna(metrics["RSI (largest seller)"]):
            rec["sum_big1"] += metrics["RSI (largest seller)"]
        if pd.notna(metrics["RSI (top-2 sellers)"]):
            rec["sum_top2"] += metrics["RSI (top-2 sellers)"]

        rec["sum_piv"] += metrics["Pivotal sellers count"]
        rec["count"] += 1

        if metrics["Largest seller Agent ID"]:
            rec["largest_ids"][metrics["Largest seller Agent ID"]] += 1
        if metrics["Largest seller Agent Type"]:
            rec["largest_types"][metrics["Largest seller Agent Type"]] += 1

        for x in metrics["_top2_ids_list"]:
            if x:
                rec["top2_ids"][x] += 1
        for x in metrics["_top2_types_list"]:
            if x:
                rec["top2_types"][x] += 1

        if y not in self.year_data:
            self.year_data[y] = {
                "sum_min": 0.0,
                "sum_big1": 0.0,
                "sum_top2": 0.0,
                "sum_piv": 0.0,
                "count": 0,
                "largest_ids": Counter(),
                "largest_types": Counter(),
                "top2_ids": Counter(),
                "top2_types": Counter()
            }

        yrec = self.year_data[y]

        if pd.notna(metrics["RSI min (all sellers)"]):
            yrec["sum_min"] += metrics["RSI min (all sellers)"]
        if pd.notna(metrics["RSI (largest seller)"]):
            yrec["sum_big1"] += metrics["RSI (largest seller)"]
        if pd.notna(metrics["RSI (top-2 sellers)"]):
            yrec["sum_top2"] += metrics["RSI (top-2 sellers)"]

        yrec["sum_piv"] += metrics["Pivotal sellers count"]
        yrec["count"] += 1

        if metrics["Largest seller Agent ID"]:
            yrec["largest_ids"][metrics["Largest seller Agent ID"]] += 1
        if metrics["Largest seller Agent Type"]:
            yrec["largest_types"][metrics["Largest seller Agent Type"]] += 1

        for x in metrics["_top2_ids_list"]:
            if x:
                yrec["top2_ids"][x] += 1
        for x in metrics["_top2_types_list"]:
            if x:
                yrec["top2_types"][x] += 1

    def write_outputs(self, output_dir, combined_identifier):
        month_rows = []
        for (y, m), rec in sorted(self.month_data.items()):
            n = max(rec["count"], 1)
            month_rows.append({
                "Year": y,
                "Month": m,
                "MonthName": rec["month_name"],
                "RSI min (all sellers)": rec["sum_min"] / n,
                "RSI (largest seller)": rec["sum_big1"] / n,
                "RSI (top-2 sellers)": rec["sum_top2"] / n,
                "Pivotal sellers count": rec["sum_piv"] / n,
                "Largest seller Agent ID": rec["largest_ids"].most_common(1)[0][0] if rec["largest_ids"] else "",
                "Largest seller Agent Type": rec["largest_types"].most_common(1)[0][0] if rec["largest_types"] else "",
                "Top-2 Agent IDs (by capacity)": ",".join([k for k, _ in rec["top2_ids"].most_common(2)]),
                "Top-2 Agent Types (by capacity)": ",".join([k for k, _ in rec["top2_types"].most_common(2)])
            })

        year_rows = []
        for y, rec in sorted(self.year_data.items()):
            n = max(rec["count"], 1)
            year_rows.append({
                "Year": y,
                "RSI min (all sellers)": rec["sum_min"] / n,
                "RSI (largest seller)": rec["sum_big1"] / n,
                "RSI (top-2 sellers)": rec["sum_top2"] / n,
                "Pivotal sellers count": rec["sum_piv"] / n,
                "Largest seller Agent ID": rec["largest_ids"].most_common(1)[0][0] if rec["largest_ids"] else "",
                "Largest seller Agent Type": rec["largest_types"].most_common(1)[0][0] if rec["largest_types"] else "",
                "Top-2 Agent IDs (by capacity)": ",".join([k for k, _ in rec["top2_ids"].most_common(2)]),
                "Top-2 Agent Types (by capacity)": ",".join([k for k, _ in rec["top2_types"].most_common(2)])
            })

        pd.DataFrame(month_rows).to_csv(
            os.path.join(output_dir, f"rsi_monthly_by_year_{combined_identifier}.csv"),
            sep=";",
            index=False
        )

        pd.DataFrame(year_rows).to_csv(
            os.path.join(output_dir, f"rsi_yearly_avg_{combined_identifier}.csv"),
            sep=";",
            index=False
        )


# =========================
# HHI HELPERS
# =========================

def _compute_hhi_metrics(results, current_date):
    dt = current_date

    ag = results.get("agents")
    if isinstance(ag, pd.DataFrame) and "Agent ID" in ag.columns and "Energy sold [kWh]" in ag.columns:
        type_col = "Agent Type" if "Agent Type" in ag.columns else None
        cols = ["Agent ID", "Energy sold [kWh]"] + ([type_col] if type_col else [])
        df = ag[cols].copy()
        qty_col = "Energy sold [kWh]"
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

        if "AgentType" in s.columns:
            type_col = "AgentType"
        elif "Agent Type" in s.columns:
            type_col = "Agent Type"
        else:
            type_col = None

        cols = ["Agent ID", "Energy [kWh]"] + ([type_col] if type_col else [])
        df = s[cols].copy()
        qty_col = "Energy [kWh]"

    df[qty_col] = pd.to_numeric(df[qty_col], errors="coerce").fillna(0.0)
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
    largest_type = str(df[type_col].iloc[0]) if (active_sellers >= 1 and type_col) else ""
    top2_ids_list = [str(x) for x in df["Agent ID"].iloc[:2].tolist()]
    top2_types_list = [str(x) for x in df[type_col].iloc[:2].tolist()] if type_col else []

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
        self.month_data = {}
        self.year_data = {}

    def add(self, metrics):
        dt = metrics["Date"]
        y, m = dt.year, dt.month
        mkey = (y, m)

        if mkey not in self.month_data:
            self.month_data[mkey] = {
                "sum_hhi": 0.0,
                "sum_hhi10000": 0.0,
                "sum_cr1": 0.0,
                "sum_cr2": 0.0,
                "sum_active": 0.0,
                "count": 0,
                "largest_ids": Counter(),
                "largest_types": Counter(),
                "top2_ids": Counter(),
                "top2_types": Counter(),
                "month_name": dt.strftime("%b")
            }

        rec = self.month_data[mkey]

        for src, key in [
            ("HHI (0-1)", "sum_hhi"),
            ("HHI (0-10000)", "sum_hhi10000"),
            ("CR1 (largest share)", "sum_cr1"),
            ("CR2 (top-2 share)", "sum_cr2"),
            ("Active sellers count (HHI)", "sum_active"),
        ]:
            if pd.notna(metrics[src]):
                rec[key] += metrics[src]

        rec["count"] += 1

        if metrics["Largest seller Agent ID (HHI)"]:
            rec["largest_ids"][metrics["Largest seller Agent ID (HHI)"]] += 1
        if metrics["Largest seller Agent Type (HHI)"]:
            rec["largest_types"][metrics["Largest seller Agent Type (HHI)"]] += 1

        for x in [i.strip() for i in metrics["Top-2 Agent IDs (HHI)"].split(",") if i.strip()]:
            rec["top2_ids"][x] += 1
        for x in [i.strip() for i in metrics["Top-2 Agent Types (HHI)"].split(",") if i.strip()]:
            rec["top2_types"][x] += 1

        if y not in self.year_data:
            self.year_data[y] = {
                "sum_hhi": 0.0,
                "sum_hhi10000": 0.0,
                "sum_cr1": 0.0,
                "sum_cr2": 0.0,
                "sum_active": 0.0,
                "count": 0,
                "largest_ids": Counter(),
                "largest_types": Counter(),
                "top2_ids": Counter(),
                "top2_types": Counter()
            }

        yrec = self.year_data[y]

        for src, key in [
            ("HHI (0-1)", "sum_hhi"),
            ("HHI (0-10000)", "sum_hhi10000"),
            ("CR1 (largest share)", "sum_cr1"),
            ("CR2 (top-2 share)", "sum_cr2"),
            ("Active sellers count (HHI)", "sum_active"),
        ]:
            if pd.notna(metrics[src]):
                yrec[key] += metrics[src]

        yrec["count"] += 1

        if metrics["Largest seller Agent ID (HHI)"]:
            yrec["largest_ids"][metrics["Largest seller Agent ID (HHI)"]] += 1
        if metrics["Largest seller Agent Type (HHI)"]:
            yrec["largest_types"][metrics["Largest seller Agent Type (HHI)"]] += 1

        for x in [i.strip() for i in metrics["Top-2 Agent IDs (HHI)"].split(",") if i.strip()]:
            yrec["top2_ids"][x] += 1
        for x in [i.strip() for i in metrics["Top-2 Agent Types (HHI)"].split(",") if i.strip()]:
            yrec["top2_types"][x] += 1

    def write_outputs(self, output_dir, combined_identifier):
        month_rows = []
        for (y, m), rec in sorted(self.month_data.items()):
            n = max(rec["count"], 1)
            month_rows.append({
                "Year": y,
                "Month": m,
                "MonthName": rec["month_name"],
                "HHI (0-1)": rec["sum_hhi"] / n,
                "HHI (0-10000)": rec["sum_hhi10000"] / n,
                "CR1 (largest share)": rec["sum_cr1"] / n,
                "CR2 (top-2 share)": rec["sum_cr2"] / n,
                "Active sellers count (HHI)": rec["sum_active"] / n,
                "Largest seller Agent ID (mode)": rec["largest_ids"].most_common(1)[0][0] if rec["largest_ids"] else "",
                "Largest seller Agent Type (mode)": rec["largest_types"].most_common(1)[0][0] if rec["largest_types"] else "",
                "Top-2 Agent IDs (mode)": ",".join([k for k, _ in rec["top2_ids"].most_common(2)]),
                "Top-2 Agent Types (mode)": ",".join([k for k, _ in rec["top2_types"].most_common(2)])
            })

        year_rows = []
        for y, rec in sorted(self.year_data.items()):
            n = max(rec["count"], 1)
            year_rows.append({
                "Year": y,
                "HHI (0-1)": rec["sum_hhi"] / n,
                "HHI (0-10000)": rec["sum_hhi10000"] / n,
                "CR1 (largest share)": rec["sum_cr1"] / n,
                "CR2 (top-2 share)": rec["sum_cr2"] / n,
                "Active sellers count (HHI)": rec["sum_active"] / n,
                "Largest seller Agent ID (mode)": rec["largest_ids"].most_common(1)[0][0] if rec["largest_ids"] else "",
                "Largest seller Agent Type (mode)": rec["largest_types"].most_common(1)[0][0] if rec["largest_types"] else "",
                "Top-2 Agent IDs (mode)": ",".join([k for k, _ in rec["top2_ids"].most_common(2)]),
                "Top-2 Agent Types (mode)": ",".join([k for k, _ in rec["top2_types"].most_common(2)])
            })

        pd.DataFrame(month_rows).to_csv(
            os.path.join(output_dir, f"hhi_monthly_by_year_{combined_identifier}.csv"),
            sep=";",
            index=False
        )

        pd.DataFrame(year_rows).to_csv(
            os.path.join(output_dir, f"hhi_yearly_avg_{combined_identifier}.csv"),
            sep=";",
            index=False
        )


# =========================
# LI HELPERS
# =========================

def _li_per_seller(results, market_price):
    agents = results.get("agents")
    if not isinstance(agents, pd.DataFrame):
        raise TypeError("results['agents'] must be a DataFrame for Lerner index.")

    df = agents.copy()

    if "Energy sold [kWh]" not in df.columns:
        raise KeyError("agents DataFrame missing 'Energy sold [kWh]'")

    df = df[df["Energy sold [kWh]"] > 0].copy()

    if df.empty:
        type_col = "Agent Type" if "Agent Type" in df.columns else ("AgentType" if "AgentType" in df.columns else None)
        cols = ["Agent ID", "Energy sold [kWh]", "LMP [€/kWh]", "MC [€/kWh]", "LI"]
        if type_col:
            cols.insert(1, type_col)
        if "Node" in df.columns:
            cols.insert(2 if type_col else 1, "Node")
        out = pd.DataFrame(columns=cols)
        if type_col and type_col != "Agent Type":
            out = out.rename(columns={type_col: "Agent Type"})
        elif not type_col and "Agent Type" not in out.columns:
            out["Agent Type"] = pd.Series(dtype="object")
        return out

    mc_col = "ask price [€/kWh]"
    if mc_col not in df.columns:
        raise KeyError(f"agents DataFrame missing column needed for Lerner index: '{mc_col}'")

    df["LMP [€/kWh]"] = pd.to_numeric(market_price, errors="coerce")
    df["MC [€/kWh]"] = pd.to_numeric(df[mc_col], errors="coerce")

    with np.errstate(divide="ignore", invalid="ignore"):
        df["LI"] = np.where(
            df["LMP [€/kWh]"] != 0,
            (df["LMP [€/kWh]"] - df["MC [€/kWh]"]) / df["LMP [€/kWh]"],
            np.nan,
        )

    type_col = "Agent Type" if "Agent Type" in df.columns else ("AgentType" if "AgentType" in df.columns else None)

    cols = ["Agent ID", "Energy sold [kWh]", "LMP [€/kWh]", "MC [€/kWh]", "LI"]
    if type_col:
        cols.insert(1, type_col)
    if "Node" in df.columns:
        cols.insert(2 if type_col else 1, "Node")

    out = df[cols].copy()
    if type_col and type_col != "Agent Type":
        out = out.rename(columns={type_col: "Agent Type"})
    elif not type_col:
        out["Agent Type"] = ""

    return out


def _check_li_units(results, current_date, market_price):
    """
    Diagnostic only. It does not change LI.
    It compares the magnitude of market_price and seller ask prices used as MC.
    If one looks like €/kWh and the other like Ct/kWh, it flags a likely unit mismatch.
    """
    agents = results.get("agents")
    base = {
        "Date": current_date,
        "LI unit check": "NO_DATA",
        "LI unit warning": "",
        "Market price input": np.nan,
        "Market price assumed unit": "unknown",
        "Seller ask median": np.nan,
        "Seller ask assumed unit": "unknown",
        "Seller ask min": np.nan,
        "Seller ask max": np.nan,
        "Seller count checked": 0,
    }

    try:
        mp = float(pd.to_numeric(market_price, errors="coerce"))
    except Exception:
        mp = np.nan

    base["Market price input"] = mp

    if not isinstance(agents, pd.DataFrame) or agents.empty:
        return base

    mc_col = "ask price [€/kWh]" if "ask price [€/kWh]" in agents.columns else (
        "Ask price [€/kWh]" if "Ask price [€/kWh]" in agents.columns else None
    )
    if mc_col is None or "Energy sold [kWh]" not in agents.columns:
        base["LI unit warning"] = "Missing ask price or Energy sold column for LI unit check."
        return base

    df = agents.copy()
    df["Energy sold [kWh]"] = pd.to_numeric(df["Energy sold [kWh]"], errors="coerce").fillna(0.0)
    df = df[df["Energy sold [kWh]"] > 0].copy()
    if df.empty:
        return base

    ask = pd.to_numeric(df[mc_col], errors="coerce").dropna()
    if ask.empty:
        return base

    ask_med = float(ask.median())
    ask_min = float(ask.min())
    ask_max = float(ask.max())

    def guess_unit(x):
        if pd.isna(x):
            return "unknown"
        ax = abs(float(x))
        # Heuristic: €/kWh prices are usually below 2; Ct/kWh often 2 to 100.
        if ax <= 2.0:
            return "€/kWh-like"
        if ax <= 200.0:
            return "Ct/kWh-like"
        return "very_large/check_scaling"

    mp_unit = guess_unit(mp)
    ask_unit = guess_unit(ask_med)

    warning = ""
    status = "OK"
    if mp_unit != "unknown" and ask_unit != "unknown" and mp_unit != ask_unit:
        status = "WARNING"
        warning = (
            f"Possible LI unit mismatch: market_price looks {mp_unit}, "
            f"but seller ask median looks {ask_unit}. LI requires both in the same unit."
        )

    # Extra flag: very high LI can happen, but it often indicates a unit issue or near-zero MC.
    try:
        per_seller = _li_per_seller(results, market_price)
        li_vals = pd.to_numeric(per_seller["LI"], errors="coerce").dropna()
        if not li_vals.empty and float(li_vals.abs().median()) > 0.9:
            if warning:
                warning += " "
            warning += "Median |LI| > 0.9; check whether MC/ask prices are near zero or scaled differently."
            if status == "OK":
                status = "CHECK"
    except Exception:
        pass

    base.update({
        "LI unit check": status,
        "LI unit warning": warning,
        "Market price assumed unit": mp_unit,
        "Seller ask median": ask_med,
        "Seller ask assumed unit": ask_unit,
        "Seller ask min": ask_min,
        "Seller ask max": ask_max,
        "Seller count checked": int(len(ask)),
    })
    return base


def _compute_li_metrics(results, current_date, market_price):
    dt = current_date

    try:
        per_seller = _li_per_seller(results, market_price)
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
        self.month_data = {}
        self.year_data = {}

    def add(self, metrics):
        dt = metrics["Date"]
        y, m = dt.year, dt.month
        mkey = (y, m)

        if mkey not in self.month_data:
            self.month_data[mkey] = {
                "sum_li_ewa": 0.0,
                "sum_li_avg": 0.0,
                "sum_li_max": 0.0,
                "sum_li_min": 0.0,
                "sum_pos": 0.0,
                "sum_pos10": 0.0,
                "sum_count": 0.0,
                "count": 0,
                "month_name": dt.strftime("%b"),
                "max_ids": Counter(),
                "max_types": Counter(),
                "min_ids": Counter(),
                "min_types": Counter(),
            }

        rec = self.month_data[mkey]

        for src, key in [
            ("LI energy-weighted avg", "sum_li_ewa"),
            ("LI simple avg", "sum_li_avg"),
            ("LI max", "sum_li_max"),
            ("LI min", "sum_li_min"),
            ("Sellers with LI>0", "sum_pos"),
            ("Sellers with LI>0.1", "sum_pos10"),
            ("Seller count (Energy>0)", "sum_count"),
        ]:
            if pd.notna(metrics[src]):
                rec[key] += metrics[src]

        rec["count"] += 1

        if str(metrics["Max LI Agent ID"]).strip():
            rec["max_ids"][str(metrics["Max LI Agent ID"]).strip()] += 1
        if str(metrics["Max LI Agent Type"]).strip():
            rec["max_types"][str(metrics["Max LI Agent Type"]).strip()] += 1
        if str(metrics["Min LI Agent ID"]).strip():
            rec["min_ids"][str(metrics["Min LI Agent ID"]).strip()] += 1
        if str(metrics["Min LI Agent Type"]).strip():
            rec["min_types"][str(metrics["Min LI Agent Type"]).strip()] += 1

        if y not in self.year_data:
            self.year_data[y] = {
                "sum_li_ewa": 0.0,
                "sum_li_avg": 0.0,
                "sum_li_max": 0.0,
                "sum_li_min": 0.0,
                "sum_pos": 0.0,
                "sum_pos10": 0.0,
                "sum_count": 0.0,
                "count": 0,
                "max_ids": Counter(),
                "max_types": Counter(),
                "min_ids": Counter(),
                "min_types": Counter(),
            }

        yrec = self.year_data[y]

        for src, key in [
            ("LI energy-weighted avg", "sum_li_ewa"),
            ("LI simple avg", "sum_li_avg"),
            ("LI max", "sum_li_max"),
            ("LI min", "sum_li_min"),
            ("Sellers with LI>0", "sum_pos"),
            ("Sellers with LI>0.1", "sum_pos10"),
            ("Seller count (Energy>0)", "sum_count"),
        ]:
            if pd.notna(metrics[src]):
                yrec[key] += metrics[src]

        yrec["count"] += 1

        if str(metrics["Max LI Agent ID"]).strip():
            yrec["max_ids"][str(metrics["Max LI Agent ID"]).strip()] += 1
        if str(metrics["Max LI Agent Type"]).strip():
            yrec["max_types"][str(metrics["Max LI Agent Type"]).strip()] += 1
        if str(metrics["Min LI Agent ID"]).strip():
            yrec["min_ids"][str(metrics["Min LI Agent ID"]).strip()] += 1
        if str(metrics["Min LI Agent Type"]).strip():
            yrec["min_types"][str(metrics["Min LI Agent Type"]).strip()] += 1

    def write_outputs(self, output_dir, combined_identifier):
        month_rows = []
        for (y, m), rec in sorted(self.month_data.items()):
            n = max(rec["count"], 1)
            month_rows.append({
                "Year": y,
                "Month": m,
                "MonthName": rec["month_name"],
                "LI energy-weighted avg": rec["sum_li_ewa"] / n,
                "LI simple avg": rec["sum_li_avg"] / n,
                "LI max": rec["sum_li_max"] / n,
                "LI min": rec["sum_li_min"] / n,
                "Sellers with LI>0": rec["sum_pos"] / n,
                "Sellers with LI>0.1": rec["sum_pos10"] / n,
                "Seller count (Energy>0)": rec["sum_count"] / n,
                "Max LI Agent ID (mode)": rec["max_ids"].most_common(1)[0][0] if rec["max_ids"] else "",
                "Max LI Agent Type (mode)": rec["max_types"].most_common(1)[0][0] if rec["max_types"] else "",
                "Min LI Agent ID (mode)": rec["min_ids"].most_common(1)[0][0] if rec["min_ids"] else "",
                "Min LI Agent Type (mode)": rec["min_types"].most_common(1)[0][0] if rec["min_types"] else "",
            })

        year_rows = []
        for y, rec in sorted(self.year_data.items()):
            n = max(rec["count"], 1)
            year_rows.append({
                "Year": y,
                "LI energy-weighted avg": rec["sum_li_ewa"] / n,
                "LI simple avg": rec["sum_li_avg"] / n,
                "LI max": rec["sum_li_max"] / n,
                "LI min": rec["sum_li_min"] / n,
                "Sellers with LI>0": rec["sum_pos"] / n,
                "Sellers with LI>0.1": rec["sum_pos10"] / n,
                "Seller count (Energy>0)": rec["sum_count"] / n,
                "Max LI Agent ID (mode)": rec["max_ids"].most_common(1)[0][0] if rec["max_ids"] else "",
                "Max LI Agent Type (mode)": rec["max_types"].most_common(1)[0][0] if rec["max_types"] else "",
                "Min LI Agent ID (mode)": rec["min_ids"].most_common(1)[0][0] if rec["min_ids"] else "",
                "Min LI Agent Type (mode)": rec["min_types"].most_common(1)[0][0] if rec["min_types"] else "",
            })

        pd.DataFrame(month_rows).to_csv(
            os.path.join(output_dir, f"li_monthly_by_year_{combined_identifier}.csv"),
            sep=";",
            index=False
        )

        pd.DataFrame(year_rows).to_csv(
            os.path.join(output_dir, f"li_yearly_avg_{combined_identifier}.csv"),
            sep=";",
            index=False
        )

# -------------------------------------------------
# BATTERY INVENTORY FOR CONVENTIONAL CASE
# -------------------------------------------------
# Weighted-average acquisition cost of stored energy
# Example:
# charged 10% at 8 and 40% at 10
# avg cost = (0.10*8 + 0.40*10) / 0.50 = 9.6

class BatteryWeightedCostInventory:
    def __init__(self):
        # battery_id -> {"energy": float, "cost_value": float}
        self.state = defaultdict(lambda: {"energy": 0.0, "cost_value": 0.0})

    def charge(self, battery_id, energy_kwh, actual_charge_price):
        if energy_kwh is None or energy_kwh <= 0:
            return
        if actual_charge_price is None or pd.isna(actual_charge_price):
            return

        self.state[battery_id]["energy"] += float(energy_kwh)
        self.state[battery_id]["cost_value"] += float(energy_kwh) * float(actual_charge_price)

    def average_cost(self, battery_id):
        st = self.state[battery_id]
        if st["energy"] <= 1e-12:
            return np.nan
        return st["cost_value"] / st["energy"]

    def discharge(self, battery_id, energy_kwh):
        """
        Uses weighted-average cost for the discharged energy and
        reduces inventory accordingly.
        """
        if energy_kwh is None or energy_kwh <= 0:
            return np.nan

        st = self.state[battery_id]
        if st["energy"] <= 1e-12:
            return np.nan

        avg_cost = st["cost_value"] / st["energy"]
        used = min(float(energy_kwh), st["energy"])

        st["energy"] -= used
        st["cost_value"] -= used * avg_cost

        if st["energy"] < 1e-12:
            st["energy"] = 0.0
            st["cost_value"] = 0.0

        return avg_cost


# -------------------------------------------------
# SMALL HELPERS
# -------------------------------------------------

def _safe_num(x, default=0.0):
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def _get_type_col(df):
    if "Agent Type" in df.columns:
        return "Agent Type"
    if "AgentType" in df.columns:
        return "AgentType"
    return None


def _norm_type(x):
    if x is None or pd.isna(x):
        return ""
    return str(x).strip().lower()


def _is_battery(agent_type):
    t = _norm_type(agent_type)
    return ("battery" in t) or ("storage" in t)


def _is_ext_grid(agent_type):
    t = _norm_type(agent_type)
    return ("ext_grid" in t) or ("external" in t) or (t == "grid")


def _is_res_pv(agent_type):
    t = _norm_type(agent_type)
    return ("pv" in t) or ("res" in t) or ("solar" in t)


def _get_buyer_price(row):
    for c in ["bid price [€/kWh]", "Bid price [€/kWh]"]:
        if c in row.index:
            return _safe_num(row[c], np.nan)
    return np.nan


def _get_seller_min_price(row):
    # used for optimal battery sell and generic sellers
    for c in ["ask price [€/kWh]", "Ask price [€/kWh]"]:
        if c in row.index:
            return _safe_num(row[c], np.nan)
    return np.nan


# -------------------------------------------------
# BUYER FORMULAS
# -------------------------------------------------

def _buyer_surplus(row, clearing_price):
    """
    Buyer side:
    AdjNBS = Pcleared * (buy_price - clearing_price)

    This is a practical model implementation of the paper's buyer-side
    adjusted net buyer surplus idea.
    """
    e_buy = _safe_num(row.get("Energy bought [kWh]", 0.0))
    if e_buy <= 0:
        return 0.0

    buy_price = _get_buyer_price(row)
    if pd.isna(buy_price):
        buy_price = 0.0

    return e_buy * (buy_price - clearing_price)


# -------------------------------------------------
# SELLER FORMULAS
# -------------------------------------------------

def _seller_ext_grid_surplus(row, clearing_price, da_price):
    """
    NSS = Pcleared * (clearing_price - DA_price)
    """
    e_sell = _safe_num(row.get("Energy sold [kWh]", 0.0))
    if e_sell <= 0:
        return 0.0

    return e_sell * (clearing_price - da_price)


def _seller_res_pv_surplus(row, clearing_price):
    """
    NSS = Pcleared * (clearing_price - 0)
    assuming variable PV/RES cost = 0
    """
    e_sell = _safe_num(row.get("Energy sold [kWh]", 0.0))
    if e_sell <= 0:
        return 0.0

    return e_sell * clearing_price


def _seller_generic_surplus(row, clearing_price):
    """
    Optional generic seller fallback:
    NSS = Pcleared * (clearing_price - min_sell_price)
    """
    e_sell = _safe_num(row.get("Energy sold [kWh]", 0.0))
    if e_sell <= 0:
        return 0.0

    min_sell_price = _get_seller_min_price(row)
    if pd.isna(min_sell_price):
        min_sell_price = 0.0

    return e_sell * (clearing_price - min_sell_price)


# -------------------------------------------------
# BATTERY FORMULAS
# -------------------------------------------------

def _battery_buy_surplus(row, clearing_price):
    """
    Battery as buyer:
    AdjNBS = Pcleared * (buy_price - clearing_price)
    """
    e_buy = _safe_num(row.get("Energy bought [kWh]", 0.0))
    if e_buy <= 0:
        return 0.0

    buy_price = _get_buyer_price(row)
    if pd.isna(buy_price):
        buy_price = 0.0

    return e_buy * (buy_price - clearing_price)


def _battery_sell_surplus_conventional(row, clearing_price, battery_inventory, battery_id):
    """
    Conventional benchmark case:
    battery selling cost = internal weighted-average charged cost
    """
    e_sell = _safe_num(row.get("Energy sold [kWh]", 0.0))
    if e_sell <= 0:
        return 0.0, np.nan

    mc_internal = battery_inventory.discharge(battery_id, e_sell)
    if pd.isna(mc_internal):
        mc_internal = 0.0

    return e_sell * (clearing_price - mc_internal), mc_internal


def _battery_sell_surplus_optimal(row, clearing_price):
    """
    Optimal / optimization case from your latest note:
    NSS = Pcleared * (clearing_price - min_sell_price)
    """
    e_sell = _safe_num(row.get("Energy sold [kWh]", 0.0))
    if e_sell <= 0:
        return 0.0, np.nan

    min_sell_price = _get_seller_min_price(row)
    if pd.isna(min_sell_price):
        min_sell_price = 0.0

    return e_sell * (clearing_price - min_sell_price), min_sell_price


# -------------------------------------------------
# CONVENTIONAL CASE: AdjTNSC
# -------------------------------------------------

def _compute_adj_tns_conventional(results, current_date, clearing_price, da_price, battery_inventory):
    agents = results.get("agents")
    if not isinstance(agents, pd.DataFrame) or agents.empty:
        return {
            "Date": current_date,
            "AdjTNSC": np.nan,
            "AdjNBS buyers C": np.nan,
            "NSS sellers C": np.nan,
            "AdjNBS battery buy C": np.nan,
            "NSS battery sell C": np.nan,
            "Battery MC avg C": np.nan,
            "Battery sellers C": 0,
        }

    df = agents.copy()
    type_col = _get_type_col(df)
    if type_col is None:
        df["Agent Type"] = ""
        type_col = "Agent Type"

    for c in ["Energy bought [kWh]", "Energy sold [kWh]"]:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    if "Agent ID" not in df.columns:
        df["Agent ID"] = df.index.astype(str)

    # first update battery inventory from charging at ACTUAL market clearing price
    for _, row in df.iterrows():
        aid = str(row["Agent ID"])
        atype = row[type_col]

        if _is_battery(atype):
            e_buy = _safe_num(row.get("Energy bought [kWh]", 0.0))
            if e_buy > 0:
                battery_inventory.charge(aid, e_buy, clearing_price)

    adj_nbs_buyers_c = 0.0
    nss_sellers_c = 0.0
    adj_nbs_battery_buy_c = 0.0
    nss_battery_sell_c = 0.0
    battery_mc_used = []

    for _, row in df.iterrows():
        aid = str(row["Agent ID"])
        atype = row[type_col]
        e_buy = _safe_num(row.get("Energy bought [kWh]", 0.0))
        e_sell = _safe_num(row.get("Energy sold [kWh]", 0.0))

        # battery
        if _is_battery(atype):
            if e_buy > 0:
                adj_nbs_battery_buy_c += _battery_buy_surplus(row, clearing_price)
            if e_sell > 0:
                val, mc = _battery_sell_surplus_conventional(
                    row=row,
                    clearing_price=clearing_price,
                    battery_inventory=battery_inventory,
                    battery_id=aid
                )
                nss_battery_sell_c += val
                if not pd.isna(mc):
                    battery_mc_used.append(mc)
            continue

        # non-battery buyers
        if e_buy > 0:
            adj_nbs_buyers_c += _buyer_surplus(row, clearing_price)

        # non-battery sellers
        if e_sell > 0:
            if _is_ext_grid(atype):
                nss_sellers_c += _seller_ext_grid_surplus(row, clearing_price, da_price)
            elif _is_res_pv(atype):
                nss_sellers_c += _seller_res_pv_surplus(row, clearing_price)
            else:
                nss_sellers_c += _seller_generic_surplus(row, clearing_price)

    adj_tns_c = adj_nbs_buyers_c + nss_sellers_c + adj_nbs_battery_buy_c + nss_battery_sell_c

    return {
        "Date": current_date,
        "AdjTNSC": adj_tns_c,
        "AdjNBS buyers C": adj_nbs_buyers_c,
        "NSS sellers C": nss_sellers_c,
        "AdjNBS battery buy C": adj_nbs_battery_buy_c,
        "NSS battery sell C": nss_battery_sell_c,
        "Battery MC avg C": float(np.mean(battery_mc_used)) if len(battery_mc_used) > 0 else np.nan,
        "Battery sellers C": len(battery_mc_used),
    }


# -------------------------------------------------
# OPTIMAL CASE: AdjTNSR
# -------------------------------------------------

def _compute_adj_tns_optimal(results, current_date, clearing_price, da_price):
    agents = results.get("agents")
    if not isinstance(agents, pd.DataFrame) or agents.empty:
        return {
            "Date": current_date,
            "AdjTNSR": np.nan,
            "AdjNBS buyers R": np.nan,
            "NSS sellers R": np.nan,
            "AdjNBS battery buy R": np.nan,
            "NSS battery sell R": np.nan,
            "Battery min-sell-price avg R": np.nan,
            "Battery sellers R": 0,
        }

    df = agents.copy()
    type_col = _get_type_col(df)
    if type_col is None:
        df["Agent Type"] = ""
        type_col = "Agent Type"

    for c in ["Energy bought [kWh]", "Energy sold [kWh]"]:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    if "Agent ID" not in df.columns:
        df["Agent ID"] = df.index.astype(str)

    adj_nbs_buyers_r = 0.0
    nss_sellers_r = 0.0
    adj_nbs_battery_buy_r = 0.0
    nss_battery_sell_r = 0.0
    battery_min_sell_used = []

    for _, row in df.iterrows():
        atype = row[type_col]
        e_buy = _safe_num(row.get("Energy bought [kWh]", 0.0))
        e_sell = _safe_num(row.get("Energy sold [kWh]", 0.0))

        # battery
        if _is_battery(atype):
            if e_buy > 0:
                adj_nbs_battery_buy_r += _battery_buy_surplus(row, clearing_price)
            if e_sell > 0:
                val, min_sell = _battery_sell_surplus_optimal(row, clearing_price)
                nss_battery_sell_r += val
                if not pd.isna(min_sell):
                    battery_min_sell_used.append(min_sell)
            continue

        # non-battery buyers
        if e_buy > 0:
            adj_nbs_buyers_r += _buyer_surplus(row, clearing_price)

        # non-battery sellers
        if e_sell > 0:
            if _is_ext_grid(atype):
                nss_sellers_r += _seller_ext_grid_surplus(row, clearing_price, da_price)
            elif _is_res_pv(atype):
                nss_sellers_r += _seller_res_pv_surplus(row, clearing_price)
            else:
                nss_sellers_r += _seller_generic_surplus(row, clearing_price)

    adj_tns_r = adj_nbs_buyers_r + nss_sellers_r + adj_nbs_battery_buy_r + nss_battery_sell_r

    return {
        "Date": current_date,
        "AdjTNSR": adj_tns_r,
        "AdjNBS buyers R": adj_nbs_buyers_r,
        "NSS sellers R": nss_sellers_r,
        "AdjNBS battery buy R": adj_nbs_battery_buy_r,
        "NSS battery sell R": nss_battery_sell_r,
        "Battery min-sell-price avg R": float(np.mean(battery_min_sell_used)) if len(battery_min_sell_used) > 0 else np.nan,
        "Battery sellers R": len(battery_min_sell_used),
    }


# -------------------------------------------------
# BOTH CASES TOGETHER + AdjOEI
# -------------------------------------------------

def _compute_adj_tns_both_cases(
    results,
    current_date,
    clearing_price,
    da_price,
    battery_inventory_conventional,
):
    m_c = _compute_adj_tns_conventional(
        results=results,
        current_date=current_date,
        clearing_price=clearing_price,
        da_price=da_price,
        battery_inventory=battery_inventory_conventional,
    )

    m_r = _compute_adj_tns_optimal(
        results=results,
        current_date=current_date,
        clearing_price=clearing_price,
        da_price=da_price,
    )

    adj_tns_c = m_c["AdjTNSC"]
    adj_tns_r = m_r["AdjTNSR"]

    if pd.notna(adj_tns_c) and abs(adj_tns_c) > 1e-12:
        adj_oei = adj_tns_r / adj_tns_c
    else:
        adj_oei = np.nan

    out = {
        "Date": current_date,

        "AdjTNSC": adj_tns_c,
        "AdjTNSR": adj_tns_r,
        "AdjOEI": adj_oei,

        "AdjNBS buyers C": m_c["AdjNBS buyers C"],
        "NSS sellers C": m_c["NSS sellers C"],
        "AdjNBS battery buy C": m_c["AdjNBS battery buy C"],
        "NSS battery sell C": m_c["NSS battery sell C"],
        "Battery MC avg C": m_c["Battery MC avg C"],
        "Battery sellers C": m_c["Battery sellers C"],

        "AdjNBS buyers R": m_r["AdjNBS buyers R"],
        "NSS sellers R": m_r["NSS sellers R"],
        "AdjNBS battery buy R": m_r["AdjNBS battery buy R"],
        "NSS battery sell R": m_r["NSS battery sell R"],
        "Battery min-sell-price avg R": m_r["Battery min-sell-price avg R"],
        "Battery sellers R": m_r["Battery sellers R"],
    }
    return out


# -------------------------------------------------
# MONTHLY / YEARLY AGGREGATOR
# -------------------------------------------------

class AdjTNSMonthlyAggregator:
    def __init__(self):
        self.month_data = {}
        self.year_data = {}

    def _init_rec(self, dt=None):
        return {
            "month_name": dt.strftime("%b") if dt is not None else "",
            "count": 0,

            "sum_AdjTNSC": 0.0,
            "sum_AdjTNSR": 0.0,
            "sum_AdjOEI": 0.0,
            "valid_AdjOEI": 0,

            "sum_AdjNBS_buyers_C": 0.0,
            "sum_NSS_sellers_C": 0.0,
            "sum_AdjNBS_battery_buy_C": 0.0,
            "sum_NSS_battery_sell_C": 0.0,
            "sum_Battery_MC_avg_C": 0.0,
            "valid_Battery_MC_avg_C": 0,
            "sum_Battery_sellers_C": 0.0,

            "sum_AdjNBS_buyers_R": 0.0,
            "sum_NSS_sellers_R": 0.0,
            "sum_AdjNBS_battery_buy_R": 0.0,
            "sum_NSS_battery_sell_R": 0.0,
            "sum_Battery_min_sell_price_avg_R": 0.0,
            "valid_Battery_min_sell_price_avg_R": 0,
            "sum_Battery_sellers_R": 0.0,
        }

    def add(self, m):
        dt = m["Date"]
        y, mo = dt.year, dt.month
        mkey = (y, mo)

        if mkey not in self.month_data:
            self.month_data[mkey] = self._init_rec(dt)
        if y not in self.year_data:
            self.year_data[y] = self._init_rec()

        for rec in [self.month_data[mkey], self.year_data[y]]:
            rec["count"] += 1

            for src, key in [
                ("AdjTNSC", "sum_AdjTNSC"),
                ("AdjTNSR", "sum_AdjTNSR"),

                ("AdjNBS buyers C", "sum_AdjNBS_buyers_C"),
                ("NSS sellers C", "sum_NSS_sellers_C"),
                ("AdjNBS battery buy C", "sum_AdjNBS_battery_buy_C"),
                ("NSS battery sell C", "sum_NSS_battery_sell_C"),
                ("Battery sellers C", "sum_Battery_sellers_C"),

                ("AdjNBS buyers R", "sum_AdjNBS_buyers_R"),
                ("NSS sellers R", "sum_NSS_sellers_R"),
                ("AdjNBS battery buy R", "sum_AdjNBS_battery_buy_R"),
                ("NSS battery sell R", "sum_NSS_battery_sell_R"),
                ("Battery sellers R", "sum_Battery_sellers_R"),
            ]:
                if pd.notna(m[src]):
                    rec[key] += m[src]

            if pd.notna(m["AdjOEI"]):
                rec["sum_AdjOEI"] += m["AdjOEI"]
                rec["valid_AdjOEI"] += 1

            if pd.notna(m["Battery MC avg C"]):
                rec["sum_Battery_MC_avg_C"] += m["Battery MC avg C"]
                rec["valid_Battery_MC_avg_C"] += 1

            if pd.notna(m["Battery min-sell-price avg R"]):
                rec["sum_Battery_min_sell_price_avg_R"] += m["Battery min-sell-price avg R"]
                rec["valid_Battery_min_sell_price_avg_R"] += 1

    def write_outputs(self, output_dir, combined_identifier):
        month_rows = []
        for (y, mo), rec in sorted(self.month_data.items()):
            n = max(rec["count"], 1)
            month_rows.append({
                "Year": y,
                "Month": mo,
                "MonthName": rec["month_name"],

                "AdjTNSC": rec["sum_AdjTNSC"] / n,
                "AdjTNSR": rec["sum_AdjTNSR"] / n,
                # Corrected aggregation: monthly/yearly AdjOEI is calculated from aggregated AdjTNS values,
                # not as the average of timestep-level ratios.
                "AdjOEI": (rec["sum_AdjTNSR"] / rec["sum_AdjTNSC"]) if abs(rec["sum_AdjTNSC"]) > 1e-12 else np.nan,
                "AdjOEI avg of timesteps (diagnostic)": (rec["sum_AdjOEI"] / rec["valid_AdjOEI"]) if rec["valid_AdjOEI"] > 0 else np.nan,

                "AdjNBS buyers C": rec["sum_AdjNBS_buyers_C"] / n,
                "NSS sellers C": rec["sum_NSS_sellers_C"] / n,
                "AdjNBS battery buy C": rec["sum_AdjNBS_battery_buy_C"] / n,
                "NSS battery sell C": rec["sum_NSS_battery_sell_C"] / n,
                "Battery MC avg C": (
                    rec["sum_Battery_MC_avg_C"] / rec["valid_Battery_MC_avg_C"]
                ) if rec["valid_Battery_MC_avg_C"] > 0 else np.nan,
                "Battery sellers C": rec["sum_Battery_sellers_C"] / n,

                "AdjNBS buyers R": rec["sum_AdjNBS_buyers_R"] / n,
                "NSS sellers R": rec["sum_NSS_sellers_R"] / n,
                "AdjNBS battery buy R": rec["sum_AdjNBS_battery_buy_R"] / n,
                "NSS battery sell R": rec["sum_NSS_battery_sell_R"] / n,
                "Battery min-sell-price avg R": (
                    rec["sum_Battery_min_sell_price_avg_R"] / rec["valid_Battery_min_sell_price_avg_R"]
                ) if rec["valid_Battery_min_sell_price_avg_R"] > 0 else np.nan,
                "Battery sellers R": rec["sum_Battery_sellers_R"] / n,
            })

        year_rows = []
        for y, rec in sorted(self.year_data.items()):
            n = max(rec["count"], 1)
            year_rows.append({
                "Year": y,

                "AdjTNSC": rec["sum_AdjTNSC"] / n,
                "AdjTNSR": rec["sum_AdjTNSR"] / n,
                # Corrected aggregation: monthly/yearly AdjOEI is calculated from aggregated AdjTNS values,
                # not as the average of timestep-level ratios.
                "AdjOEI": (rec["sum_AdjTNSR"] / rec["sum_AdjTNSC"]) if abs(rec["sum_AdjTNSC"]) > 1e-12 else np.nan,
                "AdjOEI avg of timesteps (diagnostic)": (rec["sum_AdjOEI"] / rec["valid_AdjOEI"]) if rec["valid_AdjOEI"] > 0 else np.nan,

                "AdjNBS buyers C": rec["sum_AdjNBS_buyers_C"] / n,
                "NSS sellers C": rec["sum_NSS_sellers_C"] / n,
                "AdjNBS battery buy C": rec["sum_AdjNBS_battery_buy_C"] / n,
                "NSS battery sell C": rec["sum_NSS_battery_sell_C"] / n,
                "Battery MC avg C": (
                    rec["sum_Battery_MC_avg_C"] / rec["valid_Battery_MC_avg_C"]
                ) if rec["valid_Battery_MC_avg_C"] > 0 else np.nan,
                "Battery sellers C": rec["sum_Battery_sellers_C"] / n,

                "AdjNBS buyers R": rec["sum_AdjNBS_buyers_R"] / n,
                "NSS sellers R": rec["sum_NSS_sellers_R"] / n,
                "AdjNBS battery buy R": rec["sum_AdjNBS_battery_buy_R"] / n,
                "NSS battery sell R": rec["sum_NSS_battery_sell_R"] / n,
                "Battery min-sell-price avg R": (
                    rec["sum_Battery_min_sell_price_avg_R"] / rec["valid_Battery_min_sell_price_avg_R"]
                ) if rec["valid_Battery_min_sell_price_avg_R"] > 0 else np.nan,
                "Battery sellers R": rec["sum_Battery_sellers_R"] / n,
            })

        pd.DataFrame(month_rows).to_csv(
            os.path.join(output_dir, f"adj_tns_monthly_by_year_{combined_identifier}.csv"),
            sep=";",
            index=False
        )

        pd.DataFrame(year_rows).to_csv(
            os.path.join(output_dir, f"adj_tns_yearly_avg_{combined_identifier}.csv"),
            sep=";",
            index=False
        )

# =========================
# RMAI HELPERS
# =========================

class BatteryWeightedCostInventoryRMAI:
    def __init__(self):
        self.state = defaultdict(lambda: {"energy": 0.0, "cost_value": 0.0})

    def charge(self, battery_id, energy_kwh, actual_charge_price):
        if energy_kwh is None or energy_kwh <= 0:
            return
        if actual_charge_price is None or pd.isna(actual_charge_price):
            return
        self.state[battery_id]["energy"] += float(energy_kwh)
        self.state[battery_id]["cost_value"] += float(energy_kwh) * float(actual_charge_price)

    def discharge(self, battery_id, energy_kwh):
        if energy_kwh is None or energy_kwh <= 0:
            return np.nan

        st = self.state[battery_id]
        if st["energy"] <= 1e-12:
            return np.nan

        avg_cost = st["cost_value"] / st["energy"]
        used = min(float(energy_kwh), st["energy"])

        st["energy"] -= used
        st["cost_value"] -= used * avg_cost

        if st["energy"] < 1e-12:
            st["energy"] = 0.0
            st["cost_value"] = 0.0

        return avg_cost


def _seller_earnings_conventional_per_agent(results, clearing_price, da_price, battery_inventory):
    agents = results.get("agents")
    if not isinstance(agents, pd.DataFrame) or agents.empty:
        return {}

    df = agents.copy()
    type_col = _get_type_col(df)
    if type_col is None:
        df["Agent Type"] = ""
        type_col = "Agent Type"

    for c in ["Energy bought [kWh]", "Energy sold [kWh]"]:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

    if "Agent ID" not in df.columns:
        df["Agent ID"] = df.index.astype(str)

    for _, row in df.iterrows():
        aid = str(row["Agent ID"])
        atype = row[type_col]
        e_buy = _safe_num(row.get("Energy bought [kWh]", 0.0))
        if _is_battery(atype) and e_buy > 0:
            battery_inventory.charge(aid, e_buy, clearing_price)

    out = {}
    for _, row in df.iterrows():
        aid = str(row["Agent ID"])
        atype = row[type_col]
        e_sell = _safe_num(row.get("Energy sold [kWh]", 0.0))
        if e_sell <= 0:
            continue

        if _is_battery(atype):
            val, _mc = _battery_sell_surplus_conventional(
                row=row,
                clearing_price=clearing_price,
                battery_inventory=battery_inventory,
                battery_id=aid
            )
        elif _is_ext_grid(atype):
            val = _seller_ext_grid_surplus(row, clearing_price, da_price)
        elif _is_res_pv(atype):
            val = _seller_res_pv_surplus(row, clearing_price)
        else:
            val = _seller_generic_surplus(row, clearing_price)

        out[aid] = {
            "Agent ID": aid,
            "Agent Type": str(atype),
            "NetEarnC": float(val),
            "Energy sold [kWh]": e_sell,
        }
    return out


def _seller_earnings_optimal_per_agent(results, clearing_price, da_price):
    agents = results.get("agents")
    if not isinstance(agents, pd.DataFrame) or agents.empty:
        return {}

    df = agents.copy()
    type_col = _get_type_col(df)
    if type_col is None:
        df["Agent Type"] = ""
        type_col = "Agent Type"

    if "Energy sold [kWh]" not in df.columns:
        df["Energy sold [kWh]"] = 0.0
    df["Energy sold [kWh]"] = pd.to_numeric(df["Energy sold [kWh]"], errors="coerce").fillna(0.0)

    if "Agent ID" not in df.columns:
        df["Agent ID"] = df.index.astype(str)

    out = {}
    for _, row in df.iterrows():
        aid = str(row["Agent ID"])
        atype = row[type_col]
        e_sell = _safe_num(row.get("Energy sold [kWh]", 0.0))
        if e_sell <= 0:
            continue

        if _is_battery(atype):
            val, _min_sell = _battery_sell_surplus_optimal(row, clearing_price)
        elif _is_ext_grid(atype):
            val = _seller_ext_grid_surplus(row, clearing_price, da_price)
        elif _is_res_pv(atype):
            val = _seller_res_pv_surplus(row, clearing_price)
        else:
            val = _seller_generic_surplus(row, clearing_price)

        out[aid] = {
            "Agent ID": aid,
            "Agent Type": str(atype),
            "NetEarnR": float(val),
            "Energy sold [kWh]": e_sell,
        }
    return out


def _compute_rmai_metrics(results, current_date, clearing_price, da_price, battery_inventory_rmai):
    dt = current_date

    earn_c = _seller_earnings_conventional_per_agent(
        results=results,
        clearing_price=clearing_price,
        da_price=da_price,
        battery_inventory=battery_inventory_rmai,
    )
    earn_r = _seller_earnings_optimal_per_agent(
        results=results,
        clearing_price=clearing_price,
        da_price=da_price,
    )

    rows = []
    all_ids = sorted(set(earn_c.keys()) | set(earn_r.keys()))
    for aid in all_ids:
        c = earn_c.get(aid)
        r = earn_r.get(aid)

        net_c = float(c["NetEarnC"]) if c is not None else np.nan
        net_r = float(r["NetEarnR"]) if r is not None else np.nan

        atype = ""
        if r is not None:
            atype = r["Agent Type"]
        elif c is not None:
            atype = c["Agent Type"]

        energy = np.nan
        if r is not None:
            energy = r["Energy sold [kWh]"]
        elif c is not None:
            energy = c["Energy sold [kWh]"]

        if pd.isna(net_c) or abs(net_c) <= 1e-12:
            continue

        rmai = (net_r - net_c) / net_c
        rows.append({
            "Agent ID": aid,
            "Agent Type": atype,
            "Energy sold [kWh]": energy,
            "NetEarnC": net_c,
            "NetEarnR": net_r,
            "RMAI": rmai,
        })

    if len(rows) == 0:
        return {
            "Date": dt,
            "RMAI energy-weighted avg": np.nan,
            "RMAI simple avg": np.nan,
            "RMAI max": np.nan,
            "RMAI min": np.nan,
            "Sellers with RMAI>0": 0,
            "Seller count (RMAI)": 0,
            "Max RMAI Agent ID": "",
            "Max RMAI Agent Type": "",
            "Min RMAI Agent ID": "",
            "Min RMAI Agent Type": "",
        }

    df = pd.DataFrame(rows)
    df["Energy sold [kWh]"] = pd.to_numeric(df["Energy sold [kWh]"], errors="coerce").fillna(0.0)
    df["RMAI"] = pd.to_numeric(df["RMAI"], errors="coerce")

    total_energy = float(df["Energy sold [kWh]"].sum())
    rmai_energy_wavg = float(np.nansum(df["RMAI"] * df["Energy sold [kWh]"]) / total_energy) if total_energy > 0 else np.nan
    rmai_avg = float(df["RMAI"].mean()) if not df.empty else np.nan
    rmai_max = float(df["RMAI"].max()) if not df.empty else np.nan
    rmai_min = float(df["RMAI"].min()) if not df.empty else np.nan
    sellers_pos = int((df["RMAI"] > 0).sum())
    seller_count = int(df.shape[0])

    try:
        idx_max = df["RMAI"].idxmax()
        idx_min = df["RMAI"].idxmin()
        max_id = str(df.loc[idx_max, "Agent ID"])
        max_type = str(df.loc[idx_max, "Agent Type"])
        min_id = str(df.loc[idx_min, "Agent ID"])
        min_type = str(df.loc[idx_min, "Agent Type"])
    except Exception:
        max_id = ""
        max_type = ""
        min_id = ""
        min_type = ""

    return {
        "Date": dt,
        "RMAI energy-weighted avg": rmai_energy_wavg,
        "RMAI simple avg": rmai_avg,
        "RMAI max": rmai_max,
        "RMAI min": rmai_min,
        "Sellers with RMAI>0": sellers_pos,
        "Seller count (RMAI)": seller_count,
        "Max RMAI Agent ID": max_id,
        "Max RMAI Agent Type": max_type,
        "Min RMAI Agent ID": min_id,
        "Min RMAI Agent Type": min_type,
    }


class RMAIMonthlyAggregator:
    def __init__(self):
        self.month_data = {}
        self.year_data = {}

    def add(self, metrics):
        dt = metrics["Date"]
        y, m = dt.year, dt.month
        mkey = (y, m)

        if mkey not in self.month_data:
            self.month_data[mkey] = {
                "sum_rmai_ewa": 0.0,
                "sum_rmai_avg": 0.0,
                "sum_rmai_max": 0.0,
                "sum_rmai_min": 0.0,
                "sum_pos": 0.0,
                "sum_count": 0.0,
                "count": 0,
                "month_name": dt.strftime("%b"),
                "max_ids": Counter(),
                "max_types": Counter(),
                "min_ids": Counter(),
                "min_types": Counter(),
            }

        rec = self.month_data[mkey]
        for src, key in [
            ("RMAI energy-weighted avg", "sum_rmai_ewa"),
            ("RMAI simple avg", "sum_rmai_avg"),
            ("RMAI max", "sum_rmai_max"),
            ("RMAI min", "sum_rmai_min"),
            ("Sellers with RMAI>0", "sum_pos"),
            ("Seller count (RMAI)", "sum_count"),
        ]:
            if pd.notna(metrics[src]):
                rec[key] += metrics[src]

        rec["count"] += 1

        if str(metrics["Max RMAI Agent ID"]).strip():
            rec["max_ids"][str(metrics["Max RMAI Agent ID"]).strip()] += 1
        if str(metrics["Max RMAI Agent Type"]).strip():
            rec["max_types"][str(metrics["Max RMAI Agent Type"]).strip()] += 1
        if str(metrics["Min RMAI Agent ID"]).strip():
            rec["min_ids"][str(metrics["Min RMAI Agent ID"]).strip()] += 1
        if str(metrics["Min RMAI Agent Type"]).strip():
            rec["min_types"][str(metrics["Min RMAI Agent Type"]).strip()] += 1

        if y not in self.year_data:
            self.year_data[y] = {
                "sum_rmai_ewa": 0.0,
                "sum_rmai_avg": 0.0,
                "sum_rmai_max": 0.0,
                "sum_rmai_min": 0.0,
                "sum_pos": 0.0,
                "sum_count": 0.0,
                "count": 0,
                "max_ids": Counter(),
                "max_types": Counter(),
                "min_ids": Counter(),
                "min_types": Counter(),
            }

        yrec = self.year_data[y]
        for src, key in [
            ("RMAI energy-weighted avg", "sum_rmai_ewa"),
            ("RMAI simple avg", "sum_rmai_avg"),
            ("RMAI max", "sum_rmai_max"),
            ("RMAI min", "sum_rmai_min"),
            ("Sellers with RMAI>0", "sum_pos"),
            ("Seller count (RMAI)", "sum_count"),
        ]:
            if pd.notna(metrics[src]):
                yrec[key] += metrics[src]

        yrec["count"] += 1

        if str(metrics["Max RMAI Agent ID"]).strip():
            yrec["max_ids"][str(metrics["Max RMAI Agent ID"]).strip()] += 1
        if str(metrics["Max RMAI Agent Type"]).strip():
            yrec["max_types"][str(metrics["Max RMAI Agent Type"]).strip()] += 1
        if str(metrics["Min RMAI Agent ID"]).strip():
            yrec["min_ids"][str(metrics["Min RMAI Agent ID"]).strip()] += 1
        if str(metrics["Min RMAI Agent Type"]).strip():
            yrec["min_types"][str(metrics["Min RMAI Agent Type"]).strip()] += 1

    def write_outputs(self, output_dir, combined_identifier):
        month_rows = []
        for (y, m), rec in sorted(self.month_data.items()):
            n = max(rec["count"], 1)
            month_rows.append({
                "Year": y,
                "Month": m,
                "MonthName": rec["month_name"],
                "RMAI energy-weighted avg": rec["sum_rmai_ewa"] / n,
                "RMAI simple avg": rec["sum_rmai_avg"] / n,
                "RMAI max": rec["sum_rmai_max"] / n,
                "RMAI min": rec["sum_rmai_min"] / n,
                "Sellers with RMAI>0": rec["sum_pos"] / n,
                "Seller count (RMAI)": rec["sum_count"] / n,
                "Max RMAI Agent ID (mode)": rec["max_ids"].most_common(1)[0][0] if rec["max_ids"] else "",
                "Max RMAI Agent Type (mode)": rec["max_types"].most_common(1)[0][0] if rec["max_types"] else "",
                "Min RMAI Agent ID (mode)": rec["min_ids"].most_common(1)[0][0] if rec["min_ids"] else "",
                "Min RMAI Agent Type (mode)": rec["min_types"].most_common(1)[0][0] if rec["min_types"] else "",
            })

        year_rows = []
        for y, rec in sorted(self.year_data.items()):
            n = max(rec["count"], 1)
            year_rows.append({
                "Year": y,
                "RMAI energy-weighted avg": rec["sum_rmai_ewa"] / n,
                "RMAI simple avg": rec["sum_rmai_avg"] / n,
                "RMAI max": rec["sum_rmai_max"] / n,
                "RMAI min": rec["sum_rmai_min"] / n,
                "Sellers with RMAI>0": rec["sum_pos"] / n,
                "Seller count (RMAI)": rec["sum_count"] / n,
                "Max RMAI Agent ID (mode)": rec["max_ids"].most_common(1)[0][0] if rec["max_ids"] else "",
                "Max RMAI Agent Type (mode)": rec["max_types"].most_common(1)[0][0] if rec["max_types"] else "",
                "Min RMAI Agent ID (mode)": rec["min_ids"].most_common(1)[0][0] if rec["min_ids"] else "",
                "Min RMAI Agent Type (mode)": rec["min_types"].most_common(1)[0][0] if rec["min_types"] else "",
            })

        pd.DataFrame(month_rows).to_csv(
            os.path.join(output_dir, f"rmai_monthly_by_year_{combined_identifier}.csv"),
            sep=";",
            index=False
        )
        pd.DataFrame(year_rows).to_csv(
            os.path.join(output_dir, f"rmai_yearly_avg_{combined_identifier}.csv"),
            sep=";",
            index=False
        )


# ============================================================
# 15-MIN KPI EXPORT HELPERS
# ============================================================

def _build_15min_kpi_row(
    current_date,
    rsi_metrics,
    hhi_metrics,
    li_metrics,
    adj_tns_metrics,
    rmai_metrics,
    li_unit_check=None,
):
    """Build one flat CSV row containing all KPI values for one 15-minute timestep.

    This helper accepts the same metric dictionaries used by the monthly/yearly
    aggregators and flattens them with KPI prefixes. Internal helper fields that
    start with '_' are skipped.
    """
    row = {"Date": current_date}

    metric_sets = {
        "RSI": rsi_metrics,
        "HHI": hhi_metrics,
        "LI": li_metrics,
        "AdjTNS": adj_tns_metrics,
        "RMAI": rmai_metrics,
    }

    for prefix, metrics in metric_sets.items():
        if not isinstance(metrics, dict):
            continue
        for key, value in metrics.items():
            if key == "Date" or str(key).startswith("_"):
                continue
            row[f"{prefix}_{key}"] = value

    if isinstance(li_unit_check, dict):
        for key, value in li_unit_check.items():
            if key == "Date":
                continue
            row[f"LI_UNIT_{key}"] = value

    return row


def _write_15min_kpi_outputs(kpi_15min_rows, output_dir, combined_identifier, daily_kpi_days=10):
    """Write first-N-days 15-minute KPI rows to one CSV file."""
    if not kpi_15min_rows:
        return

    out_path = os.path.join(
        output_dir,
        f"kpi_15min_first_{daily_kpi_days}_days_{combined_identifier}.csv",
    )
    pd.DataFrame(kpi_15min_rows).to_csv(out_path, sep=";", index=False)
    print(f"Saved 15-minute KPI output: {out_path}", flush=True)


print(f"Process rank {rank} of {size} started")

if rank == 0:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yml")
    parser.add_argument("--month-index", type=int, default=0)
    parser.add_argument("--num-months", type=int, default=1)
    parser.add_argument("--agent-method", type=str, default=None)
    parser.add_argument("--market-type", type=str, default=None)
    parser.add_argument(
        "--daily-kpi-days",
        type=int,
        default=10,
        help="Number of simulation days for which 15-minute timestep KPI rows are exported. Use 0 to disable."
    )
    parser.add_argument(
        "--li-unit-check",
        action="store_true",
        help="Print and export Lerner Index unit diagnostics for every timestep."
    )
    args = parser.parse_args()

    print(f"Master (rank 0) initializing with {size - 1} worker(s)")

    if 'WORK' in os.environ:
        OUTPUT_DIR = os.path.join(os.environ['WORK'], 'LEC_output')
        print(f"Running on LiDO3 - output to: {OUTPUT_DIR}")
    else:
        OUTPUT_DIR = 'output'
        print(f"Running locally - output to: {OUTPUT_DIR}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    from mesa_model import model_MPI
    from data.csv_writer import EntryWriter
    import psutil

    model = model_MPI.initialize_model(args)
    process = psutil.Process()

    agent_method_str = args.agent_method if args.agent_method is not None else model.agent_method
    market_type_str = args.market_type if args.market_type is not None else model.market_type
    combined_identifier = f"{args.month_index}_{agent_method_str}_{market_type_str}"
    subnet_filters = {}

    print(f"DEBUG: Creating writer with identifier={combined_identifier}")

    writer = EntryWriter(
        target_subnets=model.target_subnets,
        buffer_size=30,
        month_index=combined_identifier
    )

    rsi_aggregator = RSIMonthlyAggregator()
    hhi_aggregator = HHIMonthlyAggregator()
    li_aggregator = LIMonthlyAggregator()
    adj_tns_aggregator = AdjTNSMonthlyAggregator()
    rmai_aggregator = RMAIMonthlyAggregator()
    battery_inventory_conventional = BatteryWeightedCostInventory()
    battery_inventory_rmai = BatteryWeightedCostInventoryRMAI()
    kpi_15min_rows = []
    li_unit_check_rows = []
    daily_kpi_steps_limit = max(0, int(args.daily_kpi_days)) * 96

    for subnet in model.target_subnets:
        subnet_key = subnet.replace('.', '_')
        subnet_filters[subnet_key] = getattr(model, subnet_key)

    step_times = []
    last_report = 0

    for n in range(model.total_steps):
        step_start = time.time()
        print(f"=== Step {n+1}/{model.total_steps} | Date: {model.current_date} ===", flush=True)

        if model.current_date == pd.Timestamp("2023-01-07 11:00"):
            print("Mid-year reached, changing market conditions")

        if n % 10 == 0:
            mem_start = process.memory_info().rss / (1024**2)

        model.step()
        result = model.results[int(model.stepcount)]

        current_market_price = model.market_price[
        model.market_price["time"] == model.current_date]["price"].values[0]

# Replace this when you have a separate DA reference series
        current_da_price = current_market_price

        adj_tns_metrics = _compute_adj_tns_both_cases(
        results=result,
        current_date=model.current_date,
        clearing_price=current_market_price,
        da_price=current_da_price,
        battery_inventory_conventional=battery_inventory_conventional,
)

        adj_tns_aggregator.add(adj_tns_metrics)

        rmai_metrics = _compute_rmai_metrics(
            results=result,
            current_date=model.current_date,
            clearing_price=current_market_price,
            da_price=current_da_price,
            battery_inventory_rmai=battery_inventory_rmai,
        )
        rmai_aggregator.add(rmai_metrics)

        # Temporary debug block if you want to confirm keys/columns once
        if n == model.total_steps - 1:
            print("Result keys:", result.keys())

            if "supply" in result:
                print("Supply exists")
                print(type(result["supply"]))
                if hasattr(result["supply"], "columns"):
                    print("Supply columns:", result["supply"].columns.tolist())
            else:
                print("Supply does NOT exist")

            if "demand" in result:
                print("Demand exists")
                print(type(result["demand"]))
                if hasattr(result["demand"], "columns"):
                    print("Demand columns:", result["demand"].columns.tolist())
            else:
                print("Demand does NOT exist")

            if "agents" in result:
                print("Agents exists")
                print(type(result["agents"]))
                if hasattr(result["agents"], "columns"):
                    print("Agents columns:", result["agents"].columns.tolist())
            else:
                print("Agents does NOT exist")

        rsi_metrics = _compute_rsi_metrics(result, model.current_date)
        rsi_aggregator.add(rsi_metrics)

        hhi_metrics = _compute_hhi_metrics(result, model.current_date)
        hhi_aggregator.add(hhi_metrics)

        current_market_price = model.market_price[
        model.market_price["time"] == model.current_date]["price"].values[0]

        li_metrics = _compute_li_metrics(result, model.current_date, current_market_price)
        li_aggregator.add(li_metrics)

        li_unit_check = _check_li_units(result, model.current_date, current_market_price)
        li_unit_check_rows.append(li_unit_check)
        if args.li_unit_check and li_unit_check.get("LI unit warning"):
            print(f"LI UNIT CHECK [{model.current_date}]: {li_unit_check['LI unit warning']}", flush=True)

        if n < daily_kpi_steps_limit:
            kpi_15min_rows.append(
                _build_15min_kpi_row(
                    current_date=model.current_date,
                    rsi_metrics=rsi_metrics,
                    hhi_metrics=hhi_metrics,
                    li_metrics=li_metrics,
                    adj_tns_metrics=adj_tns_metrics,
                    rmai_metrics=rmai_metrics,
                    li_unit_check=li_unit_check,
                )
            )

        if n % 10 == 0:
            mem_after_step = process.memory_info().rss / (1024**2)
            writer_buffers = len(writer.buffers['lec']) + len(writer.buffers['non_lec'])
            print(
                f"MEM[{n}] start:{mem_start:.0f} after_step:{mem_after_step:.0f} "
                f"(+{mem_after_step-mem_start:.1f}) bufs:{writer_buffers} results:{len(model.results)}",
                flush=True
            )

        step_time = time.time() - step_start
        step_times.append(step_time)

        writer.write_entry(
            result,
            model.market_price[model.market_price["time"] == model.current_date]["price"].values[0],
            model.market_price_margin_sell,
            model.market_price_margin_buy,
            model.current_date,
            market_type=model.market_type,
            subnet_filters=subnet_filters
        )

        if n > 0 and n % 100 == 0 and n != last_report:
            avg_time = sum(step_times[-100:]) / min(100, len(step_times))
            remaining_steps = model.total_steps - n
            eta_hours = (remaining_steps * avg_time) / 3600
            print(
                f"Step {n}/{model.total_steps} | Avg: {avg_time:.2f}s/step | "
                f"ETA: {eta_hours:.1f}h ({eta_hours/24:.1f} days)",
                flush=True
            )
            last_report = n

        if n % 96 == 0:
            print("Simulation completed a day")

    total_time = sum(step_times)
    avg_time = total_time / len(step_times)
    print(f"\n=== Simulation Complete ===")
    print(f"Total steps: {model.total_steps}")
    print(f"Total time: {total_time/3600:.2f} hours ({total_time/86400:.2f} days)")
    print(f"Average: {avg_time:.2f}s/step")
    print(f"Output directory: {OUTPUT_DIR}")

    rsi_aggregator.write_outputs(OUTPUT_DIR, combined_identifier)
    hhi_aggregator.write_outputs(OUTPUT_DIR, combined_identifier)
    li_aggregator.write_outputs(OUTPUT_DIR, combined_identifier)
    adj_tns_aggregator.write_outputs(OUTPUT_DIR, combined_identifier)
    rmai_aggregator.write_outputs(OUTPUT_DIR, combined_identifier)
    _write_15min_kpi_outputs(kpi_15min_rows, OUTPUT_DIR, combined_identifier, args.daily_kpi_days)

    if li_unit_check_rows:
        pd.DataFrame(li_unit_check_rows).to_csv(
            os.path.join(OUTPUT_DIR, f"li_unit_check_all_steps_{combined_identifier}.csv"),
            sep=";",
            index=False
        )

    writer.close()
    print("All files written and closed")

    num_workers = size - 1
    if num_workers > 0:
        for worker in range(1, size):
            comm.send(None, dest=worker, tag=99)
        print("Sent termination signal to all workers")

else:
    print(f"Worker (rank {rank}) starting worker loop")
    from mesa_model.worker_loop import run_worker_loop
    run_worker_loop()