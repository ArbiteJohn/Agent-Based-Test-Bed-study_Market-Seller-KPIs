# -*- coding: utf-8 -*-
"""
Created on Wed Oct  4 13:44:41 2023
@autor: mjulschm

Purpose:
- Run the market model over a multi-year horizon.
- Compute RSI metrics each timestep in memory.
- Write only monthly & yearly RSI summaries at the end:
    - rsi_monthly_by_year.csv
    - rsi_yearly_avg.csv
    - rsi_month_coverage.csv
- (Optional) also write per-timestep KPI and per-timestep RSI rows if toggles are enabled.
"""

# ----------------------------
# Imports & model
# ----------------------------
import sys
sys.path.append(r'C:\Users\mjulschm\Documents\diss\diss_neu')
from services.market import model

import pandas as pd
import logging
import warnings
from datetime import timedelta

warnings.simplefilter("ignore", category=FutureWarning)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ----------------------------
# Feature toggles
# ----------------------------
ENABLE_KPI_TIMESTEP = False     # if True -> writes data_results_*.csv
ENABLE_RSI_TIMESTEP = False     # if True -> writes data_results_rsi_*.csv
RSI_FILL_ON_FAILURE = True      # if True -> when a step fails, reuse last-good RSI snapshot to maintain coverage
SIM_YEARS = 3                   # simulation length starting from model.current_date

# ----------------------------
# Optional per-timestep KPI writer (kept for compatibility; usually OFF)
# ----------------------------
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
                self.current_file.write(';'.join(entry.columns) + '\n')
                self.current_entry_count += 1

            self.current_file.write(';'.join(map(str, entry.loc[0].tolist())) + '\n')

        except Exception:
            logger.error("Error writing KPI entry", exc_info=True)

    def close(self):
        if self.current_file:
            self.current_file.close()

# ----------------------------
# RSI helpers
# ----------------------------
def _rsi_get_pivotal_demand(results, prefer_fixed=True) -> float:
    """
    Denominator for RSI. If 'Fixed [kWh]' exists, use it (paper-style);
    else fall back to total demand energy.
    """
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

def _rsi_derive_capacities_by_seller(results, seller_col=None,
                                     exclude_types={"ext_grid"},
                                     exclude_ids=None) -> dict:
    """
    Build {seller: available_capacity_kWh} for THIS timestep.

    Exclusions (applied to results['supply'] before grouping):
      - exclude_types: set/list of AgentType strings to drop (default: {"ext_grid"})
      - exclude_ids:   set/list of seller ids to drop (must match chosen seller_col)

    Seller column priority:
      1) explicit seller_col if provided
      2) first match among common candidates (incl. "Agent ID")
      3) synthetic id if nothing found

    Capacity basis priority:
      1) 'Available [kWh]'
      2) 'Pmax [kW]' * timestep_hours
      3) LAST RESORT: 'Energy [kWh]' (proxy; logs a warning)
    """
    import pandas as _pd

    s = results.get("supply")
    if not isinstance(s, _pd.DataFrame):
        raise TypeError("results['supply'] must be a DataFrame for RSI.")

    s = s.copy()

    # --- optional exclusions ---
    if exclude_types and "AgentType" in s.columns:
        s = s[~s["AgentType"].isin(set(exclude_types))]

    # choose seller column
    if seller_col and seller_col in s.columns:
        col = seller_col
    else:
        candidates = ["Agent ID", "GenCo", "Owner", "AgentID", "Agent", "Name", "ID", "AgentType"]
        col = next((c for c in candidates if c in s.columns), None)
        if col is None:
            s["__Seller"] = s.index.astype(str)
            col = "__Seller"
            logger.warning("RSI: No seller column found; synthesizing '%s'.", col)

    # optionally exclude by explicit IDs (match as strings for safety)
    if exclude_ids:
        s = s[~s[col].astype(str).isin({str(x) for x in exclude_ids})]

    # capacity basis -> kWh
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
        logger.warning("RSI: Using 'Energy [kWh]' as capacity proxy; prefer 'Available [kWh]' or 'Pmax [kW]'.")
        caps = s.groupby(col)["Energy [kWh]"].sum()
    else:
        # nothing usable -> no capacities
        return {}

    return {k: float(v) for k, v in caps.items()}


def _rsi_per_seller(capacities: dict, demand_kWh: float):
    """
    RSI_i = (SumCap - Cap_i) / Demand
    Return list of rows sorted by RSI ascending.
    """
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
    """RSI(S) = (TotalCap - Cap(S)) / Demand"""
    if demand_kWh <= 0:
        return float("inf")
    total_cap = float(sum(capacities.values()))
    cap_S = float(sum(capacities.get(s, 0.0) for s in subset)) if subset else 0.0
    return (total_cap - cap_S) / demand_kWh

# ----------------------------
# RSI per-step metrics + in-memory monthly/yearly aggregation
# ----------------------------
from collections import Counter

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

    # AgentType lookup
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
    """
    Collect RSI per timestep; write ONLY:
      - rsi_monthly_by_year.csv
      - rsi_yearly_avg.csv
      - rsi_month_coverage.csv
    """
    def __init__(self):
        self.m = {}  # (Y,M) -> accum
        self.y = {}  # Y -> accum

    def add(self, metrics: dict):
        from math import isfinite
        dt = metrics["Date"]; Y, M = dt.year, dt.month
        key = (Y, M)
        rec = self.m.setdefault(key, {
            "sum_min":0.0,"sum_big1":0.0,"sum_top2":0.0,"sum_piv":0.0,
            "n":0,
            "largest_id":Counter(),"largest_type":Counter(),
            "top2_id":Counter(),"top2_type":Counter(),
            "month_name":dt.strftime("%b")
        })
        for k, src in [("sum_min","RSI min (all sellers)"),
                       ("sum_big1","RSI (largest seller)"),
                       ("sum_top2","RSI (top-2 sellers)"),
                       ("sum_piv","Pivotal sellers count")]:
            v = float(metrics[src]); rec[k] += (v if isfinite(v) else 0.0)
        rec["n"] += 1
        if metrics["Largest seller Agent ID"]:
            rec["largest_id"][metrics["Largest seller Agent ID"]] += 1
        if metrics["Largest seller Agent Type"]:
            rec["largest_type"][metrics["Largest seller Agent Type"]] += 1
        for x in metrics["_top2_ids_list"]:
            if x: rec["top2_id"][x] += 1
        for x in metrics["_top2_types_list"]:
            if x: rec["top2_type"][x] += 1

        yrec = self.y.setdefault(Y, {
            "sum_min":0.0,"sum_big1":0.0,"sum_top2":0.0,"sum_piv":0.0,
            "n":0,
            "largest_id":Counter(),"largest_type":Counter(),
            "top2_id":Counter(),"top2_type":Counter()
        })
        for k, src in [("sum_min","RSI min (all sellers)"),
                       ("sum_big1","RSI (largest seller)"),
                       ("sum_top2","RSI (top-2 sellers)"),
                       ("sum_piv","Pivotal sellers count")]:
            v = float(metrics[src]); yrec[k] += (v if isfinite(v) else 0.0)
        yrec["n"] += 1
        if metrics["Largest seller Agent ID"]:
            yrec["largest_id"][metrics["Largest seller Agent ID"]] += 1
        if metrics["Largest seller Agent Type"]:
            yrec["largest_type"][metrics["Largest seller Agent Type"]] += 1
        for x in metrics["_top2_ids_list"]:
            if x: yrec["top2_id"][x] += 1
        for x in metrics["_top2_types_list"]:
            if x: yrec["top2_type"][x] += 1

    def finish(self):
        # coverage
        cov = [{"Year":Y,"Month":M,"MonthName":rec["month_name"],"Rows":rec["n"]}
               for (Y,M),rec in sorted(self.m.items())]
        pd.DataFrame(cov).to_csv("rsi_month_coverage.csv", sep=";", index=False)

        # monthly averages + top IDs/types
        m_rows = []
        for (Y,M),rec in sorted(self.m.items()):
            n = max(1, rec["n"])
            top2_ids   = ",".join([k for k,_ in rec["top2_id"].most_common(2)])
            top2_types = ",".join([k for k,_ in rec["top2_type"].most_common(2)])
            m_rows.append({
                "Year":Y,"Month":M,"MonthName":rec["month_name"],
                "RSI min (all sellers)": rec["sum_min"]/n,
                "RSI (largest seller)":  rec["sum_big1"]/n,
                "RSI (top-2 sellers)":   rec["sum_top2"]/n,
                "Pivotal sellers count": rec["sum_piv"]/n,
                "Largest seller Agent ID":   (rec["largest_id"].most_common(1)[0][0] if rec["largest_id"] else ""),
                "Largest seller Agent Type": (rec["largest_type"].most_common(1)[0][0] if rec["largest_type"] else ""),
                "Top-2 Agent IDs (by capacity)":   top2_ids,
                "Top-2 Agent Types (by capacity)": top2_types,
            })
        pd.DataFrame(m_rows).sort_values(["Year","Month"]).to_csv("rsi_monthly_by_year.csv", sep=";", index=False)

        # yearly averages + top IDs/types
        y_rows = []
        for Y,rec in sorted(self.y.items()):
            n = max(1, rec["n"])
            top2_ids   = ",".join([k for k,_ in rec["top2_id"].most_common(2)])
            top2_types = ",".join([k for k,_ in rec["top2_type"].most_common(2)])
            y_rows.append({
                "Year":Y,
                "RSI min (all sellers)": rec["sum_min"]/n,
                "RSI (largest seller)":  rec["sum_big1"]/n,
                "RSI (top-2 sellers)":   rec["sum_top2"]/n,
                "Pivotal sellers count": rec["sum_piv"]/n,
                "Largest seller Agent ID":   (rec["largest_id"].most_common(1)[0][0] if rec["largest_id"] else ""),
                "Largest seller Agent Type": (rec["largest_type"].most_common(1)[0][0] if rec["largest_type"] else ""),
                "Top-2 Agent IDs (by capacity)":   top2_ids,
                "Top-2 Agent Types (by capacity)": top2_types,
            })
        pd.DataFrame(y_rows).to_csv("rsi_yearly_avg.csv", sep=";", index=False)

# ----------------------------
# Optional per-timestep RSI writer (kept for compatibility; usually OFF)
# ----------------------------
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
                self.current_file.write(';'.join(entry.columns) + '\n')
                self.current_entry_count += 1

            self.current_file.write(';'.join(map(str, entry.loc[0].tolist())) + '\n')

        except Exception:
            logger.error("Error writing RSI entry", exc_info=True)

    def close(self):
        if self.current_file:
            self.current_file.close()

# ----------------------------
# Main run (multi-year)
# ----------------------------
def _end_date_plus_years(start, years: int):
    try:
        return start.replace(year=start.year + years, hour=23, minute=59, second=59, microsecond=0)
    except ValueError:
        # e.g., Feb 29 -> safe fallback
        return start + timedelta(days=365 * years)

def main():
    # writers / aggregator based on toggles
    writer = EntryWriter() if ENABLE_KPI_TIMESTEP else None
    rsi_writer = RSIMetricsWriter() if ENABLE_RSI_TIMESTEP else None
    rsi_monthly = RSIMonthlyAggregator()

    # plan horizon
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

            # write per-timestep files if toggled
            if isinstance(result.get("supply"), pd.DataFrame):
                if writer:
                    writer.write_entry(result)
                if rsi_writer:
                    rsi_writer.write_rsi(result)

                # always add to monthly/yearly aggregator
                rsi_monthly.add(_compute_rsi_metrics(result))
                last_good_result = result
                ok_steps += 1
            else:
                logger.error("Bad result object at %s — skipping write.", model.current_date)

        except Exception:
            fail_steps += 1
            logger.error("model.step() failed at %s (ok=%d, fail=%d).",
                         prev_date, ok_steps, fail_steps, exc_info=True)

            # advance the timeline so loop progresses
            model.stepcount += 1
            model.current_date += model.timestep

            # Optional: fill RSI using last good snapshot so monthly averages exist
            if RSI_FILL_ON_FAILURE and last_good_result is not None:
                fake = dict(last_good_result)
                fake["date"] = model.current_date
                try:
                    rsi_monthly.add(_compute_rsi_metrics(fake))
                    logger.warning("RSI filled using last snapshot for %s", model.current_date)
                except Exception:
                    logger.error("RSI fill failed at %s", model.current_date, exc_info=True)

        # safety: if time didn't move, nudge it
        if model.current_date == prev_date:
            logger.warning("Date did not advance; forcing +timestep from %s", prev_date)
            model.current_date += model.timestep

        # progress ping
        if n % 1000 == 0:
            logger.info("Progress: step %d | date %s (ok=%d, fail=%d)", n, model.current_date, ok_steps, fail_steps)
        n += 1

    # finalize
    if writer: writer.close()
    if rsi_writer: rsi_writer.close()
    rsi_monthly.finish()
    logger.info("Done. Wrote: rsi_monthly_by_year.csv, rsi_yearly_avg.csv, rsi_month_coverage.csv")

if __name__ == "__main__":
    main()
