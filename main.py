# -*- coding: utf-8 -*-
"""
Market run with KPI + RSI, multi-year, with monthly/yearly RSI summaries.
"""

import sys
sys.path.append(r'C:\Users\mjulschm\Documents\diss\diss_neu')

from services.market import model
import pandas as pd
import logging
import warnings
from datetime import timedelta
from glob import glob

warnings.simplefilter("ignore", category=FutureWarning)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EntryWriter:
    def __init__(self, base_filename="data_results"):
        self.base_filename = base_filename
        self.file_index = 0
        self.current_file = self._open_new_file()
        self.current_entry_count = 0

    def _open_new_file(self):
        filename = f"{self.base_filename}_{self.file_index}.csv"
        return open(filename, "w")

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
                self.current_file.write(';'.join(map(str, entry)) + '\n')
                self.current_entry_count += 1

            entry_string = ';'.join(map(str, entry.loc[0]))
            self.current_file.write(entry_string + '\n')

            model.api_results = pd.concat([model.api_results, entry], ignore_index=True)
            if len(model.api_results) > 10:
                model.api_results.drop(index=0, inplace=True)

        except Exception:
            logger.error("Error writing entry", exc_info=True)

    def close(self):
        if self.current_file:
            self.current_file.close()


def _rsi_get_pivotal_demand(results, prefer_fixed=True):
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
        logger.error("RSI demand extraction failed; using 0.", exc_info=True)
        return 0.0


def _rsi_derive_capacities_by_seller(results, seller_col=None,
                                     exclude_types={"ext_grid"},
                                     exclude_ids=None):
    s = results.get("supply")
    if not isinstance(s, pd.DataFrame):
        raise TypeError("results['supply'] must be a DataFrame for RSI.")

    s = s.copy()

    if exclude_types and "AgentType" in s.columns:
        s = s[~s["AgentType"].isin(set(exclude_types))]

    if seller_col and seller_col in s.columns:
        col = seller_col
    else:
        candidates = ["Agent ID", "GenCo", "Owner", "AgentID", "Agent", "Name", "ID", "AgentType"]
        col = next((c for c in candidates if c in s.columns), None)
        if col is None:
            s["__Seller"] = s.index.astype(str)
            col = "__Seller"
            logger.warning("RSI: no seller column found, created __Seller.")

    if exclude_ids:
        s = s[~s[col].astype(str).isin({str(x) for x in exclude_ids})]

    if "Available [kWh]" in s.columns:
        caps = s.groupby(col)["Available [kWh]"].sum()
    elif "Pmax [kW]" in s.columns:
        try:
            hours = float(getattr(model.timestep, "total_seconds")() / 3600.0)
        except Exception:
            logger.error("RSI: model.timestep invalid; assuming 1 hour.", exc_info=True)
            hours = 1.0
        caps = s.groupby(col)["Pmax [kW]"].sum() * hours
    elif "Energy [kWh]" in s.columns:
        logger.warning("RSI: using Energy [kWh] as proxy for capacity.")
        caps = s.groupby(col)["Energy [kWh]"].sum()
    else:
        return {}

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


class RSIMetricsWriter:
    def __init__(self, base_filename="data_results_rsi"):
        self.base_filename = base_filename
        self.file_index = 0
        self.current_file = self._open_new_file()
        self.current_entry_count = 0

    def _open_new_file(self):
        filename = f"{self.base_filename}_{self.file_index}.csv"
        return open(filename, "w")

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

            largest_id = largest[0] if largest else ""
            top2_ids = ",".join(map(str, top2)) if len(top2) else ""

            entry = pd.DataFrame([[
                dt.strftime("%d.%m.%Y %H:%M"),
                rsi_min,
                rsi_big1,
                rsi_top2,
                pivotal_count,
                largest_id,
                top2_ids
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


writer = EntryWriter()
rsi_writer = RSIMetricsWriter()

try:
    END = model.current_date.replace(year=model.current_date.year + 3)
except ValueError:
    END = model.current_date + timedelta(days=365 * 3)

n = 0
while model.current_date < END:
    try:
        model.step()
        result = model.results[int(model.stepcount)]

        if isinstance(result["supply"], pd.DataFrame):
            writer.write_entry(result)
            rsi_writer.write_rsi(result)
        else:
            logger.error("Error in market simulation. Continued. Date: %s", model.current_date, exc_info=True)

    except Exception:
        logger.error("Error in market simulation. Continued. Date: %s", model.current_date, exc_info=True)
        model.stepcount += 1
        model.current_date += model.timestep

    n += 1

writer.close()
rsi_writer.close()


import pandas as _pd


def _load_concat_semicolon(pattern: str):
    files = sorted(glob(pattern))
    if not files:
        return None, []
    dfs = []
    for f in files:
        try:
            df = _pd.read_csv(f, sep=';')
            dfs.append(df)
        except Exception as e:
            logger.error("Failed to read %s: %s", f, e, exc_info=True)
    if not dfs:
        return None, files
    out = _pd.concat(dfs, ignore_index=True)
    if "Date" in out.columns:
        out["Date"] = _pd.to_datetime(out["Date"], dayfirst=True, errors="coerce")
        out = out.dropna(subset=["Date"])
    else:
        logger.warning("Pattern %s has no Date column.", pattern)
        return None, files
    return out, files


def _years_covered_report():
    kpi_df, _ = _load_concat_semicolon("data_results_*.csv")
    rsi_df, _ = _load_concat_semicolon("data_results_rsi_*.csv")

    y_kpi = sorted(kpi_df["Date"].dt.year.unique().tolist()) if kpi_df is not None else []
    y_rsi = sorted(rsi_df["Date"].dt.year.unique().tolist()) if rsi_df is not None else []
    all_years = sorted(set(y_kpi) | set(y_rsi))

    rows = []
    for y in all_years:
        k_rows = int(kpi_df[kpi_df["Date"].dt.year == y].shape[0]) if kpi_df is not None else 0
        r_rows = int(rsi_df[rsi_df["Date"].dt.year == y].shape[0]) if rsi_df is not None else 0
        rows.append({
            "Year": y,
            "Present in KPI": bool(k_rows),
            "KPI rows": k_rows,
            "Present in RSI": bool(r_rows),
            "RSI rows": r_rows,
        })

    _pd.DataFrame(rows).to_csv("data_results_years_covered.csv", sep=';', index=False)
    logger.info("Wrote data_results_years_covered.csv")


_years_covered_report()


def _load_rsi_concat():
    files = sorted(glob("data_results_rsi_*.csv"))
    if not files:
        logger.info("No RSI files for monthwise summary.")
        return None
    df = _pd.concat([_pd.read_csv(f, sep=';') for f in files], ignore_index=True)
    if "Date" not in df.columns:
        logger.error("RSI files missing 'Date' column.")
        return None
    df["Date"] = _pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
    df = df.dropna(subset=["Date"])
    return df


def _mode_or_blank(series: _pd.Series) -> str:
    m = series.dropna().mode()
    return "" if m.empty else str(m.iloc[0])


def _rsi_monthwise_summary():
    rsi = _load_rsi_concat()
    if rsi is None or rsi.empty:
        return

    rsi["Year"] = rsi["Date"].dt.year
    rsi["Month"] = rsi["Date"].dt.month
    rsi["MonthName"] = rsi["Date"].dt.month_name().str.slice(0, 3)
    rsi["MonthLabel"] = rsi["Date"].dt.to_period("M").astype(str)

    num_candidates = [
        "RSI min (all sellers)",
        "RSI (largest seller)",
        "RSI (top-2 sellers)",
        "Pivotal sellers count",
    ]
    num_cols = [c for c in num_candidates if c in rsi.columns]
    for c in num_cols:
        rsi[c] = _pd.to_numeric(rsi[c], errors="coerce")

    id_cols = [c for c in ["Largest seller Agent ID", "Top-2 Agent IDs (by capacity)"] if c in rsi.columns]
    type_cols = [c for c in ["Largest seller Agent Type", "Top-2 Agent Types (by capacity)"] if c in rsi.columns]

    g = rsi.groupby(["Year", "Month", "MonthName", "MonthLabel"], as_index=False)

    monthly_mean = g[num_cols].mean(numeric_only=True) if num_cols else rsi[
        ["Year", "Month", "MonthName", "MonthLabel"]
    ].drop_duplicates()

    modes = g[id_cols + type_cols].agg({c: _mode_or_blank for c in (id_cols + type_cols)}) if (id_cols or type_cols) else None

    month_summary = monthly_mean if modes is None else _pd.merge(
        monthly_mean, modes, on=["Year", "Month", "MonthName", "MonthLabel"], how="left"
    )

    month_summary = month_summary.sort_values(["Year", "Month"])
    month_summary.to_csv("data_results_rsi_monthwise_summary.csv", sep=';', index=False)
    logger.info("Wrote data_results_rsi_monthwise_summary.csv")

    if num_cols:
        by_name = (rsi.groupby("MonthName")[num_cols].mean(numeric_only=True).reset_index())
        order = _pd.Categorical(
            by_name["MonthName"],
            categories=["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
            ordered=True,
        )
        by_name = by_name.assign(MonthName=order).sort_values("MonthName")
        by_name.to_csv("data_results_rsi_by_monthname_avg.csv", sep=';', index=False)
        logger.info("Wrote data_results_rsi_by_monthname_avg.csv")


_rsi_monthwise_summary()
