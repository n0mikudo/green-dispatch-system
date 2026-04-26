from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from src.core.config import resolve_project_path
from src.core.utils import ensure_dir, relative_path_str
from src.io.export_tables import load_solution_from_json


COST_KEYS = ["fixed_cost", "fuel_cost", "electricity_cost", "carbon_cost", "wait_cost", "late_cost"]
VEHICLE_ORDER = ["F3000", "F1500", "F1250", "E3000", "E1250"]
PAPER_REQUIRED_ARTIFACTS = [
    ("table_data_audit", "required"),
    ("table_green_customers", "required"),
    ("table_q1_main_result", "required"),
    ("table_q1_vehicle_usage", "required"),
    ("table_q1_cost_breakdown", "required"),
    ("table_q2_policy_impact", "required"),
    ("table_q2_policy_compliance", "required"),
    ("table_q2_green_reassignment", "required"),
    ("table_q3_event_response", "required"),
    ("table_validation_summary", "required"),
    ("table_multiseed_summary", "required"),
    ("table_lower_bound_gap", "required"),
    ("figure_framework_ttg_sagd", "required"),
    ("figure_traceable_task_granulation", "required"),
    ("figure_green_cost_kernel", "recommended"),
    ("figure_q1_convergence", "required"),
    ("figure_q1_q2_cost_stack", "required"),
    ("figure_q1_q2_vehicle_structure", "required"),
    ("figure_q3_event_waterfall", "recommended"),
    ("figure_q3_stable_rate", "recommended"),
    ("table_q3_strategy_comparison", "recommended"),
    ("table_robustness_scenarios", "required"),
    ("figure_robustness_cost_distribution", "recommended"),
    ("figure_sensitivity", "recommended"),
    ("route_pool_lp_lower_bound", "optional"),
]
OPTIONAL_WHEN_MISSING_ARTIFACT_IDS = {
    "route_pool_lp_lower_bound",
    "table_q3_strategy_comparison",
}


def _load_solution_if_exists(path: Path):
    return load_solution_from_json(path) if path.exists() else None


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _artifact(
    artifact_id: str,
    path: Path,
    source_files: list[str],
    problem: str,
    target_section: str,
    status: str = "ready",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "artifact_id": artifact_id,
        "path": str(path).replace("\\", "/"),
        "source_files": source_files,
        "problem": problem,
        "target_section": target_section,
        "status": status,
        "notes": notes,
    }


def _cost_totals(cost_path: Path) -> dict[str, float]:
    if not cost_path.exists():
        return {key: 0.0 for key in COST_KEYS}
    df = pd.read_csv(cost_path)
    return {key: float(df[key].sum()) if key in df else 0.0 for key in COST_KEYS}


def _route_stats(route_path: Path, stop_path: Path) -> dict[str, float]:
    if not route_path.exists() or not stop_path.exists():
        return {"route_count": 0, "stop_count": 0, "avg_stops_per_route": 0.0}
    route_df = pd.read_csv(route_path)
    stop_df = pd.read_csv(stop_path)
    return {
        "route_count": int(len(route_df)),
        "stop_count": int(len(stop_df)),
        "avg_stops_per_route": float(len(stop_df) / max(1, len(route_df))),
        "late_stop_count": int((stop_df["late_min"] > 1e-9).sum()) if "late_min" in stop_df else 0,
        "total_late_min": float(stop_df["late_min"].sum()) if "late_min" in stop_df else 0.0,
        "total_wait_min": float(stop_df["wait_min"].sum()) if "wait_min" in stop_df else 0.0,
    }


def _solution_totals(solution, output_root: Path, problem: str) -> dict[str, Any]:
    stats = _route_stats(output_root / problem / "route_table.csv", output_root / problem / "stop_table.csv")
    costs = _cost_totals(output_root / problem / "cost_breakdown.csv")
    if solution is None:
        return {}
    return {
        "problem": problem,
        "solution_id": solution.solution_id,
        "total_cost": solution.total_cost,
        "total_emission": solution.total_emission,
        "route_count": stats["route_count"],
        "stop_count": stats["stop_count"],
        "total_wait_min": stats["total_wait_min"],
        "total_late_min": stats["total_late_min"],
        "late_stop_count": stats["late_stop_count"],
        **costs,
    }


def build_q1_q2_full_comparison(output_root: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    q1_solution = _load_solution_if_exists(output_root / "q1" / "best_solution.json")
    q2_solution = _load_solution_if_exists(output_root / "q2" / "best_solution.json")
    if q1_solution is None or q2_solution is None:
        return pd.DataFrame(rows)

    q1 = _solution_totals(q1_solution, output_root, "q1")
    q2 = _solution_totals(q2_solution, output_root, "q2")
    metrics = {
        key: (q1.get(key), q2.get(key))
        for key in [
            "total_cost",
            "total_emission",
            "route_count",
            "stop_count",
            "total_wait_min",
            "total_late_min",
            "late_stop_count",
            *COST_KEYS,
        ]
    }
    for vehicle_id in VEHICLE_ORDER:
        metrics[f"used_{vehicle_id}"] = (
            q1_solution.used_vehicle_count.get(vehicle_id, 0),
            q2_solution.used_vehicle_count.get(vehicle_id, 0),
        )

    emission_reduction = q1_solution.total_emission - q2_solution.total_emission
    abatement_cost = None
    if emission_reduction > 1e-9:
        abatement_cost = (q2_solution.total_cost - q1_solution.total_cost) / emission_reduction
    metrics["abatement_cost_per_kg"] = (None, abatement_cost)

    for metric, (q1_value, q2_value) in metrics.items():
        delta = None if q1_value is None or q2_value is None else q2_value - q1_value
        ratio = None if q1_value in (None, 0) or delta is None else delta / q1_value
        rows.append({"metric": metric, "q1": q1_value, "q2": q2_value, "delta": delta, "relative_delta": ratio})
    return pd.DataFrame(rows)


def build_lower_bound_gap(config: dict[str, Any], output_root: Path) -> dict[str, Any]:
    processed_dir = resolve_project_path(config, config["data"]["processed_dir"])
    orders_path = processed_dir / "orders_clean.csv"
    tasks_path = processed_dir / "virtual_tasks.csv"
    customers_path = processed_dir / "customers_master.csv"
    solution = _load_solution_if_exists(output_root / "q1" / "best_solution.json")
    if not orders_path.exists() or solution is None:
        return {}
    orders = pd.read_csv(orders_path)
    tasks = pd.read_csv(tasks_path) if tasks_path.exists() else pd.DataFrame()
    customers = pd.read_csv(customers_path) if customers_path.exists() else pd.DataFrame()
    total_weight = float(orders["weight"].sum())
    total_volume = float(orders["volume"].sum())
    capacity_vehicle_lb = max(math.ceil(total_weight / 3000.0), math.ceil(total_volume / 15.0))
    fixed_cost_lb = capacity_vehicle_lb * float(config["cost"]["fixed_cost_per_vehicle"])

    customer_lb = None
    if not orders.empty:
        grouped = orders.groupby("customer_id").agg({"weight": "sum", "volume": "sum"})
        customer_lb = int(
            sum(max(math.ceil(row["weight"] / 3000.0), math.ceil(row["volume"] / 15.0)) for _idx, row in grouped.iterrows())
        )

    green_ev_lb = None
    if not tasks.empty and not customers.empty:
        green_customers = set(customers.loc[customers["is_green_strict"].astype(bool), "customer_id"].astype(int))
        green_tasks = tasks[
            tasks["customer_id"].astype(int).isin(green_customers) & (tasks["tw_start_min"].astype(float) < 480)
        ]
        if not green_tasks.empty:
            green_ev_lb = int(
                max(
                    math.ceil(float(green_tasks["weight"].sum()) / 3000.0),
                    math.ceil(float(green_tasks["volume"].sum()) / 15.0),
                )
            )

    return {
        "total_weight": total_weight,
        "total_volume": total_volume,
        "capacity_vehicle_lower_bound": capacity_vehicle_lb,
        "customer_visit_lower_bound": customer_lb,
        "green_ev_vehicle_lower_bound": green_ev_lb,
        "fixed_cost_lower_bound": fixed_cost_lb,
        "q1_route_count": len(solution.routes),
        "q1_total_cost": solution.total_cost,
        "fixed_cost_lb_gap_ratio": (solution.total_cost - fixed_cost_lb) / max(fixed_cost_lb, 1e-9),
        "note": "Capacity/customer/greenEV lower bounds are conservative; route-pool LP is marked optional.",
    }


def _save_df(df: pd.DataFrame, path: Path) -> Path:
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _plot_convergence(solution, figure_dir: Path) -> str | None:
    history = solution.meta.get("convergence_history", []) if solution else []
    if not history:
        return None
    df = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(df["iteration"], df["best_cost"], linewidth=2.0, label="Best cost")
    if "current_cost" in df:
        ax.plot(df["iteration"], df["current_cost"], linewidth=1.0, alpha=0.55, label="Current cost")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Cost")
    ax.set_title("Q1 ALNS convergence")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    path = figure_dir / "q1_convergence.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _plot_box_diagram(figure_dir: Path, filename: str, title: str, boxes: list[tuple[str, float, float]]) -> str:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.axis("off")
    ax.set_title(title, fontsize=13)
    for label, x, y in boxes:
        ax.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.35", "fc": "#f6f8fa", "ec": "#2f3e46", "lw": 1.0},
        )
    for idx in range(len(boxes) - 1):
        ax.annotate(
            "",
            xy=(boxes[idx + 1][1] - 0.075, boxes[idx + 1][2]),
            xytext=(boxes[idx][1] + 0.075, boxes[idx][2]),
            arrowprops={"arrowstyle": "->", "lw": 1.1, "color": "#2f3e46"},
        )
    path = figure_dir / filename
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _plot_cost_stack(output_root: Path, figure_dir: Path) -> str | None:
    rows = []
    for problem in ("q1", "q2"):
        costs = _cost_totals(output_root / problem / "cost_breakdown.csv")
        rows.append({"problem": problem.upper(), **costs})
    df = pd.DataFrame(rows)
    if df.empty:
        return None
    label_map = {
        "fixed_cost": "Fixed",
        "fuel_cost": "Fuel",
        "electricity_cost": "Electricity",
        "carbon_cost": "Carbon",
        "wait_cost": "Wait",
        "late_cost": "Late",
    }
    fig, (ax, table_ax) = plt.subplots(
        1,
        2,
        figsize=(12.2, 5.2),
        gridspec_kw={"width_ratios": [1.6, 1.05], "wspace": 0.08},
    )
    bottom = [0.0] * len(df)
    colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2", "#72b7b2", "#e45756"]
    for key, color in zip(COST_KEYS, colors):
        values = df[key].tolist()
        bars = ax.bar(df["problem"], values, bottom=bottom, label=label_map[key], color=color)
        for bar, value, base in zip(bars, values, bottom):
            if value >= 2500:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    base + value / 2,
                    f"{value / 1000:.1f}k",
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="white" if key in {"fixed_cost", "fuel_cost", "carbon_cost"} else "#1f2933",
                )
        bottom = [left + value for left, value in zip(bottom, values)]
    totals = df[COST_KEYS].sum(axis=1).tolist()
    for problem, total in zip(df["problem"], totals):
        ax.text(problem, total + max(totals) * 0.018, f"Total {total / 1000:.1f}k", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Cost")
    ax.set_title("Q1/Q2 cost composition")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08), fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(0, max(totals) * 1.12)

    table_ax.axis("off")
    table_ax.set_title("Component values", fontsize=11, pad=8)
    table_rows = []
    for key in COST_KEYS:
        table_rows.append(
            [
                label_map[key],
                f"{float(df.loc[df['problem'] == 'Q1', key].iloc[0]):,.0f}",
                f"{float(df.loc[df['problem'] == 'Q2', key].iloc[0]):,.0f}",
            ]
        )
    table_rows.append(["Total", f"{totals[0]:,.0f}", f"{totals[1]:,.0f}"])
    table = table_ax.table(
        cellText=table_rows,
        colLabels=["Item", "Q1", "Q2"],
        cellLoc="right",
        colLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.6)
    table.scale(1.0, 1.22)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0.3)
        if row == 0:
            cell.set_text_props(weight="bold", ha="center")
            cell.set_facecolor("#f1f3f5")
        if col == 0 and row > 0:
            cell.set_text_props(ha="left")
    path = figure_dir / "fig_q1_q2_cost_stack.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _plot_vehicle_structure(output_root: Path, figure_dir: Path) -> str | None:
    q1 = _load_solution_if_exists(output_root / "q1" / "best_solution.json")
    q2 = _load_solution_if_exists(output_root / "q2" / "best_solution.json")
    if q1 is None or q2 is None:
        return None
    x = range(len(VEHICLE_ORDER))
    q1_values = [q1.used_vehicle_count.get(v, 0) for v in VEHICLE_ORDER]
    q2_values = [q2.used_vehicle_count.get(v, 0) for v in VEHICLE_ORDER]
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    q1_bars = ax.bar([i - 0.18 for i in x], q1_values, width=0.36, label="Q1", color="#4c78a8")
    q2_bars = ax.bar([i + 0.18 for i in x], q2_values, width=0.36, label="Q2", color="#f58518")
    for bars in (q1_bars, q2_bars):
        for bar in bars:
            value = int(bar.get_height())
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.9,
                str(value),
                ha="center",
                va="bottom",
                fontsize=9,
            )
    ax.set_xticks(list(x), VEHICLE_ORDER)
    ax.set_ylabel("Used vehicles")
    ax.set_title("Q1/Q2 vehicle structure")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False)
    ax.set_ylim(0, max(q1_values + q2_values) + 8)
    path = figure_dir / "fig_q1_q2_vehicle_structure.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _plot_q3_waterfall(output_root: Path, figure_dir: Path) -> list[str]:
    event_path = output_root / "q3" / "event_response_table.json"
    rows = _read_json(event_path, [])
    if not rows:
        return []
    df = pd.DataFrame(rows)
    if "event_delta_cost" not in df:
        df["event_delta_cost"] = df.get("delta_cost", 0.0)
    if "event_stable_task_rate" not in df:
        df["event_stable_task_rate"] = df.get("stable_task_rate", 1.0)
    event_type_short = {
        "add_order": "add",
        "cancel_order": "cancel",
        "change_address": "address",
        "change_time_window": "time window",
    }
    x = list(range(len(df)))
    labels = [
        f"{row.event_id}\n{event_type_short.get(row.event_type, row.event_type)}"
        for row in df.itertuples(index=False)
    ]
    generated = []
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    deltas = [float(v) for v in df["event_delta_cost"]]
    bars = ax.bar(x, deltas, color=["#4c78a8" if v >= 0 else "#54a24b" for v in deltas])
    ax.axhline(0, color="#222", linewidth=0.8)
    max_abs_delta = max(abs(v) for v in deltas) if deltas else 1.0
    ypad = max_abs_delta * 0.035
    for bar, value in zip(bars, deltas):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + ypad if value >= 0 else value - ypad,
            f"{value:.2f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=9,
        )
    ax.set_xticks(x, labels)
    ax.set_title("Q3 event cost waterfall")
    ax.set_ylabel("Delta cost")
    ax.grid(axis="y", alpha=0.25)
    ax.set_ylim(min(0.0, min(deltas) - 3 * ypad), max(0.0, max(deltas) + 3 * ypad))
    path = figure_dir / "fig_q3_event_waterfall.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    generated.append(str(path))

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    rates = [float(v) for v in df["event_stable_task_rate"]]
    ax.plot(x, rates, marker="o", linewidth=2.0, color="#355070")
    for xi, value in zip(x, rates):
        ax.text(xi, value + 0.012, f"{value:.4f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(max(0.0, min(rates) - 0.07), min(1.05, max(rates) + 0.07))
    ax.set_title("Q3 stable task rate by event")
    ax.set_ylabel("Stable task rate")
    ax.grid(alpha=0.25)
    path = figure_dir / "fig_q3_stable_rate.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    generated.append(str(path))
    return generated


def _plot_robustness(output_root: Path, figure_dir: Path) -> str | None:
    path = output_root / "experiment" / "robustness_scenarios.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty or "total_cost" not in df:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    axes[0].boxplot(df["total_cost"], vert=True)
    axes[0].set_title("Robustness cost distribution")
    axes[0].set_ylabel("Total cost")
    if "late_minutes" in df:
        axes[1].hist(df["late_minutes"], bins=20, color="#e76f51", alpha=0.8)
        axes[1].set_title("Late minutes distribution")
        axes[1].set_xlabel("Late minutes")
    path = figure_dir / "fig_robustness_cost_distribution.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _plot_sensitivity(output_root: Path, figure_dir: Path) -> str | None:
    candidates = [
        ("carbon_price", output_root / "experiment" / "sensitivity_carbon_price.csv", "carbon_price", "Carbon price", "Total cost"),
        ("ev_capacity", output_root / "experiment" / "sensitivity_ev_capacity.csv", "ev_count_multiplier", "EV fleet multiplier", "Total cost"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)
    plotted = False
    for ax_idx, (ax, (key, path, x_col, title, y_label)) in enumerate(zip(axes, candidates)):
        if not path.exists():
            ax.axis("off")
            continue
        df = pd.read_csv(path)
        if df.empty or x_col not in df or "total_cost" not in df:
            ax.axis("off")
            continue
        x_labels = df[x_col].astype(str).tolist()
        x_values = list(range(len(x_labels)))
        y_values = df["total_cost"].astype(float)
        ax.plot(x_values, y_values, marker="o", markersize=5.5, linewidth=2.0, color="#355070")
        label_offsets = [(0, 12)] * len(x_values)
        label_alignments = [("center", "bottom")] * len(x_values)
        if key == "carbon_price" and len(x_values) >= 5:
            label_offsets = [(0, 12), (0, 12), (0, 12), (-8, 12), (0, 12)]
            label_alignments = [("center", "bottom"), ("center", "bottom"), ("center", "bottom"), ("right", "bottom"), ("center", "bottom")]
        if key == "ev_capacity" and len(x_values) >= 3:
            label_offsets = [(0, 13), (-8, 13), (8, 13)]
            label_alignments = [("center", "bottom"), ("right", "bottom"), ("left", "bottom")]
        for (x_value, y_value), offset, (ha, va) in zip(zip(x_values, y_values), label_offsets, label_alignments):
            ax.annotate(
                f"{y_value:.0f}",
                (x_value, y_value),
                textcoords="offset points",
                xytext=offset,
                ha=ha,
                va=va,
                fontsize=8,
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.88,
                },
            )
        if len(x_values) > 1:
            ax.set_xlim(-0.45, len(x_values) - 0.55)
        y_min = float(y_values.min())
        y_max = float(y_values.max())
        y_pad = max((y_max - y_min) * 0.20, 1.0)
        ax.set_ylim(y_min - y_pad, y_max + y_pad)
        ax.set_xticks(x_values, x_labels)
        ax.set_title(title)
        ax.set_ylabel(y_label if ax_idx == 0 else "")
        ax.tick_params(axis="x", rotation=0)
        ax.grid(alpha=0.22)
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    path = figure_dir / "fig_sensitivity_overview.png"
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _build_green_task_reassignment(output_root: Path, processed_dir: Path) -> pd.DataFrame:
    customers_path = processed_dir / "customers_master.csv"
    if not customers_path.exists():
        return pd.DataFrame()
    green_customers = set(
        pd.read_csv(customers_path).loc[lambda df: df["is_green_strict"].astype(bool), "customer_id"].astype(int)
    )
    rows = []
    stop_maps = {}
    for problem in ("q1", "q2"):
        stop_path = output_root / problem / "stop_table.csv"
        route_path = output_root / problem / "route_table.csv"
        if not stop_path.exists() or not route_path.exists():
            continue
        stops = pd.read_csv(stop_path)
        routes = pd.read_csv(route_path)[["route_id", "vehicle_type_id"]]
        merged = stops.merge(routes, on="route_id", how="left")
        stop_maps[problem] = {
            row["task_id"]: row
            for row in merged.to_dict(orient="records")
            if int(row["customer_id"]) in green_customers
        }
    for task_id in sorted(set(stop_maps.get("q1", {})) | set(stop_maps.get("q2", {}))):
        q1 = stop_maps.get("q1", {}).get(task_id, {})
        q2 = stop_maps.get("q2", {}).get(task_id, {})
        q2_vehicle = str(q2.get("vehicle_type_id", ""))
        q2_arrival = float(q2.get("arrival_min", 0.0) or 0.0)
        rows.append(
            {
                "task_id": task_id,
                "customer_id": q2.get("customer_id", q1.get("customer_id")),
                "q1_route_id": q1.get("route_id"),
                "q2_route_id": q2.get("route_id"),
                "q1_vehicle_type_id": q1.get("vehicle_type_id"),
                "q2_vehicle_type_id": q2_vehicle,
                "q1_arrival_min": q1.get("arrival_min"),
                "q2_arrival_min": q2.get("arrival_min"),
                "q2_by_electric": q2_vehicle.startswith("E"),
                "q2_by_fuel_after_16": q2_vehicle.startswith("F") and q2_arrival >= 480,
                "route_changed": q1.get("route_id") != q2.get("route_id"),
            }
        )
    return pd.DataFrame(rows)


def _write_core_tables(config: dict[str, Any], output_root: Path, table_dir: Path) -> list[dict[str, Any]]:
    artifacts: list[dict[str, Any]] = []
    project_root = Path(config["_project_root"])
    processed_dir = resolve_project_path(config, config["data"]["processed_dir"])

    audit = _read_json(processed_dir / "audit_report.json", {})
    audit_df = pd.DataFrame([{"item": key, "value": value} for key, value in audit.items()])
    path = _save_df(audit_df, table_dir / "data_audit_summary.csv")
    artifacts.append(_artifact("table_data_audit", Path(relative_path_str(path, project_root)), ["data/processed/audit_report.json"], "data", "data_audit"))

    customers_path = processed_dir / "customers_master.csv"
    if customers_path.exists():
        customers = pd.read_csv(customers_path)
        green = customers.loc[customers["is_green_strict"].astype(bool)].copy()
        green["dist_to_center"] = (green["x_km"] ** 2 + green["y_km"] ** 2) ** 0.5
        path = _save_df(green[["customer_id", "x_km", "y_km", "dist_to_center", "has_order"]], table_dir / "green_customers.csv")
        artifacts.append(_artifact("table_green_customers", Path(relative_path_str(path, project_root)), ["data/processed/customers_master.csv"], "data", "data_audit"))

    q1 = _load_solution_if_exists(output_root / "q1" / "best_solution.json")
    q2 = _load_solution_if_exists(output_root / "q2" / "best_solution.json")
    q3 = _load_solution_if_exists(output_root / "q3" / "best_solution.json")
    q_rows = [
        _solution_totals(q1, output_root, "q1"),
        _solution_totals(q2, output_root, "q2"),
        _solution_totals(q3, output_root, "q3"),
    ]
    path = _save_df(pd.DataFrame([row for row in q_rows if row]), table_dir / "main_results_q1_q2_q3.csv")
    artifacts.append(_artifact("table_q1_main_result", Path(relative_path_str(path, project_root)), ["outputs/q1", "outputs/q2", "outputs/q3"], "Q1/Q2/Q3", "main_results"))

    if q1 is not None:
        vehicle_rows = []
        route_costs = pd.read_csv(output_root / "q1" / "cost_breakdown.csv") if (output_root / "q1" / "cost_breakdown.csv").exists() else pd.DataFrame()
        routes = pd.read_csv(output_root / "q1" / "route_table.csv") if (output_root / "q1" / "route_table.csv").exists() else pd.DataFrame()
        merged = routes.merge(route_costs, on="route_id", how="left") if not routes.empty and not route_costs.empty else pd.DataFrame()
        for vehicle_id in VEHICLE_ORDER:
            subset = merged[merged["vehicle_type_id"] == vehicle_id] if not merged.empty else pd.DataFrame()
            vehicle_rows.append(
                {
                    "vehicle_type_id": vehicle_id,
                    "available_count": {"F3000": 60, "F1500": 50, "F1250": 50, "E3000": 10, "E1250": 15}[vehicle_id],
                    "used_count": q1.used_vehicle_count.get(vehicle_id, 0),
                    "usage_rate": q1.used_vehicle_count.get(vehicle_id, 0)
                    / {"F3000": 60, "F1500": 50, "F1250": 50, "E3000": 10, "E1250": 15}[vehicle_id],
                    "avg_vehicle_cost": float(subset["total_cost"].mean()) if "total_cost" in subset else 0.0,
                    "avg_vehicle_emission": float(subset["total_emission_kg"].mean()) if "total_emission_kg" in subset else 0.0,
                }
            )
        path = _save_df(pd.DataFrame(vehicle_rows), table_dir / "q1_vehicle_usage.csv")
        artifacts.append(_artifact("table_q1_vehicle_usage", Path(relative_path_str(path, project_root)), ["outputs/q1/route_table.csv"], "Q1", "q1_results"))

    for problem in ("q1", "q2"):
        costs = _cost_totals(output_root / problem / "cost_breakdown.csv")
        total = sum(costs.values())
        cost_df = pd.DataFrame(
            [{"cost_item": key, "amount": value, "share": value / total if total else 0.0} for key, value in costs.items()]
        )
        path = _save_df(cost_df, table_dir / f"{problem}_cost_breakdown_summary.csv")
        artifacts.append(_artifact(f"table_{problem}_cost_breakdown", Path(relative_path_str(path, project_root)), [f"outputs/{problem}/cost_breakdown.csv"], problem.upper(), "cost_breakdown"))

    comparison = build_q1_q2_full_comparison(output_root)
    path = _save_df(comparison, table_dir / "q1_q2_full_comparison.csv")
    artifacts.append(_artifact("table_q2_policy_impact", Path(relative_path_str(path, project_root)), ["outputs/q1", "outputs/q2"], "Q2", "policy_impact"))

    reassignment = _build_green_task_reassignment(output_root, processed_dir)
    path = _save_df(reassignment, table_dir / "green_task_reassignment.csv")
    artifacts.append(_artifact("table_q2_green_reassignment", Path(relative_path_str(path, project_root)), ["outputs/q1/stop_table.csv", "outputs/q2/stop_table.csv"], "Q2", "policy_compliance"))

    compliance = pd.DataFrame(
        [
            {
                "check_item": "fuel_before_16_green_service_count",
                "result": int((~reassignment["q2_by_electric"] & ~reassignment["q2_by_fuel_after_16"]).sum())
                if not reassignment.empty
                else 0,
            },
            {"check_item": "green_task_total", "result": int(len(reassignment))},
            {
                "check_item": "electric_green_service_count",
                "result": int(reassignment["q2_by_electric"].sum()) if not reassignment.empty else 0,
            },
            {
                "check_item": "fuel_after_16_green_service_count",
                "result": int(reassignment["q2_by_fuel_after_16"].sum()) if not reassignment.empty else 0,
            },
        ]
    )
    path = _save_df(compliance, table_dir / "q2_policy_compliance.csv")
    artifacts.append(_artifact("table_q2_policy_compliance", Path(relative_path_str(path, project_root)), ["outputs/q2/stop_table.csv"], "Q2", "policy_compliance"))

    q2_diag = (q2.meta.get("policy_repair_diagnostics", {}) if q2 is not None else {})
    path = table_dir / "policy_repair_diagnostics.json"
    _write_json(path, q2_diag)
    _save_df(pd.DataFrame([q2_diag]), table_dir / "policy_repair_diagnostics.csv")
    artifacts.append(_artifact("table_q2_policy_diagnostics", Path(relative_path_str(path, project_root)), ["outputs/q2/best_solution.json"], "Q2", "policy_diagnostics"))

    event_rows = _read_json(output_root / "q3" / "event_response_table.json", [])
    path = _save_df(pd.DataFrame(event_rows), table_dir / "q3_event_response_table.csv")
    artifacts.append(_artifact("table_q3_event_response", Path(relative_path_str(path, project_root)), ["outputs/q3/event_response_table.json"], "Q3", "dynamic_results"))

    validation = _read_json(output_root / "final_validation_report.json", {})
    checks = validation.get("checks", [])
    path = _save_df(pd.DataFrame(checks), table_dir / "validation_summary.csv")
    artifacts.append(_artifact("table_validation_summary", Path(relative_path_str(path, project_root)), ["outputs/final_validation_report.json"], "validation", "validation"))

    multi_seed = output_root / "formal_runs" / "multi_seed_summary.csv"
    if multi_seed.exists():
        path = table_dir / "multi_seed_summary.csv"
        _save_df(pd.read_csv(multi_seed), path)
        artifacts.append(_artifact("table_multiseed_summary", Path(relative_path_str(path, project_root)), ["outputs/formal_runs/multi_seed_summary.csv"], "experiment", "multi_seed"))

    lower_bound = build_lower_bound_gap(config, output_root)
    lower_bound_json = output_root / "lower_bound_gap.json"
    _write_json(lower_bound_json, lower_bound)
    path = _save_df(pd.DataFrame([lower_bound]), table_dir / "lower_bound_gap.csv")
    artifacts.append(_artifact("table_lower_bound_gap", Path(relative_path_str(path, project_root)), ["outputs/lower_bound_gap.json"], "experiment", "lower_bound_gap"))
    return artifacts


def _write_experiment_indexes(config: dict[str, Any], output_root: Path, table_dir: Path) -> list[dict[str, Any]]:
    project_root = Path(config["_project_root"])
    artifacts: list[dict[str, Any]] = []
    experiment_dir = output_root / "experiment"
    for artifact_id, file_name, problem, section in [
        ("table_robustness_scenarios", "robustness_scenarios.csv", "experiment", "robustness"),
        ("table_sensitivity_carbon_price", "sensitivity_carbon_price.csv", "experiment", "sensitivity"),
        ("table_sensitivity_ev_capacity", "sensitivity_ev_capacity.csv", "experiment", "sensitivity"),
        ("table_green_scope_audit", "green_scope_audit.csv", "experiment", "sensitivity"),
        ("table_ablation_detailed", "ablation_detailed.csv", "experiment", "ablation"),
        ("table_q3_strategy_comparison", "q3_strategy_comparison.csv", "Q3", "dynamic_strategy"),
        ("table_q3_route_diff", "route_diff_after_each_event.csv", "Q3", "dynamic_route_diff"),
    ]:
        source = experiment_dir / file_name
        if source.exists():
            copied = table_dir / file_name
            _save_df(pd.read_csv(source), copied)
            artifacts.append(_artifact(artifact_id, Path(relative_path_str(copied, project_root)), [relative_path_str(source, project_root)], problem, section))
    return artifacts


def _write_figures(config: dict[str, Any], output_root: Path, figure_dir: Path) -> list[dict[str, Any]]:
    project_root = Path(config["_project_root"])
    artifacts: list[dict[str, Any]] = []
    diagrams = [
        (
            "figure_framework_ttg_sagd",
            "fig_framework_ttg_sagd.png",
            "TTG-SAGD framework",
            [
                ("Raw attachments", 0.08, 0.5),
                ("Traceable task granulation", 0.25, 0.5),
                ("Green cost kernel", 0.42, 0.5),
                ("Q1/Q2/Q3 solvers", 0.59, 0.5),
                ("Validation and paper outputs", 0.79, 0.5),
            ],
        ),
        (
            "figure_traceable_task_granulation",
            "fig_traceable_task_granulation.png",
            "Traceable task granulation",
            [
                ("raw_order", 0.08, 0.5),
                ("clean_order", 0.24, 0.5),
                ("shipment_piece", 0.4, 0.5),
                ("virtual_task", 0.56, 0.5),
                ("runtime_task", 0.72, 0.5),
                ("route_stop", 0.88, 0.5),
            ],
        ),
        (
            "figure_green_cost_kernel",
            "fig_green_cost_kernel.png",
            "Time-varying load-dependent green cost kernel",
            [
                ("departure time", 0.08, 0.55),
                ("speed period", 0.25, 0.55),
                ("travel time", 0.42, 0.55),
                ("arrival/wait/late", 0.59, 0.55),
                ("FPK/EPK + load", 0.42, 0.25),
                ("energy/emission/carbon", 0.68, 0.25),
            ],
        ),
    ]
    for artifact_id, file_name, title, boxes in diagrams:
        path = Path(_plot_box_diagram(figure_dir, file_name, title, boxes))
        artifacts.append(_artifact(artifact_id, Path(relative_path_str(path, project_root)), [], "method", "method"))

    q1_solution = _load_solution_if_exists(output_root / "q1" / "best_solution.json")
    convergence = _plot_convergence(q1_solution, figure_dir)
    if convergence:
        artifacts.append(_artifact("figure_q1_convergence", Path(relative_path_str(convergence, project_root)), ["outputs/q1/best_solution.json"], "Q1", "convergence"))
    for artifact_id, fig_path, problem, section in [
        ("figure_q1_q2_cost_stack", _plot_cost_stack(output_root, figure_dir), "Q2", "cost_breakdown"),
        ("figure_q1_q2_vehicle_structure", _plot_vehicle_structure(output_root, figure_dir), "Q2", "fleet_structure"),
        ("figure_robustness_cost_distribution", _plot_robustness(output_root, figure_dir), "experiment", "robustness"),
        ("figure_sensitivity", _plot_sensitivity(output_root, figure_dir), "experiment", "sensitivity"),
    ]:
        if fig_path:
            artifacts.append(_artifact(artifact_id, Path(relative_path_str(fig_path, project_root)), [], problem, section))
    q3_figs = _plot_q3_waterfall(output_root, figure_dir)
    for artifact_id, fig_path in zip(["figure_q3_event_waterfall", "figure_q3_stable_rate"], q3_figs):
        artifacts.append(_artifact(artifact_id, Path(relative_path_str(fig_path, project_root)), ["outputs/q3/event_response_table.json"], "Q3", "dynamic_results"))
    return artifacts


def _write_artifact_indexes(config: dict[str, Any], output_root: Path, artifacts: list[dict[str, Any]]) -> dict[str, Any]:
    project_root = Path(config["_project_root"])
    table_dir = ensure_dir(output_root / "paper_tables")
    figure_dir = ensure_dir(output_root / "paper_figures")
    manifest_path = output_root / "paper_artifacts_manifest.json"
    table_index_path = table_dir / "table_index.csv"
    figure_index_path = figure_dir / "figure_index.csv"
    coverage_path = output_root / "paper_requirements_coverage.csv"

    table_rows = [a for a in artifacts if a["path"].endswith((".csv", ".json"))]
    figure_rows = [a for a in artifacts if a["path"].endswith(".png")]
    _save_df(pd.DataFrame(table_rows), table_index_path)
    _save_df(pd.DataFrame(figure_rows), figure_index_path)

    ready_ids = {artifact["artifact_id"] for artifact in artifacts if artifact["status"] == "ready"}
    coverage_rows = []
    for artifact_id, priority in PAPER_REQUIRED_ARTIFACTS:
        status = "ready" if artifact_id in ready_ids else ("optional" if artifact_id in OPTIONAL_WHEN_MISSING_ARTIFACT_IDS else "placeholder")
        coverage_rows.append({"artifact_id": artifact_id, "priority": priority, "status": status})
    _save_df(pd.DataFrame(coverage_rows), coverage_path)

    manifest = {
        "paper_tables": [artifact["path"] for artifact in table_rows],
        "paper_figures": [artifact["path"] for artifact in figure_rows],
        "artifacts": artifacts,
        "table_index": relative_path_str(table_index_path, project_root),
        "figure_index": relative_path_str(figure_index_path, project_root),
        "coverage": relative_path_str(coverage_path, project_root),
    }
    _write_json(manifest_path, manifest)
    return manifest | {"manifest_path": relative_path_str(manifest_path, project_root)}


def export_paper_outputs(
    config: dict[str, Any],
    output_root: str | Path | None = None,
    paper_full: bool = False,
) -> dict[str, Any]:
    output_root_path = Path(output_root) if output_root is not None else resolve_project_path(config, config["project"]["output_dir"])
    table_dir = ensure_dir(output_root_path / "paper_tables")
    figure_dir = ensure_dir(output_root_path / "paper_figures")

    artifacts = []
    artifacts.extend(_write_core_tables(config, output_root_path, table_dir))
    if paper_full:
        artifacts.extend(_write_experiment_indexes(config, output_root_path, table_dir))
    artifacts.extend(_write_figures(config, output_root_path, figure_dir))
    return _write_artifact_indexes(config, output_root_path, artifacts)
