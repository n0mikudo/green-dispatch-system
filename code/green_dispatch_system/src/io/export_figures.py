from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager, rcParams
from matplotlib.patches import Circle

from src.core.utils import ensure_dir


VEHICLE_ORDER = ["F3000", "F1500", "F1250", "E3000", "E1250"]
VEHICLE_LABELS = {
    "F3000": "Fuel F3000",
    "F1500": "Fuel F1500",
    "F1250": "Fuel F1250",
    "E3000": "EV E3000",
    "E1250": "EV E1250",
}
VEHICLE_COLORS = {
    "F3000": "#b56576",
    "F1500": "#e56b6f",
    "F1250": "#eaac8b",
    "E3000": "#355070",
    "E1250": "#6d597a",
}
COST_LABELS = {
    "fixed_cost": "Fixed vehicle cost",
    "fuel_cost": "Fuel cost",
    "electricity_cost": "Electricity cost",
    "carbon_cost": "Carbon cost",
    "wait_cost": "Waiting cost",
    "late_cost": "Late penalty",
}


def _apply_chinese_font() -> None:
    candidate_fonts = ["Microsoft YaHei", "SimHei", "SimSun"]
    available_fonts = set(font_manager.get_font_names())
    for font_name in candidate_fonts:
        if font_name in available_fonts:
            rcParams["font.sans-serif"] = [font_name]
            rcParams["axes.unicode_minus"] = False
            return


_apply_chinese_font()


def _annotate_bars(ax, bars, fmt="{:.0f}", y_offset=0.0) -> None:
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + y_offset,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=9,
        )


def _format_money(value: float) -> str:
    if value >= 1_000:
        return f"{value / 1_000:.1f}k RMB"
    return f"{value:.0f} RMB"


def _aggregate_costs(solution) -> dict[str, float]:
    cost_keys = ["fixed_cost", "fuel_cost", "electricity_cost", "carbon_cost", "wait_cost", "late_cost"]
    totals = {key: 0.0 for key in cost_keys}
    for route in solution.routes:
        route_cost = route.cost_breakdown.to_dict()
        for key in cost_keys:
            totals[key] += route_cost[key]
    return totals


def _aggregate_customer_loads(context) -> dict[int, float]:
    loads: dict[int, float] = {}
    for task in context.tasks.values():
        loads.setdefault(task.customer_id, 0.0)
        loads[task.customer_id] += task.weight
    return loads


def export_routes_figure(solution, context, output_dir: Path) -> str:
    output_path = ensure_dir(output_dir)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    customer_loads = _aggregate_customer_loads(context)
    depot_x, depot_y = context.node_coords[0]

    for ax, focus_green in zip(axes, [False, True]):
        for route in solution.routes:
            color = VEHICLE_COLORS.get(route.vehicle_type_id, "#666666")
            xs = [depot_x]
            ys = [depot_y]
            for task_id in route.task_sequence:
                node_id = context.tasks[task_id].customer_id
                x, y = context.node_coords[node_id]
                xs.append(x)
                ys.append(y)
            xs.append(depot_x)
            ys.append(depot_y)
            ax.plot(xs, ys, linewidth=0.55, alpha=0.22, color=color)

        xs, ys, colors, sizes = [], [], [], []
        for customer_id, customer in context.customers.items():
            xs.append(customer.x)
            ys.append(customer.y)
            colors.append("#2a9d8f" if customer.is_green_strict else "#c9d1d9")
            sizes.append(15 + 35 * min(customer_loads.get(customer_id, 0.0) / 3000.0, 1.0))
        ax.scatter(xs, ys, c=colors, s=sizes, alpha=0.9, edgecolors="white", linewidths=0.3, zorder=3)
        ax.scatter([depot_x], [depot_y], c="#d62828", s=90, marker="s", edgecolors="white", linewidths=0.8, zorder=4)
        ax.text(depot_x, depot_y, "Depot", fontsize=10, ha="left", va="bottom", color="#d62828")
        ax.add_patch(Circle((0, 0), 10, fill=False, linestyle="--", linewidth=1.2, edgecolor="#2a9d8f", alpha=0.8))
        if focus_green:
            ax.set_xlim(-12, 12)
            ax.set_ylim(-12, 12)
            ax.set_title("Green zone zoom")
            for customer_id, customer in context.customers.items():
                if customer.is_green_strict:
                    ax.text(customer.x, customer.y, str(customer_id), fontsize=8, ha="center", va="center")
        else:
            ax.set_title(
                f"Route overview\nroutes={len(solution.routes)}, cost={_format_money(solution.total_cost)}, emission={solution.total_emission:.1f} kg"
            )
        ax.set_xlabel("X coordinate (km)")
        ax.set_ylabel("Y coordinate (km)")
        ax.grid(alpha=0.2, linewidth=0.4)

    fig.suptitle(f"{solution.problem.upper()} route visualization", fontsize=15)
    route_plot_path = output_path / "routes.png"
    fig.savefig(route_plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(route_plot_path)


def export_vehicle_usage_figure(solution, context, output_dir: Path) -> str:
    output_path = ensure_dir(output_dir)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    available = [context.vehicles[vehicle].fleet_size for vehicle in VEHICLE_ORDER]
    used = [solution.used_vehicle_count.get(vehicle, 0) for vehicle in VEHICLE_ORDER]

    x = range(len(VEHICLE_ORDER))
    ax.bar(x, available, color="#d9d9d9", label="Available", width=0.65)
    ax.bar(x, used, color=[VEHICLE_COLORS[v] for v in VEHICLE_ORDER], label="Used", width=0.45)
    for idx, vehicle in enumerate(VEHICLE_ORDER):
        ax.text(idx, max(available[idx], used[idx]) + 0.5, f"{used[idx]}/{available[idx]}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(list(x), [VEHICLE_LABELS[v] for v in VEHICLE_ORDER], rotation=15, ha="right")
    ax.set_ylabel("Vehicle count")
    ax.set_title("Vehicle usage (used / available)")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)

    vehicle_plot_path = output_path / "vehicle_usage.png"
    fig.savefig(vehicle_plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(vehicle_plot_path)


def export_cost_breakdown_figure(solution, output_dir: Path) -> str:
    output_path = ensure_dir(output_dir)
    totals = _aggregate_costs(solution)
    ordered_items = sorted(totals.items(), key=lambda item: item[1], reverse=True)

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.8))
    ax = axes[0]
    labels = [COST_LABELS[item[0]] for item in ordered_items]
    values = [item[1] for item in ordered_items]
    colors = ["#355070", "#6d597a", "#2a9d8f", "#f4a261", "#e76f51", "#8d99ae"][: len(values)]
    bars = ax.barh(labels, values, color=colors)
    for bar, value in zip(bars, values):
        ax.text(value, bar.get_y() + bar.get_height() / 2.0, f"  {_format_money(value)}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_title("Cost breakdown")
    ax.set_xlabel("Cost (RMB)")
    ax.grid(axis="x", alpha=0.2)

    ax2 = axes[1]
    positive_items = [(label, value) for label, value in ordered_items if value > 0]
    if positive_items:
        total_positive = sum(v for _, v in positive_items)
        wedges, _ = ax2.pie(
            [value for _, value in positive_items],
            startangle=90,
            colors=colors[: len(positive_items)],
            wedgeprops={"width": 0.45, "edgecolor": "white"},
        )
        legend_labels = [f"{COST_LABELS[label]}: {_format_money(value)} ({value / total_positive:.1%})" for label, value in positive_items]
        ax2.legend(
            wedges,
            legend_labels,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            frameon=False,
            fontsize=9,
        )
    ax2.set_title(f"Cost share\ntotal = {_format_money(solution.total_cost)}")
    fig.subplots_adjust(wspace=0.35, right=0.86)

    cost_plot_path = output_path / "cost_breakdown.png"
    fig.savefig(cost_plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(cost_plot_path)


def export_q2_green_task_outputs(solution, context, output_dir: Path) -> list[str]:
    output_path = ensure_dir(output_dir)
    rows = []
    for route in solution.routes:
        for stop in route.stops:
            task = context.tasks[stop.task_id]
            if task.is_green:
                rows.append(
                    {
                        "route_id": route.route_id,
                        "task_id": stop.task_id,
                        "customer_id": stop.customer_id,
                        "vehicle_type_id": route.vehicle_type_id,
                        "arrival_min": stop.arrival_min,
                        "service_start_min": stop.service_start_min,
                        "late_min": stop.late_min,
                        "policy_feasible": "F" not in route.vehicle_type_id or stop.arrival_min >= 480,
                    }
                )
    if not rows:
        return []

    df = pd.DataFrame(rows)
    csv_path = output_path / "green_task_service.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(10, 5.2))
    vehicle_order = sorted(df["vehicle_type_id"].unique())
    for vehicle_type in vehicle_order:
        sub = df[df["vehicle_type_id"] == vehicle_type]
        ax.scatter(sub["arrival_min"], sub["customer_id"], s=40, alpha=0.8, label=VEHICLE_LABELS.get(vehicle_type, vehicle_type), color=VEHICLE_COLORS.get(vehicle_type, "#666666"))
    ax.axvline(480, linestyle="--", linewidth=1.4, color="#d62828", label="16:00 policy threshold")
    ax.set_xlabel("Arrival time (minutes after 08:00)")
    ax.set_ylabel("Green customer ID")
    ax.set_title("Q2 green-task service schedule")
    ax.legend(frameon=False, ncol=3)
    ax.grid(alpha=0.2)
    fig_path = output_path / "green_task_schedule.png"
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return [str(csv_path), str(fig_path)]


def export_q3_event_figure(event_rows: list[dict], output_dir: Path) -> str | None:
    if not event_rows:
        return None
    output_path = ensure_dir(output_dir)
    df = pd.DataFrame(event_rows)
    compatibility_columns = {
        "delta_cost": "event_delta_cost",
        "changed_task_count": "event_changed_task_count",
        "changed_piece_count": "event_changed_piece_count",
        "new_route_count": "event_new_route_count",
        "existing_task_eta_change_total": "event_existing_task_eta_change_total",
        "existing_task_service_start_change_total": "event_existing_task_service_start_change_total",
        "new_task_count": "event_new_task_count",
        "new_task_eta_avg": "event_new_task_eta_avg",
    }
    for legacy_col, scoped_col in compatibility_columns.items():
        if legacy_col not in df and scoped_col in df:
            df[legacy_col] = df[scoped_col]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.flatten()

    bars = axes[0].bar(df["event_id"], df["delta_cost"], color="#355070")
    for bar, value in zip(bars, df["delta_cost"]):
        vertical_align = "bottom" if value >= 0 else "top"
        axes[0].text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1f}", ha="center", va=vertical_align, fontsize=9)
    axes[0].set_title("Event cost delta")
    axes[0].set_ylabel("RMB")
    axes[0].grid(axis="y", alpha=0.2)

    x = range(len(df))
    width = 0.25
    bars_changed = axes[1].bar([i - width for i in x], df["changed_task_count"], width=width, color="#e76f51", label="Changed tasks")
    bars_piece = axes[1].bar([i for i in x], df["changed_piece_count"], width=width, color="#8d99ae", label="Changed pieces")
    bars_new = axes[1].bar([i + width for i in x], df["new_route_count"], width=width, color="#2a9d8f", label="New routes")
    _annotate_bars(axes[1], bars_changed, fmt="{:.0f}", y_offset=0.3)
    _annotate_bars(axes[1], bars_piece, fmt="{:.0f}", y_offset=0.3)
    _annotate_bars(axes[1], bars_new, fmt="{:.0f}", y_offset=0.3)
    axes[1].set_xticks(list(x), df["event_id"].tolist())
    axes[1].set_title("Plan disturbance")
    axes[1].set_ylabel("Count")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.2)

    axes[2].plot(x, df["existing_task_eta_change_total"], marker="^", linewidth=2.0, color="#6d597a", label="Existing-task ETA delta")
    axes[2].plot(
        x,
        df["existing_task_service_start_change_total"],
        marker="o",
        linewidth=2.0,
        color="#f4a261",
        label="Existing-task service-start delta",
    )
    for idx, value in enumerate(df["existing_task_eta_change_total"]):
        axes[2].text(idx, value, f"{value:.0f}", ha="center", va="bottom", fontsize=9)
    for idx, value in enumerate(df["existing_task_service_start_change_total"]):
        axes[2].text(idx, value, f"{value:.0f}", ha="center", va="bottom", fontsize=9)
    axes[2].set_xticks(list(x), df["event_id"].tolist())
    axes[2].set_title("Existing-task timing changes")
    axes[2].set_ylabel("Minutes")
    axes[2].legend(frameon=False)
    axes[2].grid(alpha=0.2)

    bars_new_tasks = axes[3].bar([i - width / 2 for i in x], df["new_task_count"], width=width, color="#457b9d", label="New tasks")
    bars_new_eta = axes[3].bar([i + width / 2 for i in x], df["new_task_eta_avg"], width=width, color="#a8dadc", label="New-task avg ETA")
    _annotate_bars(axes[3], bars_new_tasks, fmt="{:.0f}", y_offset=0.3)
    _annotate_bars(axes[3], bars_new_eta, fmt="{:.1f}", y_offset=0.3)
    axes[3].set_xticks(list(x), df["event_id"].tolist())
    axes[3].set_title("New-task absorption")
    axes[3].set_ylabel("Count / minutes")
    axes[3].legend(frameon=False)
    axes[3].grid(alpha=0.2)

    fig.tight_layout()
    fig_path = output_path / "event_response.png"
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return str(fig_path)


def export_basic_figures(solution, context, output_dir: str | Path, problem: str | None = None, event_rows: list[dict] | None = None) -> list[str]:
    output_path = ensure_dir(output_dir)
    generated: list[str] = []
    generated.append(export_routes_figure(solution, context, output_path))
    generated.append(export_vehicle_usage_figure(solution, context, output_path))
    generated.append(export_cost_breakdown_figure(solution, output_path))

    tag = problem or solution.problem
    if tag == "q2":
        generated.extend(export_q2_green_task_outputs(solution, context, output_path))
    if tag == "q3":
        event_path = export_q3_event_figure(event_rows or [], output_path)
        if event_path:
            generated.append(event_path)
    return generated
