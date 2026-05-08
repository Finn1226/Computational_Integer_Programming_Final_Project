"""Run all three formulations on Dataset 1 for Question 3a.

This script solves each Dataset 1 instance with:
    F1: q1a natural formulation
    F2: q1b clique-strengthened formulation
    F3: q2 extended feasible-group formulation

For each formulation it solves both the LP relaxation and the integer model.

Usage:
    python run_dataset1.py
    python run_dataset1.py --instances 01 02 03
    python run_dataset1.py --solver-log
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from q1a import solve_natural
from q1b import solve_clique
from q2 import solve_extended


Solver = Callable[..., dict[str, Any]]


FORMULATIONS: list[tuple[str, Solver]] = [
    ("F1_natural", solve_natural),
    ("F2_clique_strengthened", solve_clique),
    ("F3_extended_partitioning", solve_extended),
]


CSV_COLUMNS = [
    "dataset",
    "instance",
    "formulation",
    "lp_status",
    "lp_value",
    "lp_runtime",
    "mip_status",
    "mip_value",
    "mip_bound",
    "mip_gap",
    "mip_nodes",
    "mip_runtime",
    "optimal",
    "extra_count_name",
    "extra_count_value",
]


def instance_label(path: Path) -> str:
    return path.stem.replace("instance_", "")


def numeric_or_blank(value: Any) -> Any:
    return "" if value is None else value


def summarize_pair(
    *,
    dataset: str,
    instance_path: Path,
    formulation_name: str,
    lp_result: dict[str, Any],
    mip_result: dict[str, Any],
) -> dict[str, Any]:
    extra_count_name = ""
    extra_count_value = ""
    if "clique_count" in mip_result:
        extra_count_name = "clique_count"
        extra_count_value = mip_result["clique_count"]
    elif "group_count" in mip_result:
        extra_count_name = "group_count"
        extra_count_value = mip_result["group_count"]

    return {
        "dataset": dataset,
        "instance": instance_label(instance_path),
        "formulation": formulation_name,
        "lp_status": lp_result.get("status"),
        "lp_value": numeric_or_blank(lp_result.get("objective_value")),
        "lp_runtime": numeric_or_blank(lp_result.get("runtime")),
        "mip_status": mip_result.get("status"),
        "mip_value": numeric_or_blank(mip_result.get("objective_value")),
        "mip_bound": numeric_or_blank(mip_result.get("objective_bound")),
        "mip_gap": numeric_or_blank(mip_result.get("mip_gap")),
        "mip_nodes": numeric_or_blank(mip_result.get("node_count")),
        "mip_runtime": numeric_or_blank(mip_result.get("runtime")),
        "optimal": mip_result.get("status") == "OPTIMAL",
        "extra_count_name": extra_count_name,
        "extra_count_value": extra_count_value,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def run_dataset1(
    *,
    dataset_dir: Path,
    output_dir: Path,
    time_limit: float,
    selected_instances: set[str] | None,
    solver_log: bool,
) -> None:
    instance_paths = sorted(dataset_dir.glob("instance_*.json"))
    if selected_instances is not None:
        wanted = {label.zfill(2) for label in selected_instances}
        instance_paths = [
            path for path in instance_paths if instance_label(path) in wanted
        ]

    if not instance_paths:
        raise ValueError("No Dataset 1 instances matched the requested selection.")

    rows: list[dict[str, Any]] = []
    raw_results: list[dict[str, Any]] = []

    for instance_path in instance_paths:
        label = instance_label(instance_path)
        print(f"Dataset 1 instance {label}")

        for formulation_name, solver in FORMULATIONS:
            print(f"  {formulation_name}: LP relaxation")
            lp_result = solver(
                instance_path,
                relax=True,
                time_limit=time_limit,
                output_flag=solver_log,
            )

            print(f"  {formulation_name}: integer solve")
            mip_result = solver(
                instance_path,
                relax=False,
                time_limit=time_limit,
                output_flag=solver_log,
            )

            row = summarize_pair(
                dataset="dataset1",
                instance_path=instance_path,
                formulation_name=formulation_name,
                lp_result=lp_result,
                mip_result=mip_result,
            )
            rows.append(row)
            raw_results.append(
                {
                    "dataset": "dataset1",
                    "instance": str(instance_path),
                    "formulation": formulation_name,
                    "lp_result": lp_result,
                    "mip_result": mip_result,
                    "summary": row,
                }
            )

            print(
                "    "
                f"LP={row['lp_value']} ({row['lp_status']}), "
                f"MIP={row['mip_value']} ({row['mip_status']}), "
                f"nodes={row['mip_nodes']}, time={row['mip_runtime']}"
            )

            write_csv(output_dir / "dataset1_results.csv", rows)
            write_json(output_dir / "dataset1_raw.json", raw_results)

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_dir": str(dataset_dir),
        "time_limit": time_limit,
        "instances": [instance_label(path) for path in instance_paths],
        "formulations": [name for name, _solver in FORMULATIONS],
    }
    write_json(output_dir / "dataset1_metadata.json", metadata)
    print(f"\nWrote {output_dir / 'dataset1_results.csv'}")
    print(f"Wrote {output_dir / 'dataset1_raw.json'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Q3a experiments on Dataset 1."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset1"),
        help="Directory containing Dataset 1 JSON instances.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory where result CSV/JSON files are written.",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=120.0,
        help="Gurobi time limit in seconds for each LP and MIP solve.",
    )
    parser.add_argument(
        "--instances",
        nargs="+",
        default=None,
        help="Optional instance numbers to run, e.g. --instances 01 02 03.",
    )
    parser.add_argument(
        "--solver-log",
        action="store_true",
        help="Show Gurobi logs. By default only progress summaries are printed.",
    )
    args = parser.parse_args()

    run_dataset1(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        time_limit=args.time_limit,
        selected_instances=set(args.instances) if args.instances else None,
        solver_log=args.solver_log,
    )


if __name__ == "__main__":
    main()
