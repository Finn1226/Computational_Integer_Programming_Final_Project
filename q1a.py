"""Natural ILP formulation for the exam scheduling project.

Usage:
    python q1a_natural.py dataset1/instance_01.json --time-limit 120
    python q1a_natural.py dataset1/instance_01.json --relax --quiet
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Instance:
    m: int
    n: int
    R: int
    r: list[int]
    edges: list[tuple[int, int]]


def load_instance(path: str | Path) -> Instance:
    """Read one project instance from its JSON file."""
    with Path(path).open() as f:
        data = json.load(f)

    return Instance(
        m=int(data["m"]),
        n=int(data["n"]),
        R=int(data["R"]),
        r=[int(value) for value in data["r"]],
        edges=[(int(i), int(k)) for i, k in data["edges"]],
    )


def build_natural_model(
    instance: Instance,
    *,
    relax: bool = False,
    time_limit: float | None = None,
    output_flag: bool = True,
    add_linking: bool = False,
) -> tuple[Any, Any, Any]:
    """Build the natural formulation from Question 1a.

    Decision variables:
        x[i,j] = 1 if exam i is scheduled in slot j.
        y[j] = 1 if slot j is used.

    Objective:
        minimize sum_j y[j]

    Constraints:
        sum_j x[i,j] = 1                                  for each exam i
        sum_i r_i x[i,j] <= R y[j]                        for each slot j
        x[i,j] + x[k,j] <= 1                              for each edge (i,k), slot j
        x[i,j], y[j] binary                               unless relax=True

    The optional x[i,j] <= y[j] constraints are valid but redundant for the
    integer model because r_i > 0 and the capacity constraints already force
    y[j] = 1 whenever an exam is assigned to slot j. They are off by default so
    the implementation matches the written natural formulation exactly.
    """
    import gurobipy as gp
    from gurobipy import GRB

    exams = range(1, instance.m + 1)
    slots = range(1, instance.n + 1)
    var_type = GRB.CONTINUOUS if relax else GRB.BINARY

    model = gp.Model("q1a_natural_exam_scheduling")
    model.Params.OutputFlag = 1 if output_flag else 0
    if time_limit is not None:
        model.Params.TimeLimit = time_limit

    x = model.addVars(exams, slots, lb=0.0, ub=1.0, vtype=var_type, name="x")
    y = model.addVars(slots, lb=0.0, ub=1.0, vtype=var_type, name="y")

    model.setObjective(gp.quicksum(y[j] for j in slots), GRB.MINIMIZE)

    model.addConstrs(
        (gp.quicksum(x[i, j] for j in slots) == 1 for i in exams),
        name="assign_once",
    )

    model.addConstrs(
        (
            gp.quicksum(instance.r[i - 1] * x[i, j] for i in exams)
            <= instance.R * y[j]
            for j in slots
        ),
        name="proctor_capacity",
    )

    model.addConstrs(
        (x[i, j] + x[k, j] <= 1 for i, k in instance.edges for j in slots),
        name="conflict",
    )

    if add_linking:
        model.addConstrs(
            (x[i, j] <= y[j] for i in exams for j in slots),
            name="link_exam_to_used_slot",
        )

    model.update()
    return model, x, y


def status_name(status_code: int) -> str:
    try:
        from gurobipy import GRB
    except ImportError:
        return str(status_code)

    names = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INTERRUPTED: "INTERRUPTED",
        GRB.SUBOPTIMAL: "SUBOPTIMAL",
    }
    return names.get(status_code, str(status_code))


def solve_natural(
    instance_path: str | Path,
    *,
    relax: bool = False,
    time_limit: float | None = None,
    output_flag: bool = True,
    add_linking: bool = False,
) -> dict[str, Any]:
    """Solve one instance and return solver metrics plus the schedule if any."""
    instance = load_instance(instance_path)
    model, x, y = build_natural_model(
        instance,
        relax=relax,
        time_limit=time_limit,
        output_flag=output_flag,
        add_linking=add_linking,
    )
    model.optimize()

    result: dict[str, Any] = {
        "instance": str(instance_path),
        "formulation": "F1_natural",
        "relaxation": relax,
        "status": status_name(model.Status),
        "runtime": getattr(model, "Runtime", None),
        "node_count": getattr(model, "NodeCount", None),
        "objective_value": None,
        "objective_bound": None,
        "mip_gap": None,
        "used_slots": [],
        "schedule": {},
    }

    if model.SolCount > 0:
        result["objective_value"] = model.ObjVal
        result["objective_bound"] = getattr(model, "ObjBound", None)
        result["mip_gap"] = getattr(model, "MIPGap", None) if not relax else None

        if not relax:
            used_slots = [j for j in range(1, instance.n + 1) if y[j].X > 0.5]
            schedule = {
                str(i): next(
                    j for j in range(1, instance.n + 1) if x[i, j].X > 0.5
                )
                for i in range(1, instance.m + 1)
            }
            result["used_slots"] = used_slots
            result["schedule"] = schedule

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Solve the Question 1a natural exam scheduling ILP with Gurobi."
    )
    parser.add_argument("instance", help="Path to an instance_XX.json file.")
    parser.add_argument(
        "--relax",
        action="store_true",
        help="Solve the LP relaxation instead of the integer model.",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=None,
        help="Gurobi wall-clock time limit in seconds.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress Gurobi solver log output.",
    )
    parser.add_argument(
        "--add-linking",
        action="store_true",
        help="Add valid constraints x[i,j] <= y[j]. Off by default.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write the result summary as JSON.",
    )
    args = parser.parse_args()

    result = solve_natural(
        args.instance,
        relax=args.relax,
        time_limit=args.time_limit,
        output_flag=not args.quiet,
        add_linking=args.add_linking,
    )

    print(json.dumps(result, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
