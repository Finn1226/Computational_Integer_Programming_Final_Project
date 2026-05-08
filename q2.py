"""Extended feasible-group formulation for the exam scheduling project.

Usage:
    python q2.py dataset1/instance_01.json --time-limit 120
    python q2.py dataset1/instance_01.json --relax --quiet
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


def build_adjacency(instance: Instance) -> dict[int, set[int]]:
    adjacency = {i: set() for i in range(1, instance.m + 1)}
    for i, k in instance.edges:
        adjacency[i].add(k)
        adjacency[k].add(i)
    return adjacency


def enumerate_feasible_groups(instance: Instance) -> list[tuple[int, ...]]:
    """Enumerate all nonempty feasible groups for one time slot.

    A feasible group is a stable set in the conflict graph whose total proctor
    requirement is at most R. The recursive search only grows a group with exams
    that do not conflict with the exams already selected.
    """
    adjacency = build_adjacency(instance)
    groups: list[tuple[int, ...]] = []

    def search(group: list[int], candidates: list[int], remaining_capacity: int) -> None:
        for position, exam in enumerate(candidates):
            proctors = instance.r[exam - 1]
            if proctors > remaining_capacity:
                continue

            next_group = group + [exam]
            groups.append(tuple(next_group))

            next_candidates = [
                other
                for other in candidates[position + 1 :]
                if other not in adjacency[exam]
            ]
            search(next_group, next_candidates, remaining_capacity - proctors)

    search([], list(range(1, instance.m + 1)), instance.R)
    return groups


def build_extended_model(
    instance: Instance,
    *,
    relax: bool = False,
    time_limit: float | None = None,
    output_flag: bool = True,
    covering: bool = False,
) -> tuple[Any, Any, list[tuple[int, ...]]]:
    """Build the extended feasible-group formulation from Question 2a.

    Variable:
        z[S] = 1 if feasible group S is selected as one time slot.

    Objective:
        minimize sum_S z[S]

    Set partitioning constraints, used by default:
        sum_{S: i in S} z[S] = 1      for each exam i

    If covering=True, the equality is replaced by >= 1. The assignment asks for
    a discussion of both styles; the partitioning form is the direct scheduling
    model because each exam is assigned exactly once.
    """
    import gurobipy as gp
    from gurobipy import GRB

    exams = range(1, instance.m + 1)
    groups = enumerate_feasible_groups(instance)
    groups_containing_exam = {i: [] for i in exams}
    for group_index, group in enumerate(groups):
        for exam in group:
            groups_containing_exam[exam].append(group_index)

    var_type = GRB.CONTINUOUS if relax else GRB.BINARY
    model = gp.Model("q2_extended_exam_scheduling")
    model.Params.OutputFlag = 1 if output_flag else 0
    if time_limit is not None:
        model.Params.TimeLimit = time_limit

    z = model.addVars(
        range(len(groups)),
        lb=0.0,
        ub=1.0,
        vtype=var_type,
        name="z",
    )

    model.setObjective(gp.quicksum(z[g] for g in range(len(groups))), GRB.MINIMIZE)

    if covering:
        model.addConstrs(
            (
                gp.quicksum(z[g] for g in groups_containing_exam[i]) >= 1
                for i in exams
            ),
            name="cover_exam",
        )
    else:
        model.addConstrs(
            (
                gp.quicksum(z[g] for g in groups_containing_exam[i]) == 1
                for i in exams
            ),
            name="partition_exam",
        )

    model.update()
    return model, z, groups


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


def solve_extended(
    instance_path: str | Path,
    *,
    relax: bool = False,
    time_limit: float | None = None,
    output_flag: bool = True,
    covering: bool = False,
) -> dict[str, Any]:
    """Solve one instance and return solver metrics plus selected groups."""
    instance = load_instance(instance_path)
    model, z, groups = build_extended_model(
        instance,
        relax=relax,
        time_limit=time_limit,
        output_flag=output_flag,
        covering=covering,
    )
    model.optimize()

    result: dict[str, Any] = {
        "instance": str(instance_path),
        "formulation": "F3_extended_covering" if covering else "F3_extended_partitioning",
        "relaxation": relax,
        "status": status_name(model.Status),
        "runtime": getattr(model, "Runtime", None),
        "node_count": getattr(model, "NodeCount", None),
        "objective_value": None,
        "objective_bound": None,
        "mip_gap": None,
        "group_count": len(groups),
        "selected_groups": [],
        "schedule": {},
    }

    if model.SolCount > 0:
        result["objective_value"] = model.ObjVal
        result["objective_bound"] = getattr(model, "ObjBound", None)
        result["mip_gap"] = getattr(model, "MIPGap", None) if not relax else None

        if not relax:
            selected_group_indices = [
                group_index
                for group_index in range(len(groups))
                if z[group_index].X > 0.5
            ]
            selected_groups = [
                list(groups[group_index]) for group_index in selected_group_indices
            ]
            result["selected_groups"] = selected_groups

            if not covering:
                schedule = {}
                for slot, group in enumerate(selected_groups, start=1):
                    for exam in group:
                        schedule[str(exam)] = slot
                result["schedule"] = dict(sorted(schedule.items(), key=lambda item: int(item[0])))

    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Solve the Question 2 extended feasible-group formulation with Gurobi."
        )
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
        "--covering",
        action="store_true",
        help="Use set covering constraints >= 1 instead of partitioning = 1.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write the result summary as JSON.",
    )
    args = parser.parse_args()

    result = solve_extended(
        args.instance,
        relax=args.relax,
        time_limit=args.time_limit,
        output_flag=not args.quiet,
        covering=args.covering,
    )

    print(json.dumps(result, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
