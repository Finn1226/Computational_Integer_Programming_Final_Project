"""Clique-strengthened ILP formulation for the exam scheduling project.

Usage:
    python q1b.py dataset1/instance_01.json --time-limit 120
    python q1b.py dataset1/instance_01.json --relax --quiet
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


def maximal_cliques(instance: Instance, *, min_size: int = 2) -> list[tuple[int, ...]]:
    """Enumerate maximal cliques with Bron-Kerbosch and pivoting.

    Size-one cliques are not useful for the conflict strengthening, so the
    default is to keep only cliques with at least two exams.
    """
    adjacency = build_adjacency(instance)
    cliques: list[tuple[int, ...]] = []

    def bron_kerbosch(r: set[int], p: set[int], x: set[int]) -> None:
        if not p and not x:
            if len(r) >= min_size:
                cliques.append(tuple(sorted(r)))
            return

        pivot_candidates = p | x
        if pivot_candidates:
            pivot = max(pivot_candidates, key=lambda vertex: len(p & adjacency[vertex]))
            candidates = p - adjacency[pivot]
        else:
            candidates = set(p)

        for vertex in list(candidates):
            bron_kerbosch(
                r | {vertex},
                p & adjacency[vertex],
                x & adjacency[vertex],
            )
            p.remove(vertex)
            x.add(vertex)

    bron_kerbosch(set(), set(range(1, instance.m + 1)), set())
    cliques.sort(key=lambda clique: (len(clique), clique), reverse=True)
    return cliques


def build_clique_model(
    instance: Instance,
    *,
    relax: bool = False,
    time_limit: float | None = None,
    output_flag: bool = True,
    add_linking: bool = False,
) -> tuple[Any, Any, Any, list[tuple[int, ...]]]:
    """Build the clique-strengthened formulation from Question 1b.

    This keeps the natural assignment, capacity, objective, and binary
    constraints from Q1a. It replaces the edge constraints

        x[i,j] + x[i',j] <= 1

    with clique constraints

        sum_{i in C} x[i,j] <= 1

    for every maximal clique C in the conflict graph and every time slot j.
    """
    import gurobipy as gp
    from gurobipy import GRB

    exams = range(1, instance.m + 1)
    slots = range(1, instance.n + 1)
    var_type = GRB.CONTINUOUS if relax else GRB.BINARY
    cliques = maximal_cliques(instance)

    model = gp.Model("q1b_clique_exam_scheduling")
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
        (
            gp.quicksum(x[i, j] for i in clique) <= 1
            for clique_index, clique in enumerate(cliques)
            for j in slots
        ),
        name="clique_conflict",
    )

    if add_linking:
        model.addConstrs(
            (x[i, j] <= y[j] for i in exams for j in slots),
            name="link_exam_to_used_slot",
        )

    model.update()
    return model, x, y, cliques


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


def solve_clique(
    instance_path: str | Path,
    *,
    relax: bool = False,
    time_limit: float | None = None,
    output_flag: bool = True,
    add_linking: bool = False,
) -> dict[str, Any]:
    """Solve one instance and return solver metrics plus the schedule if any."""
    instance = load_instance(instance_path)
    model, x, y, cliques = build_clique_model(
        instance,
        relax=relax,
        time_limit=time_limit,
        output_flag=output_flag,
        add_linking=add_linking,
    )
    model.optimize()

    result: dict[str, Any] = {
        "instance": str(instance_path),
        "formulation": "F2_clique_strengthened",
        "relaxation": relax,
        "status": status_name(model.Status),
        "runtime": getattr(model, "Runtime", None),
        "node_count": getattr(model, "NodeCount", None),
        "objective_value": None,
        "objective_bound": None,
        "mip_gap": None,
        "clique_count": len(cliques),
        "max_clique_size": max((len(clique) for clique in cliques), default=0),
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
        description=(
            "Solve the Question 1b clique-strengthened exam scheduling ILP "
            "with Gurobi."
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

    result = solve_clique(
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
