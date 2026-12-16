import shutil
import time
import pulp
from baselines import evaluate_schedule


def solve_optimal(tasks, vms, T_ref, Cost_ref, w=0.5, time_limit_seconds=None, msg=False):
    if not tasks or not vms:
        raise ValueError("At least one task and one VM are required")
    if T_ref <= 0 or Cost_ref <= 0:
        raise ValueError("Reference makespan and cost must be positive")
    if not 0 <= w <= 1:
        raise ValueError("w must be between 0 and 1")
    n, k = len(tasks), len(vms)
    prob = pulp.LpProblem("Cloud_Task_Allocation", pulp.LpMinimize)
    x = {(i, m): pulp.LpVariable(f"x_{i}_{m}", cat="Binary")
         for i in range(n) for m in range(k)} 
    T = pulp.LpVariable("T", lowBound=0, cat="Continuous")
    L = {m: pulp.lpSum((tasks[i]["p"] / vms[m]["s"]) * x[i, m] for i in range(n)) for m in range(k)} 
    Cost = pulp.lpSum(vms[m]["c"] * L[m] for m in range(k))
     
    prob += w * (T / T_ref) + (1.0 - w) * (Cost / Cost_ref), "Weighted_Objective"
    for i in range(n):
        prob += pulp.lpSum(x[i, m] for m in range(k)) == 1, f"Assign_Task_{i}"
    for m in range(k):
        prob += T >= L[m], f"Makespan_VM_{m}"
        prob += pulp.lpSum(tasks[i]["q"] * x[i, m] for i in range(n)) <= vms[m]["Q"], f"Memory_VM_{m}"

    cbc_path = shutil.which("cbc")
    solver = (
        pulp.COIN_CMD(path=cbc_path, msg=msg, timeLimit=time_limit_seconds)
        if cbc_path
        else pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit_seconds)
    )
    solver_start = time.perf_counter()
    status_code = prob.solve(solver)
    solver_seconds = time.perf_counter() - solver_start
    status = pulp.LpStatus.get(status_code, str(status_code))
    sol_status = getattr(prob, "sol_status", None)
    timed_out = (
        time_limit_seconds is not None
        and solver_seconds >= time_limit_seconds - 0.1
    )
    if status != "Optimal" or (
        sol_status is not None and sol_status != pulp.LpSolutionOptimal
    ) or timed_out:
        raise RuntimeError(
            f"CBC did not prove optimality (status={status}, sol_status={sol_status}, "
            f"elapsed={solver_seconds:.2f}s). Increase time limit or inspect solver log."
        )

    assignment = []
    for i in range(n):
        values = [pulp.value(x[i, m]) for m in range(k)]
        if any(value is None for value in values):
            raise RuntimeError(f"Solver returned missing assignment values for task index {i}")
        chosen = max(range(k), key=lambda m: values[m])
        if values[chosen] < 0.5 or sum(value > 0.5 for value in values) != 1:
            raise RuntimeError(f"Solver returned a non-integral or incomplete assignment for task index {i}")
        assignment.append(chosen)
    result = evaluate_schedule(assignment, tasks, vms)
    result.update({"objective": float(pulp.value(prob.objective)), "solver_status": status,
                   "solver_name": "CBC", "solver_seconds": solver_seconds, "binary_variables": n * k,
                   "constraint_count": len(prob.constraints)})
    return result