from math import isclose


def validate_inputs(tasks, vms):
    if not tasks or not vms:
        raise ValueError("At least one task and one VM are required")
    task_ids = [t["id"] for t in tasks]
    vm_ids = [v["id"] for v in vms]
    if len(set(task_ids)) != len(task_ids):
        raise ValueError("Task IDs must be unique")
    if len(set(vm_ids)) != len(vm_ids):
        raise ValueError("VM IDs must be unique")
    for t in tasks:
        if t["p"] <= 0 or t["q"] < 0:
            raise ValueError(f"Invalid task parameters: {t}")
    for v in vms:
        if v["s"] <= 0 or v["c"] < 0 or v["Q"] < 0:
            raise ValueError(f"Invalid VM parameters: {v}")


def validate_schedule(result, tasks, vms, tolerance=1e-6):
    validate_inputs(tasks, vms)
    assignment = result.get("assignment")
    if assignment is None or len(assignment) != len(tasks):
        raise ValueError("Assignment must contain exactly one VM index per task")
    if any(not isinstance(m, int) or m < 0 or m >= len(vms) for m in assignment):
        raise ValueError("Assignment contains an invalid VM index")
    
    loads = [0.0] * len(vms)
    memory = [0.0] * len(vms)
    for task, m in zip(tasks, assignment):
        loads[m] += task["p"] / vms[m]["s"]
        memory[m] += task["q"]
    for m, vm in enumerate(vms):
        if memory[m] > vm["Q"] + tolerance:
            raise ValueError(f"VM {vm['id']} memory capacity exceeded")
        
    makespan = max(loads, default=0.0)
    cost = sum(vms[m]["c"] * loads[m] for m in range(len(vms)))
    
    if "loads" in result and any(not isclose(a, b, abs_tol=tolerance) for a, b in zip(loads, result["loads"])):
        raise ValueError("Reported machine loads do not match independently recomputed loads")
    if "mem_used" in result and any(not isclose(a, b, abs_tol=tolerance) for a, b in zip(memory, result["mem_used"])):
        raise ValueError("Reported memory use does not match independently recomputed memory")
    if "T" in result and not isclose(makespan, result["T"], abs_tol=tolerance):
        raise ValueError("Reported makespan does not match independently recomputed makespan")
    if "Cost" in result and not isclose(cost, result["Cost"], abs_tol=tolerance):
        raise ValueError("Reported cost does not match independently recomputed cost")
    return {"loads": loads, "mem_used": memory, "T": makespan, "Cost": cost,
            "memory_utilization_pct": [100 * memory[m] / vms[m]["Q"] if vms[m]["Q"] else 0.0 for m in range(len(vms))]}