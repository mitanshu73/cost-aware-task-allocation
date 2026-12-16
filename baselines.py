from validation import validate_inputs


def evaluate_schedule(assignment, tasks, vms):
    validate_inputs(tasks, vms)
    if len(assignment) != len(tasks):
        raise ValueError("Assignment length must equal number of tasks")
    loads = [0.0] * len(vms)
    mem_used = [0.0] * len(vms)
    for task, m in zip(tasks, assignment):
        if not isinstance(m, int) or not 0 <= m < len(vms):
            raise ValueError(f"Invalid VM index {m}")
        loads[m] += task["p"] / vms[m]["s"]
        mem_used[m] += task["q"]
    return {"assignment": list(assignment), "loads": loads, "mem_used": mem_used,
            "T": max(loads, default=0.0),
            "Cost": sum(vms[m]["c"] * loads[m] for m in range(len(vms)))}


def round_robin(tasks, vms):
    if not vms:
        raise ValueError("At least one VM is required")
    assignment = [i % len(vms) for i in range(len(tasks))]
    result = evaluate_schedule(assignment, tasks, vms)
    if any(result["mem_used"][m] > vms[m]["Q"] + 1e-9 for m in range(len(vms))):
        raise ValueError("Round-Robin assignment is infeasible under VM memory limits")
    return result


def greedy(tasks, vms):
    if not vms:
        raise ValueError("At least one VM is required")
    assignment = [None] * len(tasks)
    loads = [0.0] * len(vms)
    memory = [0.0] * len(vms)
    ordered = sorted(enumerate(tasks), key=lambda pair: (-pair[1]["p"], str(pair[1]["id"])))
    for position, task in ordered:
        feasible = [m for m in range(len(vms)) if memory[m] + task["q"] <= vms[m]["Q"] + 1e-9]
        if not feasible:
            raise ValueError(f"Task {task['id']} cannot fit on any VM")
        chosen = min(feasible, key=lambda m: (loads[m], m))
        assignment[position] = chosen
        loads[chosen] += task["p"] / vms[chosen]["s"]
        memory[chosen] += task["q"]
    return evaluate_schedule(assignment, tasks, vms)