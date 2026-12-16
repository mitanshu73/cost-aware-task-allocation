import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONFIG, CSV_DIR, PLOT_DIR, ensure_output_dirs
from instances import get_worked_example, generate_instance
from baselines import round_robin, greedy
from model import solve_optimal
from metrics import objective_value, summarize_records
from validation import validate_schedule


def check(result, tasks, vms):
    validate_schedule(result, tasks, vms)


def print_table(title, df):
    print(f"\n{'=' * 72}")
    print(title)
    print('=' * 72)
    print(df.to_string(index=False))


def experiment_1():
    tasks, vms = get_worked_example(); w = CONFIG["weight"]
    rr = round_robin(tasks, vms); tr, cr = rr["T"], rr["Cost"]
    gr = greedy(tasks, vms); opt = solve_optimal(tasks, vms, tr, cr, w)
    methods = {"Round-Robin": rr, "Greedy": gr, "MILP": opt}
    if opt["objective"] > objective_value(gr, tr, cr, w) + 1e-6 or opt["objective"] > objective_value(rr, tr, cr, w) + 1e-6:
        raise AssertionError("Optimal MILP objective is worse than a feasible baseline")
    rows = []
    for name, result in methods.items():
        check(result, tasks, vms)
        result["objective"] = objective_value(result, tr, cr, w)
        rows.append({"Method": name, "Makespan_hours": result["T"], "Cost": result["Cost"],
                     "Objective": result["objective"], "Solver_seconds": result.get("solver_seconds", 0.0)})
    pd.DataFrame(rows).to_csv(CSV_DIR / "exp1_comparison.csv", index=False)
    assignment_rows = []
    for i, task in enumerate(tasks):
        assignment_rows.append({"Task_ID": task["id"], "Workload": task["p"], "Memory_GB": task["q"],
                                **{f"{name}_VM": vms[result["assignment"][i]]["name"] for name, result in methods.items()}})
    pd.DataFrame(assignment_rows).to_csv(CSV_DIR / "exp1_assignments.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.8)); x = np.arange(len(vms)); width = .25
    for j, name in enumerate(methods):
        ax.bar(x + (j-1)*width, methods[name]["loads"], width, label=name)
    ax.set_xticks(x, [vm["name"] for vm in vms], rotation=10); ax.set_ylabel("Sequential load (hours)")
    ax.set_title("Experiment 1 — Machine loads"); ax.legend(); ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(PLOT_DIR / "exp1_machine_loads.png", dpi=180); plt.close(fig)
    display_df = pd.DataFrame(rows).rename(columns={
        "Makespan_hours": "Makespan (h)", "Cost": "Cost ($)",
        "Solver_seconds": "Solver (s)"
    })
    print_table("Experiment 1: Fixed Benchmark (12 tasks, 3 VMs, w = 0.5)", display_df.round(4))


def experiment_2():
    n_instances, w = CONFIG["num_instances"], CONFIG["weight"]
    records = []
    for seed in range(CONFIG["random_seed_start"], CONFIG["random_seed_start"] + n_instances):
        tasks, vms = generate_instance(seed)
        rr = round_robin(tasks, vms); gr = greedy(tasks, vms)
        tr, cr = rr["T"], rr["Cost"]
        opt = solve_optimal(tasks, vms, tr, cr, w)
        for name, res in [("RR", rr), ("Greedy", gr), ("MILP", opt)]: check(res, tasks, vms)
        if opt["objective"] > objective_value(gr, tr, cr, w) + 1e-6 or opt["objective"] > objective_value(rr, tr, cr, w) + 1e-6:
            raise AssertionError(f"Seed {seed}: MILP objective is worse than a feasible baseline")
        for name, res in [("RR", rr), ("Greedy", gr), ("MILP", opt)]:
            records.append({"Seed": seed, "Method": name, "Makespan_hours": res["T"], "Cost": res["Cost"],
                            "Objective": objective_value(res, tr, cr, w),
                            "Solver_seconds": res.get("solver_seconds", 0.0)})
    df = pd.DataFrame(records); df.to_csv(CSV_DIR / "exp2_instance_results.csv", index=False)
    summary = df.groupby("Method").agg({"Makespan_hours":["mean","std","min","max"],
        "Cost":["mean","std","min","max"], "Objective":["mean","std","min","max"],
        "Solver_seconds":["mean","std","min","max"]})
    summary.to_csv(CSV_DIR / "exp2_summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    order = ["RR", "Greedy", "MILP"]
    for ax, metric, title, ylabel in zip(axes, ["Makespan_hours","Cost","Objective"],
                                         ["Average makespan","Average cost","Average objective"],
                                         ["Hours","Cost ($)","Normalized objective"]):
        means = df.groupby("Method")[metric].mean().reindex(order)
        stds = df.groupby("Method")[metric].std().reindex(order).fillna(0)
        ax.bar(order, means, yerr=stds, capsize=4); ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=.25)
    fig.suptitle(f"Experiment 2 — {n_instances} reproducible random instances (mean ± SD)")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "exp2_statistics.png", dpi=180); plt.close(fig)
    compact = []
    for method in ["RR", "Greedy", "MILP"]:
        sub = df[df["Method"] == method]
        compact.append({
            "Method": method,
            "Makespan (h)": f"{sub['Makespan_hours'].mean():.2f} ± {sub['Makespan_hours'].std():.2f}",
            "Cost ($)": f"{sub['Cost'].mean():.2f} ± {sub['Cost'].std():.2f}",
            "Objective": f"{sub['Objective'].mean():.4f} ± {sub['Objective'].std():.4f}",
            "Solver (s)": f"{sub['Solver_seconds'].mean():.3f}",
        })
    print_table(f"Experiment 2: {n_instances} Seeded Instances (Mean ± SD)", pd.DataFrame(compact))


def experiment_3():
    tasks, vms = get_worked_example(); rr = round_robin(tasks, vms); tr, cr = rr["T"], rr["Cost"]
    rows = []
    for w in np.linspace(0, 1, 11):
        opt = solve_optimal(tasks, vms, tr, cr, float(w)); check(opt, tasks, vms)
        rows.append({"Weight_time": round(float(w),1), "Makespan_hours": opt["T"], "Cost": opt["Cost"],
                     "Objective": opt["objective"], "Solver_seconds": opt["solver_seconds"]})
    df = pd.DataFrame(rows); df.to_csv(CSV_DIR / "exp3_weight_sensitivity.csv", index=False)
    grouped = df.groupby(["Makespan_hours","Cost"], as_index=False).agg(Weights=("Weight_time", lambda s: ", ".join(f"{x:.1f}" for x in s)))
    fig, ax = plt.subplots(figsize=(7.5,5)); ax.plot(df.Makespan_hours, df.Cost, marker="o", linewidth=1.8)
    for _, row in grouped.iterrows():
        ax.annotate("w=" + row.Weights, (row.Makespan_hours,row.Cost), xytext=(6,6), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Makespan (hours)"); ax.set_ylabel("Total cost ($)"); ax.set_title("Experiment 3 — Time–cost trade-off"); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(PLOT_DIR / "exp3_weight_sensitivity.png", dpi=180); plt.close(fig)
    display_df = df.rename(columns={
        "Weight_time": "w", "Makespan_hours": "Makespan (h)",
        "Cost": "Cost ($)", "Solver_seconds": "Solver (s)"
    })
    print_table("Experiment 3: Weight Sensitivity (w = 0.0 .. 1.0)", display_df.round(4))


def run_scalability_case(num_tasks, num_vms, seed, label):
    print(f"  Running {label}...", flush=True)
    tasks, vms = generate_instance(seed, num_tasks=num_tasks, num_vms=num_vms)
    rr = round_robin(tasks, vms); tr, cr = rr["T"], rr["Cost"]
    start = time.perf_counter()
    try:
        opt = solve_optimal(tasks, vms, tr, cr, CONFIG["weight"],
                            time_limit_seconds=CONFIG["solver_time_limit_seconds"])
        elapsed = time.perf_counter() - start
        check(opt, tasks, vms)
        print(f"    -> {opt['solver_status']} in {opt['solver_seconds']:.2f}s", flush=True)
        return {"Test":label,"Tasks":num_tasks,"VMs":num_vms,"Binary_variables":num_tasks*num_vms,"Constraint_count":num_tasks+2*num_vms,
                "Status":opt["solver_status"],"Solver_seconds":opt["solver_seconds"],"Makespan_hours":opt["T"],
                "Cost":opt["Cost"],"Objective":opt["objective"],"Error":""}
    except Exception as exc:
        elapsed = time.perf_counter() - start
        print(f"    -> Not proven optimal in {elapsed:.2f}s", flush=True)
        return {"Test":label,"Tasks":num_tasks,"VMs":num_vms,"Binary_variables":num_tasks*num_vms,"Constraint_count":num_tasks+2*num_vms,
                "Status":"Not proven optimal","Solver_seconds":np.nan,"Makespan_hours":np.nan,
                "Cost":np.nan,"Objective":np.nan,"Error":str(exc)}


def experiment_4():
    rows = []
    for idx, n in enumerate(CONFIG["scalability_task_sizes"]):
        rows.append(run_scalability_case(n, 3, 1000+idx, f"Vary tasks: {n} tasks, 3 VMs"))
    for idx, m in enumerate(CONFIG["scalability_vm_sizes"]):
        rows.append(run_scalability_case(CONFIG["scalability_fixed_tasks"], m, 2000+idx,
                                         f"Vary VMs: {CONFIG['scalability_fixed_tasks']} tasks, {m} VMs"))
    df = pd.DataFrame(rows); df.to_csv(CSV_DIR / "exp4_scalability.csv", index=False)
    fig, axes = plt.subplots(1,2,figsize=(11,4.5))
    task_df = df[df.Test.str.startswith("Vary tasks") & (df.Status=="Optimal")]
    vm_df = df[df.Test.str.startswith("Vary VMs") & (df.Status=="Optimal")]
    axes[0].plot(task_df.Tasks, task_df.Solver_seconds, marker="o"); axes[0].set_xlabel("Number of tasks (3 VMs)")
    axes[1].plot(vm_df.VMs, vm_df.Solver_seconds, marker="o"); axes[1].set_xlabel(f"Number of VMs ({CONFIG['scalability_fixed_tasks']} tasks)")
    for ax in axes: ax.set_ylabel("CBC solve time (seconds)"); ax.grid(alpha=.25)
    fig.suptitle("Experiment 4 — MILP scalability (only proven-optimal runs plotted)")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "exp4_scalability.png", dpi=180); plt.close(fig)
    display_df = df[["Test", "Binary_variables", "Status", "Solver_seconds", "Makespan_hours", "Cost", "Objective"]].rename(columns={
        "Binary_variables": "Vars", "Solver_seconds": "Solver (s)",
        "Makespan_hours": "Makespan (h)", "Cost": "Cost ($)"
    })
    print_table(f"Experiment 4: Scalability ({CONFIG['solver_time_limit_seconds']}s solver time limit)", display_df.round(4))


def experiment_5():
    tasks, vms = get_worked_example(); rr = round_robin(tasks,vms); tr,cr=rr["T"],rr["Cost"]
    results = {"Round-Robin":rr,"Greedy":greedy(tasks,vms),"MILP":solve_optimal(tasks,vms,tr,cr,CONFIG["weight"])}
    rows=[]
    for method,res in results.items():
        details=validate_schedule(res,tasks,vms)
        for m,vm in enumerate(vms):
            rows.append({"Method":method,"VM":vm["name"],"Memory_used_GB":details["mem_used"][m],
                         "Memory_capacity_GB":vm["Q"],"Memory_utilization_pct":details["memory_utilization_pct"][m],
                         "Sequential_load_hours":details["loads"][m]})
    df=pd.DataFrame(rows); df.to_csv(CSV_DIR/"exp5_memory_utilization.csv",index=False)
    pivot=df.pivot(index="VM",columns="Method",values="Memory_utilization_pct")
    ax=pivot.plot(kind="bar",figsize=(8,4.8)); ax.set_ylabel("Memory utilization (%)"); ax.set_title("Experiment 5 — VM memory utilization")
    ax.grid(axis="y",alpha=.25); plt.tight_layout(); plt.savefig(PLOT_DIR/"exp5_memory_utilization.png",dpi=180); plt.close()
    display_df = df.rename(columns={
        "Memory_used_GB": "Used (GB)", "Memory_capacity_GB": "Cap (GB)",
        "Memory_utilization_pct": "Util (%)", "Sequential_load_hours": "Load (h)"
    })
    print_table("Experiment 5: VM Memory Utilization", display_df.round(2))


def main():
    ensure_output_dirs()
    (CSV_DIR/"experiment_config.json").write_text(json.dumps(CONFIG,indent=2))
    experiment_1(); experiment_2(); experiment_3(); experiment_4(); experiment_5()
    print(f"\nAll completed experiments saved under: {CSV_DIR} and {PLOT_DIR}")

if __name__ == "__main__": main()