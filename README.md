# Cost-Aware Task Allocation on Cloud Machines

**Team:** PRs
**Members:** Dhruv Reddy Sambavaram (BA2025012), Mitanshu Anghan (BA2025002), Saiprathap Reddy (BA2025050)

## 1. Project overview

This project assigns independent computing tasks to heterogeneous virtual machines (VMs). It minimizes the approved weighted, normalized combination of makespan and execution cost while respecting each VM's aggregate memory capacity. The mathematical formulation is unchanged from the approved proposal.

## 2. Mathematical model

For task `i` and VM `m`, binary `x[i,m]` equals one when task `i` is assigned to VM `m`.

- VM load: `L[m] = sum_i (p[i] / s[m]) * x[i,m]`
- Total cost: `C = sum_m c[m] * L[m]`
- Objective: `min w * T/T_ref + (1-w) * C/C_ref`
- Assignment: `sum_m x[i,m] = 1` for every task
- Makespan: `T >= L[m]` for every VM
- Memory: `sum_i q[i] * x[i,m] <= Q[m]` for every VM
- Domains: `x[i,m]` binary and `T >= 0`

## 3. Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
```

PuLP uses CBC. PuLP's bundled CBC solver is used when available; otherwise an installed `cbc` executable on PATH is detected.

## 4. Run

```bash
python run_experiments.py
```

All CSV files are written to `outputs/csv/` and figures to `outputs/plots/`.


## 5. Configuration and scalability

Edit `CONFIG` in `config.py` to change the number of random instances, random seed range, weight, task-size sweep, VM-size sweep, fixed task count for the VM sweep, and CBC time limit. The default scalability study tests 12, 20, 30, 50, 75 and 100 tasks with 3 VMs, and 8 tasks with 3, 4, 5, 7 and 10 VMs.

The fixed benchmark's 12 tasks and 3 VM profiles remain unchanged. Synthetic VM capacity generation is documented in `instances.py` and ensures the Round-Robin baseline is feasible for the generated task count. Solver times are environment-dependent. Runs that do not prove optimality are recorded as not proven optimal and are excluded from optimal-solution runtime plots.

## 6. Important modelling assumptions and limitations

Tasks are independent and non-preemptive. Each task is assigned wholly to one VM. Tasks assigned to the same VM contribute sequentially to its processing load. Memory is reserved statically as the sum of the memory requirements of all tasks assigned to a VM. Processing speeds and hourly prices are fixed. This is a simulation; it does not deploy tasks to a live cloud provider.

## 7. Output guide

- `exp1_comparison.csv`, `exp1_assignments.csv`: fixed benchmark.
- `exp2_instance_results.csv`, `exp2_summary.csv`: 30 seeded instances and descriptive statistics.
- `exp3_weight_sensitivity.csv`: eleven weight values from 0.0 to 1.0.
- `exp4_scalability.csv`: task/VM scaling outcomes, binary-variable counts, solve time and solver status.
- `exp5_memory_utilization.csv`: VM-level memory usage and utilization.