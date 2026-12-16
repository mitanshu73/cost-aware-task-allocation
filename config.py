from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
CSV_DIR = OUTPUT_DIR / "csv"
PLOT_DIR = OUTPUT_DIR / "plots"

CONFIG = {
    "tasks_csv": str(DATA_DIR / "tasks.csv"),
    "vms_csv": str(DATA_DIR / "vms.csv"),
    "num_instances": 30,
    "random_seed_start": 0,
    "weight": 0.5,
    "scalability_task_sizes": [12, 20, 30, 50, 75, 100],
    "scalability_vm_sizes": [3, 4, 5, 7, 10],
    "scalability_fixed_tasks": 8,
    "solver_time_limit_seconds": 60,
    "random_workload_min": 1.0,
    "random_workload_max": 8.0,
    "random_memory_min_gb": 1,
    "random_memory_max_gb": 5,
}


def ensure_output_dirs():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)