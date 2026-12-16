import csv
from pathlib import Path
import numpy as np
from config import CONFIG


def _parse_id(raw_value):
    text = str(raw_value).strip()
    if not text:
        raise ValueError("ID value cannot be empty")
    return int(text) if text.isdigit() else text


def _read_csv_rows(path, required_columns):
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(f"CSV file has no header row: {csv_path}")
        missing = [col for col in required_columns if col not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV file {csv_path} is missing required columns: {missing}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV file contains no data rows: {csv_path}")
    return rows


def load_tasks_csv(tasks_csv=None):
    path = tasks_csv or CONFIG["tasks_csv"]
    rows = _read_csv_rows(path, ["id", "p", "q"])
    return [{"id": _parse_id(r["id"]), "p": float(r["p"]), "q": float(r["q"])} for r in rows]


def load_vms_csv(vms_csv=None):
    path = vms_csv or CONFIG["vms_csv"]
    rows = _read_csv_rows(path, ["id", "name", "s", "c", "Q"])
    return [
        {"id": _parse_id(r["id"]), "name": str(r["name"]).strip(),
         "s": float(r["s"]), "c": float(r["c"]), "Q": float(r["Q"])}
        for r in rows
    ]


def load_instance_from_csv(tasks_csv=None, vms_csv=None):
    return load_tasks_csv(tasks_csv), load_vms_csv(vms_csv)


def get_worked_example(tasks_csv=None, vms_csv=None):
    return load_instance_from_csv(tasks_csv, vms_csv)


def generate_vms(num_vms, num_tasks, max_task_memory=5):
    if num_vms < 1:
        raise ValueError("num_vms must be at least 1")
    profiles = [(1.0, 2.0, "Slow/Cheap"), (1.5, 4.0, "Balanced"), (2.5, 8.0, "Fast/Pricey")]
    vms = []
    per_vm_tasks = (num_tasks + num_vms - 1) // num_vms
    safe_capacity = float(per_vm_tasks * max_task_memory)
    for m in range(num_vms):
        speed, cost, label = profiles[m % len(profiles)]
        legacy_capacity = [20.0, 24.0, 28.0]
        capacity = max(legacy_capacity[m], safe_capacity) if num_vms == 3 and m < 3 else safe_capacity
        vms.append({"id": m, "name": f"VM-{m} ({label})", "s": speed, "c": cost, "Q": capacity})
    return vms


def generate_instance(seed, num_tasks=12, num_vms=3):
    if not isinstance(num_tasks, int) or num_tasks < 1:
        raise ValueError("num_tasks must be a positive integer")
    if not isinstance(num_vms, int) or num_vms < 1:
        raise ValueError("num_vms must be a positive integer")
    rng = np.random.default_rng(seed)
    tasks = []
    for i in range(num_tasks):
        tasks.append({"id": f"task-{i}", "p": float(np.round(rng.uniform(1.0, 8.0), 1)),
                      "q": float(rng.integers(1, 6))})
    vms = generate_vms(num_vms, num_tasks)
    return tasks, vms