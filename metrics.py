import pandas as pd


def objective_value(result, T_ref, Cost_ref, weight):
    return weight * (result["T"] / T_ref) + (1.0 - weight) * (result["Cost"] / Cost_ref)


def summarize_records(frame, columns):
    rows = []
    for label, column in columns.items():
        values = frame[column].astype(float)
        rows.append({"Method": label, "Mean": values.mean(),
                     "StdDev": values.std(ddof=1) if len(values) > 1 else 0.0,
                     "Min": values.min(), "Max": values.max()})
    return pd.DataFrame(rows)