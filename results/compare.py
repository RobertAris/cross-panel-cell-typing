"""Recalculate the paired differences from the two aggregate CSV files.

Statistics
    Unit: one donor or mouse. All methods use the same eligible cells.
    Balanced recall averages classes with at least 20 eligible cells in the
    unit. The summaries are descriptive, with no tests or multiplicity family.
"""
import csv
from decimal import Decimal
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
MODEL = ("Counts-and-depth", "labelled imaging reference and unlabelled target")
COMPARATORS = {
    "Teacher": ("Shared-gene teacher", "imaging reference, shared genes"),
    "Seurat": ("Seurat", "joint inputs"),
    "InSituType": ("InSituType", "RNA atlas, all panel genes"),
    "Spatial-ID": ("Spatial-ID", "labelled imaging reference, target counts and positions"),
}
METRICS = ("overall", "balanced")


def read_table(filename):
    with (HERE / filename).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def human_scores():
    """Index the same set of configurations for each target donor."""
    donors = {}
    for row in read_table("human-macula.csv"):
        key = (row["method"], row["reference_setting"])
        group = donors.setdefault(row["donor"], {})
        if key in group:
            raise ValueError(f"Duplicate row for donor {row['donor']} and {key}")
        group[key] = row

    if set(donors) != {"1", "2", "3"}:
        raise ValueError("Expected three human donors")
    for group in donors.values():
        populations = {(r["input_cells"], r["eligible_cells"], r["balanced_classes"],
                        r["extra_only_cells"]) for r in group.values()}
        if len(populations) != 1 or group.keys() != donors["1"].keys():
            raise ValueError("Mismatched populations or configurations")
    return [donors[key] for key in sorted(donors)]


def human_differences(groups, comparator, metric):
    field = metric + "_percent"
    return [Decimal(g[MODEL][field]) - Decimal(g[comparator][field]) for g in groups]


def mouse_scores():
    rows = read_table("mouse-xenium.csv")
    if len(rows) != 5 or {r["mouse"] for r in rows} != {"1", "2", "3", "4", "5"}:
        raise ValueError("Expected five mice")
    return sorted(rows, key=lambda row: row["mouse"])


def mouse_differences(rows, metric):
    field = metric + "_percent"
    return [Decimal(r["student_" + field]) - Decimal(r["teacher_" + field]) for r in rows]


def main():
    groups, mice = human_scores(), mouse_scores()
    print("Counts-and-depth minus comparator (percentage points)")
    for metric in METRICS:
        print("\n" + ("Overall agreement" if metric == "overall" else "Equal-class recall"))
        print("Human         Donor 1  Donor 2  Donor 3   Median")
        for name, key in COMPARATORS.items():
            values = human_differences(groups, key, metric)
            print(f"{name:<12}", *(f"{v:+8.2f}" for v in values), f"{median(values):+8.2f}")
        print("Mouse         Mouse 1  Mouse 2  Mouse 3  Mouse 4  Mouse 5   Median")
        values = mouse_differences(mice, metric)
        print(f"{'Teacher':<12}", *(f"{v:+8.2f}" for v in values), f"{median(values):+8.2f}")


if __name__ == "__main__":
    main()
