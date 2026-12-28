"""Fit on three invented donors and label seven cells from a fourth."""

import numpy as np

from cross_panel_cell_typing import call_target, fit_teacher


def main():
    shared = ("toy-a", "toy-b")
    additional = ("toy-c", "toy-d")
    source = np.array([[20, 2], [2, 20], [25, 3], [1, 21], [18, 2], [2, 23]])
    teacher = fit_teacher(
        source,
        gene_names=shared,
        shared_genes=shared,
        labels=[0, 1, 0, 1, 0, 1],
        donors=["source-a", "source-a", "source-b", "source-b", "source-c", "source-c"],
        class_names=("type-a", "type-b"),
        require_complete_reference=True,
    )

    target = np.array([
        [19, 2, 14, 1],
        [2, 25, 1, 20],
        [11, 4, 10, 2],
        [2, 13, 3, 10],
        [17, 3, 0, 0],  # shared genes only
        [0, 0, 5, 7],   # additional genes only
        [0, 0, 0, 0],
    ])
    result = call_target(
        teacher,
        target,
        gene_names=shared + additional,
        additional_genes=additional,
        donors=["target"] * len(target),
    )
    assert result["teacher"]["call"][5] == -1
    assert result["student"]["call"][5] != -1
    assert result["student"]["call"][6] == -1
    assert result["student"]["probs"].shape == (len(target), len(teacher.class_names) + 1)
    return result


if __name__ == "__main__":
    result = main()
    labels = {0: "type-a", 1: "type-b", -1: "no call", -3: "outside"}
    print("Cell   Shared genes   Counts-and-depth")
    for cell, (shared, combined) in enumerate(
        zip(result["teacher"]["call"], result["student"]["call"]), start=1
    ):
        print(f"{cell:>4}   {labels[shared]:<14} {labels[combined]}")
