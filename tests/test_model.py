"""Check the model on invented cells. Run python -m unittest discover -s tests."""
import unittest

import numpy as np
from scipy.sparse import csr_matrix

from cross_panel_cell_typing import call_target, fit_teacher
from synthetic_example import main as example


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = dict(
            counts=np.tile([[12, 1], [1, 12]], (3, 1)),
            labels=[0, 1] * 3,
            gene_names=["a", "b"],
            shared_genes=["a", "b"],
            class_names=["first", "second"],
            donors=["A", "A", "B", "B", "C", "C"],
        )
        cls.teacher = fit_teacher(**cls.reference)
        cls.counts = np.array([
            [10, 1, 8], [2, 9, 1], [11, 1, 7],
            [9, 1, 0], [1, 8, 2], [0, 0, 3], [0, 0, 0],
        ])

    def call(self, **overrides):
        args = dict(counts=self.counts, gene_names=["a", "b", "c"],
                    additional_genes=["c"], donors=["D"] * len(self.counts))
        return call_target(self.teacher, **{**args, **overrides})

    def test_example(self):
        result = example()
        np.testing.assert_array_equal(result["teacher"]["call"], [0, 1, 0, 1, 0, -1, -1])
        np.testing.assert_array_equal(result["student"]["call"], [0, 1, 0, 1, 0, 1, -1])

    def test_empty_and_extra_only(self):
        result = self.call()
        self.assertEqual(result["fit"]["fold_counts"], [1] * 5)
        self.assertEqual(result["teacher"]["call"][5], -1)
        self.assertGreaterEqual(result["student"]["call"][5], 0)
        for key in ("teacher", "student"):
            self.assertEqual(result[key]["call"][6], -1)
            np.testing.assert_array_equal(result[key]["probs"][6], 0)
            valid = result[key]["call"] != -1
            np.testing.assert_allclose(result[key]["probs"][valid].sum(axis=1), 1)

    def test_unselected_genes_do_not_affect_depth(self):
        expected = self.call()
        reordered = np.column_stack((self.counts[:, [2, 0, 1]], [1000] * len(self.counts)))
        actual = self.call(counts=csr_matrix(reordered), gene_names=["c", "a", "b", "hidden"])
        for arm in ("teacher", "student"):
            np.testing.assert_allclose(actual[arm]["probs"], expected[arm]["probs"], atol=1e-10)
            np.testing.assert_array_equal(actual[arm]["call"], expected[arm]["call"])

    def test_refuse_source_overlap_and_mixed_donors(self):
        for donors in (["B"] * 7, ["D"] * 6 + ["E"]):
            with self.subTest(donors=donors), self.assertRaises(ValueError):
                self.call(donors=donors)

    def test_refuse_class_confined_to_one_donor(self):
        with self.assertRaisesRegex(ValueError, "training complement"):
            fit_teacher(**{**self.reference, "labels": [0, 0, 0, 0, 0, 1]})

    def test_refuse_overlapping_or_missing_genes(self):
        for genes in (["b", "c"], ["missing"]):
            with self.subTest(genes=genes), self.assertRaises(ValueError):
                self.call(additional_genes=genes)

    def test_refuse_invalid_counts_and_too_few_folds(self):
        for value in (-1, 0.1, np.nan, np.inf):
            counts = self.counts.astype(float)
            counts[0, 0] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.call(counts=counts)
        with self.assertRaisesRegex(ValueError, "at least five"):
            self.call(counts=self.counts[:4], donors=["D"] * 4)


if __name__ == "__main__":
    unittest.main()
