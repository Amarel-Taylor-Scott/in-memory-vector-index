"""
Tests for vector_index module.

Run with:
    python3 -m pytest -q
    python3 -m unittest discover
"""

import math
import random
import unittest

from vector_index import (
    BruteForceIndex,
    LSHIndex,
    cosine_similarity,
    dot,
    norm,
    random_unit_vector,
    random_vector,
)


# ---------------------------------------------------------------------------
# Unit tests for pure functions
# ---------------------------------------------------------------------------

class TestDot(unittest.TestCase):

    def test_basic(self):
        self.assertAlmostEqual(dot([1.0, 2.0, 3.0], [4.0, 5.0, 6.0]), 32.0)

    def test_zero_vector(self):
        self.assertEqual(dot([1.0, 2.0], [0.0, 0.0]), 0.0)

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            dot([1.0, 2.0], [1.0])


class TestNorm(unittest.TestCase):

    def test_basic(self):
        self.assertAlmostEqual(norm([3.0, 4.0]), 5.0)

    def test_unit_vector(self):
        self.assertAlmostEqual(norm([1.0, 0.0, 0.0]), 1.0)

    def test_zero_vector(self):
        self.assertEqual(norm([0.0, 0.0]), 0.0)


class TestCosineSimilarity(unittest.TestCase):

    def test_identical_vectors(self):
        v = [1.0, 2.0, 3.0]
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0)

    def test_orthogonal_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_opposite_vectors(self):
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0)

    def test_zero_vector_returns_zero(self):
        self.assertEqual(cosine_similarity([0.0, 0.0], [1.0, 2.0]), 0.0)

    def test_symmetric(self):
        a = [0.1, 0.9, 0.3]
        b = [0.4, 0.5, 0.7]
        self.assertAlmostEqual(cosine_similarity(a, b), cosine_similarity(b, a))


class TestRandomVector(unittest.TestCase):

    def test_random_unit_vector_is_unit(self):
        rng = random.Random(42)
        for _ in range(20):
            v = random_unit_vector(64, rng)
            self.assertAlmostEqual(norm(v), 1.0, places=10)
            self.assertEqual(len(v), 64)

    def test_random_vector_length(self):
        rng = random.Random(99)
        v = random_vector(128, scale=2.0, rng=rng)
        self.assertEqual(len(v), 128)


# ---------------------------------------------------------------------------
# BruteForceIndex tests
# ---------------------------------------------------------------------------

class TestBruteForceIndex(unittest.TestCase):

    def setUp(self):
        self.index = BruteForceIndex()

    def test_len_empty(self):
        self.assertEqual(len(self.index), 0)

    def test_add_single(self):
        self.index.add(1, [1.0, 0.0])
        self.assertEqual(len(self.index), 1)

    def test_add_multiple(self):
        self.index.add(10, [1.0, 0.0])
        self.index.add(20, [0.0, 1.0])
        self.index.add(30, [-1.0, 0.0])
        self.assertEqual(len(self.index), 3)

    def test_search_k1_nearest(self):
        # id=1 is most similar to query [0.9, 0.1]
        self.index.add(1, [1.0, 0.0])
        self.index.add(2, [0.0, 1.0])
        self.index.add(3, [-1.0, 0.0])
        results = self.index.search([0.9, 0.1], k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][0], 1)   # id 1
        self.assertGreater(results[0][1], 0.9)

    def test_search_returns_sorted_descending(self):
        self.index.add(1, [1.0, 0.0])
        self.index.add(2, [0.0, 1.0])
        self.index.add(3, [0.707, 0.707])   # ~45 degrees
        results = self.index.search([1.0, 0.0], k=3)
        s = [r[1] for r in results]
        self.assertEqual(s, sorted(s, reverse=True))

    def test_search_k_greater_than_size(self):
        self.index.add(1, [1.0, 0.0])
        self.index.add(2, [0.0, 1.0])
        results = self.index.search([1.0, 0.0], k=10)
        self.assertEqual(len(results), 2)  # cannot return more than stored

    def test_search_k_zero_raises(self):
        self.index.add(1, [1.0, 0.0])
        with self.assertRaises(ValueError):
            self.index.search([1.0, 0.0], k=0)

    def test_exact_recall_on_small_dataset(self):
        rng = random.Random(0)
        ids = list(range(200))
        vecs = [random_unit_vector(32, rng) for _ in ids]
        for vid, v in zip(ids, vecs):
            self.index.add(vid, v)
        query = random_unit_vector(32, rng)

        # Ground truth via brute force
        gt = sorted(
            ((cosine_similarity(query, v), vid) for vid, v in zip(ids, vecs)),
            reverse=True
        )[:5]

        results = self.index.search(query, k=5)
        result_ids = {r[0] for r in results}
        gt_ids = {vid for _, vid in gt}
        self.assertEqual(result_ids, gt_ids)  # perfect recall


# ---------------------------------------------------------------------------
# LSHIndex tests
# ---------------------------------------------------------------------------

class TestLSHIndex(unittest.TestCase):

    def test_len_empty(self):
        index = LSHIndex(n_bits=8, n_tables=2)
        self.assertEqual(len(index), 0)

    def test_add_and_search(self):
        index = LSHIndex(n_bits=12, n_tables=3, seed=123)
        index.add(1, [1.0, 0.0])
        index.add(2, [0.0, 1.0])
        self.assertEqual(len(index), 2)

    def test_dimension_mismatch_raises(self):
        index = LSHIndex(n_bits=8, seed=0)
        index.add(1, [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            index.add(2, [1.0, 2.0])   # wrong dimension

    def test_empty_vector_raises(self):
        index = LSHIndex(n_bits=8)
        with self.assertRaises(ValueError):
            index.add(1, [])

    def test_search_empty_index_returns_empty(self):
        index = LSHIndex(n_bits=8, seed=0)
        results = index.search([1.0, 2.0], k=5)
        self.assertEqual(results, [])

    def test_search_k_zero_raises(self):
        index = LSHIndex(n_bits=8, seed=0)
        index.add(1, [1.0, 0.0])
        with self.assertRaises(ValueError):
            index.search([1.0, 0.0], k=0)

    def test_approximate_search_returns_valid_ids(self):
        rng = random.Random(0)
        # Use 6 bits → 64 possible buckets; 100 vectors gives ~1-2 per bucket on average,
        # so most queries will hit at least one bucket.  With 8 tables the probability
        # that at least one table yields candidates is high.
        index = LSHIndex(n_bits=6, n_tables=8, seed=42, n_probes=8)
        ids = list(range(100))
        for vid in ids:
            index.add(vid, random_unit_vector(32, rng))
        query = random_unit_vector(32, rng)
        results = index.search(query, k=10)
        result_ids = [r[0] for r in results]
        # Result ids must be a subset of indexed ids.
        self.assertTrue(set(result_ids).issubset(set(ids)))
        # Similarities must be in [-1, 1].
        for _, sim in results:
            self.assertGreaterEqual(sim, -1.0)
            self.assertLessEqual(sim, 1.0)

    def test_searching_for_an_indexed_vector_finds_it(self):
        """
        If we query with a vector that is itself in the index, the LSH
        must return it (the exact-signature bucket always contains the query).
        """
        rng = random.Random(7)
        index = LSHIndex(n_bits=8, n_tables=4, seed=7, n_probes=8)
        ids = list(range(200))
        stored_vecs = [random_unit_vector(64, rng) for _ in ids]
        for vid, v in zip(ids, stored_vecs):
            index.add(vid, v)

        # Search for each stored vector using itself as the query.
        # The cosine similarity should be 1.0 and the id should be found.
        for vid, vec in zip(ids, stored_vecs):
            results = index.search(vec, k=3)
            result_ids = [r[0] for r in results]
            self.assertIn(vid, result_ids,
                f"Vector id {vid} not found when querying with itself")
            # The top result should have similarity 1.0 (identical vector).
            top_sim = results[result_ids.index(vid)][1]
            self.assertAlmostEqual(top_sim, 1.0, places=10)

    def test_lsh_recall_is_better_than_random(self):
        rng = random.Random(999)
        N = 500
        dim = 32
        ids = list(range(N))
        vecs = [random_unit_vector(dim, rng) for _ in ids]

        bf_index = BruteForceIndex()
        # 6 bits, 12 tables, 32 probes → ~1.5 vectors/bucket on average.
        lsh_index = LSHIndex(n_bits=6, n_tables=12, seed=999, n_probes=32)
        for vid, v in zip(ids, vecs):
            bf_index.add(vid, v)
            lsh_index.add(vid, v)

        query = random_unit_vector(dim, rng)
        k = 10
        gt_ids = {r[0] for r in bf_index.search(query, k=k)}
        lsh_ids = {r[0] for r in lsh_index.search(query, k=k, candidates=500)}

        recall = len(gt_ids & lsh_ids) / k
        # Should be significantly better than random pick (10/500 = 0.02)
        self.assertGreater(recall, 0.2,
            f"LSH recall {recall:.2%} is too low — implementation may be broken")


# ---------------------------------------------------------------------------
# Integration / end-to-end correctness
# ---------------------------------------------------------------------------

class TestEndToEnd(unittest.TestCase):

    def test_brute_force_vs_ground_truth(self):
        """BruteForceIndex must always agree with ground-truth cosine."""
        rng = random.Random(2024)
        N, dim = 300, 48
        ids = list(range(N))
        vecs = [random_unit_vector(dim, rng) for _ in ids]

        index = BruteForceIndex()
        for vid, v in zip(ids, vecs):
            index.add(vid, v)

        for _ in range(20):
            query = random_unit_vector(dim, rng)
            k = rng.randint(1, 30)
            results = index.search(query, k=k)
            # Each result must be in the stored ids and similarity must be valid.
            for vid, sim in results:
                self.assertIn(vid, ids)
                self.assertGreaterEqual(sim, -1.0)
                self.assertLessEqual(sim, 1.0)
                self.assertAlmostEqual(sim, cosine_similarity(query, vecs[vid]), places=10)

    def test_lsh_does_not_crash_on_stress_input(self):
        rng = random.Random(8888)
        index = LSHIndex(n_bits=24, n_tables=8, seed=8888)
        for i in range(1000):
            index.add(i, random_unit_vector(64, rng))
        for _ in range(50):
            query = random_unit_vector(64, rng)
            results = index.search(query, k=20, candidates=300)
            self.assertLessEqual(len(results), 20)
            for vid, sim in results:
                self.assertGreaterEqual(sim, -1.0)
                self.assertLessEqual(sim, 1.0)


if __name__ == "__main__":
    unittest.main()
