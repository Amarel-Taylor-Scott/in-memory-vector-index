#!/usr/bin/env python3
"""
benchmark.py — quick recall and throughput benchmark for the vector indexes.

Usage:
    python3 benchmark.py
"""

import random
import time

from vector_index import (
    BruteForceIndex,
    LSHIndex,
    random_unit_vector,
)


def benchmark(name: str, index, queries: list, k: int, ground_truth: list | None = None) -> tuple:
    """Run searches and return (avg_ms_per_query, recall_fraction_or_None)."""
    start = time.perf_counter()
    all_results = [index.search(q, k) for q in queries]
    elapsed = time.perf_counter() - start
    avg_ms = (elapsed / len(queries)) * 1000

    recall = None
    if ground_truth is not None:
        total_hits = 0
        for gt_ids, res in zip(ground_truth, all_results):
            res_ids = {r[0] for r in res}
            total_hits += len(gt_ids & res_ids)
        recall = total_hits / (k * len(queries))

    return avg_ms, recall, all_results


def main():
    # --- Configuration ---
    N = 5000          # number of indexed vectors
    DIM = 128         # embedding dimensionality
    K = 10            # top-k to retrieve
    N_QUERIES = 100   # number of query vectors
    SEED = 42

    rng = random.Random(SEED)
    ids = list(range(N))

    print(f"n={N}  dim={DIM}  k={K}  queries={N_QUERIES}")
    print("-" * 55)

    # --- Generate data ---
    vecs = [random_unit_vector(DIM, rng) for _ in ids]
    queries = [random_unit_vector(DIM, rng) for _ in range(N_QUERIES)]

    # --- Build indexes ---
    print("Building BruteForceIndex …", end=" ", flush=True)
    bf = BruteForceIndex()
    for vid, v in zip(ids, vecs):
        bf.add(vid, v)
    print("done")

    print("Building LSHIndex …", end=" ", flush=True)
    lsh = LSHIndex(n_bits=10, n_tables=12, seed=SEED, n_probes=48)
    for vid, v in zip(ids, vecs):
        lsh.add(vid, v)
    print("done")

    # --- Ground truth ---
    print("Computing ground truth …", end=" ", flush=True)
    gt = [bf.search(q, K) for q in queries]
    gt_ids = [{r[0] for r in res} for res in gt]
    print("done")
    print()

    # --- Run benchmarks ---
    bf_ms, bf_recall, _ = benchmark("BruteForce", bf, queries, K, gt_ids)
    print(f"BruteForce  {bf_ms:6.2f} ms/query  recall={bf_recall*100:.1f}%")

    lsh_ms, lsh_recall, _ = benchmark("LSH", lsh, queries, K, gt_ids)
    print(f"LSH         {lsh_ms:6.2f} ms/query  recall={lsh_recall*100:.1f}%")

    speedup = bf_ms / lsh_ms if lsh_ms > 0 else float("inf")
    print(f"\nLSH speed-up over BruteForce: {speedup:.1f}x")
    print(f"LSH recall vs ground truth:    {lsh_recall*100:.1f}%")


if __name__ == "__main__":
    main()
