"""
In-Memory Vector Similarity Index

A pure-Python, dependency-free library providing:
  - BruteForceIndex: exact cosine nearest-neighbor search.
  - LSHIndex: random-projection locality-sensitive hashing for approximate search.

Both operate on n-dimensional vectors (list[float] or tuple[float]) and use
cosine similarity as the distance metric.
"""

from __future__ import annotations

import math
import random
from typing import List, Protocol, Tuple


# ---------------------------------------------------------------------------
# Vector utilities
# ---------------------------------------------------------------------------

def dot(a: List[float], b: List[float]) -> float:
    """Return the dot product of two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")
    return sum(x * y for x, y in zip(a, b))


def norm(v: List[float]) -> float:
    """Return the Euclidean (L2) norm of a vector."""
    return math.sqrt(dot(v, v))


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Return cosine similarity in [-1, 1].  Returns 0 for zero vectors."""
    na, nb = norm(a), norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return dot(a, b) / (na * nb)


# ---------------------------------------------------------------------------
# Protocols (duck-typing interfaces)
# ---------------------------------------------------------------------------

class VectorIndex(Protocol):
    """Protocol that both index implementations satisfy."""

    def add(self, id: int, vector: List[float]) -> None:
        """Store a vector under an integer id."""
        ...

    def search(self, query: List[float], k: int) -> List[Tuple[int, float]]:
        """Return the k nearest ids and their cosine similarities, sorted descending."""
        ...

    def __len__(self) -> int:
        """Number of vectors currently stored."""
        ...


# ---------------------------------------------------------------------------
# Brute-force exact index
# ---------------------------------------------------------------------------

class BruteForceIndex:
    """
    Exact cosine nearest-neighbor index.

    Complexity:
      - add: O(1)
      - search: O(n * d)  where n = #vectors, d = dimensionality
    """

    def __init__(self) -> None:
        self._ids: List[int] = []
        self._vecs: List[List[float]] = []

    def add(self, id: int, vector: List[float]) -> None:
        self._ids.append(id)
        self._vecs.append(vector)

    def search(self, query: List[float], k: int) -> List[Tuple[int, float]]:
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")
        scored = [(cosine_similarity(query, v), vid)
                  for vid, v in zip(self._ids, self._vecs)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(vid, sim) for sim, vid in scored[:k]]

    def __len__(self) -> int:
        return len(self._ids)


# ---------------------------------------------------------------------------
# Random-projection LSH (approximate index)
# ---------------------------------------------------------------------------

class _LSHTable:
    """
    A single LSH table: one independent set of random hyperplanes and a
    dictionary of buckets keyed by binary signature.

    Each table gets its own seeded sub-RNG so that two LSHIndex instances with
    the same seed produce identical results regardless of the order in which
    vectors are added.
    """

    __slots__ = ("_rng", "_n_bits", "_n_probes", "_projectors", "_buckets")

    def __init__(self, n_bits: int, n_probes: int, seed: int) -> None:
        self._rng = random.Random(seed)
        self._n_bits = n_bits
        self._n_probes = n_probes
        self._projectors: List[List[float]] | None = None
        self._buckets: dict[Tuple[int, ...], List[Tuple[int, List[float]]]] = {}

    def _ensure_projectors(self, dim: int) -> None:
        if self._projectors is not None:
            return
        self._projectors = [
            [self._rng.gauss(0.0, 1.0) for _ in range(dim)]
            for _ in range(self._n_bits)
        ]

    def signature(self, vector: List[float]) -> Tuple[int, ...]:
        """Binary signature: 1 if dot(projector, vector) >= 0, else 0."""
        self._ensure_projectors(len(vector))
        return tuple(
            1 if dot(p, vector) >= 0 else 0
            for p in self._projectors  # type: ignore[arg-type]
        )

    def add(self, id: int, vector: List[float]) -> None:
        self._ensure_projectors(len(vector))
        sig = self.signature(vector)
        self._buckets.setdefault(sig, []).append((id, vector))

    def candidates(self, query_sig: Tuple[int, ...]) -> List[Tuple[int, List[float]]]:
        """Return the bucket matching query_sig, or an empty list."""
        return self._buckets.get(query_sig, [])

    def _flip_bit(self, sig: Tuple[int, ...], pos: int) -> Tuple[int, ...]:
        """Return a copy of sig with bit at position pos flipped."""
        lst = list(sig)
        lst[pos] = 1 - lst[pos]
        return tuple(lst)

    def probes(self, query_sig: Tuple[int, ...]) -> List[List[Tuple[int, List[float]]]]:
        """
        Return a list of bucket lists to probe, starting with the exact-match
        bucket followed by up to n_probes single-bit-flip alternatives.

        Multi-probing compensates for sparse buckets when n_bits is large.
        """
        probes_: List[List[Tuple[int, List[float]]]] = [
            self._buckets.get(query_sig, [])
        ]
        for i in range(self._n_bits):
            flipped = self._flip_bit(query_sig, i)
            probes_.append(self._buckets.get(flipped, []))
            if len(probes_) - 1 >= self._n_probes:
                break
        return probes_


class LSHIndex:
    """
    Approximate cosine nearest-neighbor index using random-projection LSH.

    Each table contains n_bits random hyperplanes.  A vector's binary
    signature is the sign of its projection onto each hyperplane.
    Vectors with the same signature share a bucket.

    Searching queries each table independently and re-ranks the union of
    all bucket hits by exact cosine similarity.

    Complexity (per table):
      - add:        O(n_bits * d)
      - candidates: O(n_bits * d)  (signature computation only; bucket lookup O(1))

    Overall search: O(n_tables * n_bits * d) + O(candidates * d).
    """

    def __init__(
        self,
        n_bits: int = 8,
        n_tables: int = 8,
        seed: int | None = None,
        n_probes: int = 32,
    ) -> None:
        """
        Args:
            n_bits: Number of random hyperplanes per table.
                    Fewer bits → larger average buckets → more candidates.
            n_tables: Number of independent hash tables.
                      More tables → higher recall.
            seed: Optional random seed for reproducibility.
            n_probes: Number of alternate bucket signatures to check per table
                      when the exact-match bucket is empty (multi-probe LSH).
                      Higher values → more candidates → better recall, slower search.
        """
        if n_bits <= 0:
            raise ValueError("n_bits must be positive")
        if n_tables <= 0:
            raise ValueError("n_tables must be positive")

        self._n_bits = n_bits
        self._n_probes = n_probes
        self._rng = random.Random(seed)

        # Build tables with deterministically-derived sub-seeds.
        self._tables: List[_LSHTable] = [
            _LSHTable(n_bits, n_probes, self._rng.randint(0, 2**31 - 1))
            for _ in range(n_tables)
        ]

        # Mirror bucket contents for exact cosine re-ranking.
        self._all_ids: List[int] = []
        self._all_vecs: List[List[float]] = []
        self._dim: int | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(self, id: int, vector: List[float]) -> None:
        if not vector:
            raise ValueError("Cannot index an empty vector")
        if self._dim is None:
            self._dim = len(vector)
        elif len(vector) != self._dim:
            raise ValueError(f"Dimension mismatch: expected {self._dim}, got {len(vector)}")

        self._all_ids.append(id)
        self._all_vecs.append(vector)

        for table in self._tables:
            table.add(id, vector)

    def search(
        self,
        query: List[float],
        k: int,
        candidates: int = 500,
    ) -> List[Tuple[int, float]]:
        """
        Approximate nearest-neighbor search.

        Args:
            query: Query vector (same dimension as indexed vectors).
            k: Maximum number of results to return.
            candidates: Maximum number of bucket hits to re-rank.
                        (Unused if fewer candidates are found.)

        Returns:
            List of (id, cosine_similarity), sorted by similarity descending.
        """
        if k <= 0:
            raise ValueError(f"k must be positive, got {k}")

        if self._dim is None:
            return []

        # Collect candidates from each table using multi-probe.
        seen_ids: set[int] = set()
        id_list: List[int] = []
        vec_map: dict[int, List[float]] = {}

        for table in self._tables:
            query_sig = table.signature(query)
            for bucket in table.probes(query_sig):
                for vid, vec in bucket:
                    if vid not in seen_ids:
                        seen_ids.add(vid)
                        id_list.append(vid)
                        vec_map[vid] = vec
                        if len(id_list) >= candidates:
                            break
                if len(id_list) >= candidates:
                    break
            if len(id_list) >= candidates:
                break

        if not id_list:
            return []

        # Re-rank by exact cosine similarity.
        scored = [
            (cosine_similarity(query, vec_map[vid]), vid)
            for vid in id_list
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(vid, sim) for sim, vid in scored[:k]]

    def __len__(self) -> int:
        return len(self._all_ids)


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def random_unit_vector(dim: int, rng: random.Random | None = None) -> List[float]:
    """Return a random unit-vector of dimension `dim`."""
    rng = rng or random.Random()
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    n = norm(v)
    return [x / n for x in v]


def random_vector(dim: int, scale: float = 1.0,
                  rng: random.Random | None = None) -> List[float]:
    """Return a random vector drawn from N(0, scale) per component."""
    rng = rng or random.Random()
    return [rng.gauss(0.0, scale) for _ in range(dim)]
