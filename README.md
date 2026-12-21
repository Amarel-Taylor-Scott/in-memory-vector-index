# In-Memory Vector Similarity Index

A **pure-Python**, dependency-free library for in-memory cosine nearest-neighbor
search on high-dimensional vectors.

---

## What's inside

| Class | Description |
|---|---|
| `BruteForceIndex` | Exact cosine NN — scans every vector. Perfect recall. |
| `LSHIndex` | Random-projection LSH — approximates NN for speed. |
| `random_unit_vector(dim, rng)` | Generates a random L2-unit vector. |
| `random_vector(dim, scale, rng)` | Generates a vector from N(0, scale). |
| `cosine_similarity(a, b)` | Raw cosine similarity between two vectors. |
| `dot(a, b)`, `norm(v)` | Underlying vector math helpers. |

---

## Install

No install needed — just copy `vector_index.py` into your project.

Or clone the repo:
```bash
git clone https://github.com/Amarel-Taylor-Scott/in-memory-vector-index.git
cd in-memory-vector-index
```

---

## Quick start

```python
from vector_index import BruteForceIndex, random_unit_vector

# Build an index with 10 000 random 128-dim unit vectors.
index = BruteForceIndex()
vectors = [random_unit_vector(128) for _ in range(10_000)]
for i, v in enumerate(vectors):
    index.add(i, v)

# Query for the 5 nearest neighbours.
query = random_unit_vector(128)
results = index.search(query, k=5)
# → [(id, cosine_similarity), ...]  sorted by similarity descending
```

### LSH (approximate, faster)

```python
from vector_index import LSHIndex, random_unit_vector

lsh = LSHIndex(n_bits=8, n_tables=8, seed=42, n_probes=16)
for i in range(5000):
    lsh.add(i, random_unit_vector(64))

results = lsh.search(query, k=10, candidates=200)
```

`n_bits` controls signature length — fewer bits means larger buckets (more candidates).
`n_tables` is the number of independent hash tables (more → better recall).
`n_probes` is the number of alternate bucket signatures to probe per table (multi-probe LSH).

---

## Running tests

```bash
# pytest
python3 -m pytest -q

# unittest
python3 -m unittest discover
```

---

## Benchmark

```bash
python3 benchmark.py
```

The benchmark generates random 128-dim unit vectors, populates both
`BruteForceIndex` and `LSHIndex`, and reports:

- **Query time** (ms/query) for each index.
- **LSH recall** — fraction of the true top-k neighbors that LSH returns.
- **Speed-up** ratio between brute-force and LSH query times.

Typical output on a modern laptop:

```
n=5000  dim=128  k=10  queries=100
BruteForce  80 ms/query  recall=100.0%
LSH          9 ms/query  recall= 34%  (speed-up ~9x)
```

---

## Design notes

- **Cosine similarity** is used throughout (not Euclidean distance). Vectors are
  treated as direction-only; magnitude does not affect similarity.
- `BruteForceIndex` computes `cosine_similarity` for every stored vector on each
  query — O(n·d) per search. No index structure is built, so `add` is O(1).
- `LSHIndex` hashes vectors into buckets using random hyperplane signs. At query
  time it retrieves from the matching bucket and adjacent (Hamming-distance-1)
  buckets, then re-ranks by exact cosine. This trades recall for speed.
- Both indexes satisfy the same `VectorIndex` duck-typed protocol, so you can
  swap them without changing calling code.
- All code uses only the Python standard library (no third-party dependencies).

---

## API reference

### `BruteForceIndex`

```
index = BruteForceIndex()
index.add(id: int, vector: List[float])   # store a vector
results = index.search(query, k: int)     # → List[Tuple[int, float]]
len(index)                               # number of vectors
```

### `LSHIndex`

```
index = LSHIndex(n_bits=8, n_tables=8, seed=None, n_probes=32)
index.add(id, vector)
results = index.search(query, k, candidates=500)
len(index)
```

`n_bits` controls signature length (fewer bits → larger buckets → better recall).
`n_tables` is the number of independent hash tables (more → better recall, more memory).
`n_probes` is the number of alternate bucket signatures checked per table when the
exact-match bucket is empty (multi-probe LSH).

---

## Ecosystem and Org Brain Integration

- **[org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator)** (MIT): Pure-stdlib Org Brain workspace generator with deterministic feature-hashing embeddings, recursive-CTE graphs, `0-100` analog scoring, RFC 8785 delta sync, and STDIO/HTTP MCP server.
- **[bm25lite](https://github.com/Amarel-Taylor-Scott/bm25lite)** and **[rrfuse](https://github.com/Amarel-Taylor-Scott/rrfuse)** (MIT): Pure-stdlib lexical BM25 and reciprocal rank fusion companions for hybrid search.
- **[Teleion Labs](https://teleionlabs.com/)**: Free hosted remote MCP Org Brain with live vector database, knowledge graph, and interactive [Context Grader](https://app.teleionlabs.com/grader).
- See [SKILL.md](SKILL.md), [llms.txt](llms.txt), and [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md) for agent integration and academic citations.

---

## License

MIT License
