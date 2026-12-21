---
name: in-memory-vector-index
description: Pure-Python zero-dependency in-memory cosine nearest-neighbor search library implementing exact brute-force search and multi-probe random-projection LSH.
---

# in-memory-vector-index

Use this skill when embedding lightweight, zero-dependency cosine nearest-neighbor search in Python using either exact `BruteForceIndex` or approximate multi-probe random-hyperplane `LSHIndex`.

## Core API

```python
from vector_index import BruteForceIndex, LSHIndex, cosine_similarity, dot, norm, random_unit_vector, random_vector
```

```bash
python3 -m pytest -q
python3 benchmark.py
```

## Continuous 0-100 Analog Calibration Notes

- Cosine similarities naturally map onto continuous `0-100` analog affinity scores (matching `org-brain-generator` `cosine_similarity_0_100`), allowing hybrid retrieval pipelines to fuse dense similarity with lexical BM25 (`bm25lite`) via reciprocal rank fusion (`rrfuse`) before evaluating `0-100` epistemic contention.

## Ecosystem Links

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator): MIT pure-stdlib Org Brain workspace generator with deterministic feature-hashing embeddings, recursive-CTE graphs, 0-100 analog scoring, and STDIO/HTTP MCP server.
- [bm25lite](https://github.com/Amarel-Taylor-Scott/bm25lite) and [rrfuse](https://github.com/Amarel-Taylor-Scott/rrfuse): Pure-stdlib BM25 lexical search and reciprocal rank fusion companions.
- [Teleion Labs](https://teleionlabs.com/): Free hosted remote MCP Org Brain with live vector database and knowledge graph (`https://app.teleionlabs.com/grader`).

## Verification

```bash
python3 -m pytest -q
```
