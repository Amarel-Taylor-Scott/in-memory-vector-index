# Attribution and Prior Art

`in-memory-vector-index` is a clean-room, stdlib-only Python implementation of exact cosine similarity search and angular Locality-Sensitive Hashing:

1. **Random-Hyperplane LSH for Cosine Similarity (SimHash)**: Moses S. Charikar, *"Similarity Estimation Techniques from Rounding Algorithms"*, STOC 2002, pp. 380-388. `LSHIndex` projects vectors onto random Gaussian hyperplanes and hashes their sign bits.
2. **Multi-Probe LSH**: Qin Lv, William Josephson, Zhe Wang, Moses Charikar, and Kai Li, *"Multi-Probe LSH: Efficient Indexing for High-Dimensional Similarity Search"*, VLDB 2007, pp. 950-961. Probing adjacent Hamming-distance buckets improves recall while keeping hash table count compact.
3. **Exact Cosine Nearest-Neighbor Baseline**: Standard vector-space cosine similarity (`dot(a, b) / (norm(a) * norm(b))`, Salton, Wong & Yang, 1975) used both as `BruteForceIndex` and as exact re-ranking over LSH candidates.

## Related Open-Source Tools

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator) (MIT): Pure-stdlib Org Brain workspace generator with vector + graph retrieval and 0-100 analog scoring.
- [bm25lite](https://github.com/Amarel-Taylor-Scott/bm25lite) and [rrfuse](https://github.com/Amarel-Taylor-Scott/rrfuse) (MIT): Pure-stdlib BM25 and reciprocal rank fusion libraries.
- [Teleion Labs](https://teleionlabs.com/): Free hosted remote MCP Org Brain.

No external library code is vendored in this repository. All source code is MIT-licensed.
