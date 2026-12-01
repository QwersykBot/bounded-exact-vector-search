"""Small deterministic usage example; not a benchmark. SPDX-License-Identifier: MIT"""
import numpy as np
from exact_vector import ExactIndex

rng = np.random.default_rng(42)
database = rng.normal(size=(64, 16)).astype(np.float32)
database = (database / np.linalg.norm(database.astype(np.float64), axis=1, keepdims=True)).astype(np.float32)
queries = database[[2, 7]].copy()
with ExactIndex(database) as index:
    distances, ids, _ = index.search(queries, k=3)
    print('Neighbor row IDs:')
    print(ids)
    print('Squared distances:')
    print(distances)
    print('Owned original-coordinate bytes:', index.storage['owned_float32_bytes'])
assert index.closed
