"""Union-find (disjoint sets) with path compression and union by rank, plus deterministic cluster ids.

Why: duplicate pairs are edges; a *cluster* is a connected component (A~B and B~C put A, B, C in one cluster).
Clusters become the grouping variable of the cross-validation folds (D-006), so ids must not depend on the
order of the edges: the id is "c" + the zero-padded SMALLEST member index of the component.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable


class UnionFind:
    """Disjoint-set forest over elements 0..n-1."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        """Root of x, compressing the path (iterative, no recursion limit)."""
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> bool:
        """Merge the sets of a and b (by rank); True if they were different sets."""
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.rank[ra] += self.rank[ra] == self.rank[rb]
        return True


def cluster_ids(n: int, edges: Iterable[tuple[int, int]], width: int = 5) -> list[str]:
    """Cluster id per element: "c" + smallest member index (zero-padded). Singletons get their own id."""
    uf = UnionFind(n)
    for a, b in edges:
        uf.union(int(a), int(b))
    smallest: dict[int, int] = {}
    for i in range(n):
        r = uf.find(i)
        smallest.setdefault(r, i)  # i ascending => first seen is the smallest
    return [f"c{smallest[uf.find(i)]:0{width}d}" for i in range(n)]


def cluster_sizes(ids: list[str]) -> dict[str, int]:
    """Members per cluster id."""
    sizes: dict[str, int] = defaultdict(int)
    for c in ids:
        sizes[c] += 1
    return dict(sizes)
