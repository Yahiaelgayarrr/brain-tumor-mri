"""Tests for union-find and deterministic cluster ids."""

import random

from btmri.audit.unionfind import UnionFind, cluster_ids, cluster_sizes


def test_chain_is_one_cluster():
    ids = cluster_ids(4, [(0, 1), (1, 2)])
    assert ids[0] == ids[1] == ids[2] != ids[3]


def test_disjoint_pairs_are_separate():
    ids = cluster_ids(6, [(0, 1), (4, 5)])
    assert len({ids[0], ids[2], ids[3], ids[4]}) == 4 and ids[0] == ids[1] and ids[4] == ids[5]


def test_singletons_keep_own_id():
    ids = cluster_ids(3, [])
    assert ids == ["c00000", "c00001", "c00002"]


def test_ids_independent_of_edge_order_and_use_smallest_index():
    edges = [(7, 3), (3, 9), (9, 1), (5, 6)]
    base = cluster_ids(12, edges)
    assert base[7] == base[3] == base[9] == base[1] == "c00001" and base[5] == base[6] == "c00005"
    rng = random.Random(0)
    for _ in range(10):
        e = [(b, a) if rng.random() < 0.5 else (a, b) for a, b in edges]
        rng.shuffle(e)
        assert cluster_ids(12, e) == base


def test_sizes_and_find_compression():
    uf = UnionFind(5)
    assert uf.union(0, 1) and uf.union(1, 2) and not uf.union(0, 2)
    assert uf.find(0) == uf.find(2) != uf.find(3)
    assert sorted(cluster_sizes(cluster_ids(5, [(0, 1), (1, 2)])).values()) == [1, 1, 3]
