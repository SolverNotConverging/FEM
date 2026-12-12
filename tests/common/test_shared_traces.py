"""Shared scalar and oriented traces, and immutable sampled arrays."""

from types import SimpleNamespace

import numpy as np
import pytest

from fem.common.arrays import readonly
from fem.common.errors import MeshError
from fem.mesh.periodic_traces import dirichlet_facets, periodic_edge_pairs


def test_polarization_selects_corresponding_facets():
    mesh = SimpleNamespace(
        boundary_facets={
            "pec": np.array([4, 5]),
            "outer_pec": np.array([4, 6]),
            "pmc": np.array([3]),
            "outer_pmc": np.array([2]),
        }
    )
    np.testing.assert_array_equal(dirichlet_facets(mesh, "TE"), [4, 5, 6])
    np.testing.assert_array_equal(dirichlet_facets(mesh, "TM"), [2, 3])


def test_oriented_trace_sign_respects_both_ends_and_rejects_ambiguous_pairs():
    edges = np.array([[1, 0], [1, 2], [3, 4], [4, 5]])
    pairs = np.array([[3, 0], [4, 1], [5, 2]])
    np.testing.assert_array_equal(periodic_edge_pairs(edges, pairs), [[2, 0, -1], [3, 1, 1]])
    with pytest.raises(MeshError, match="one-to-one"):
        periodic_edge_pairs(edges, np.array([[3, 0], [4, 0]]))
    with pytest.raises(MeshError, match="no translated"):
        periodic_edge_pairs(edges[1:], pairs)


def test_reusing_an_immutable_snapshot_never_exposes_a_mutable_base():
    mutable = np.arange(12.0).reshape(4, 3)
    mutable.flags.writeable = False
    snapshot = readonly(mutable, float, "positions")
    assert readonly(snapshot, float, "positions") is snapshot
    mutable.base[0] = -1
    assert snapshot[0, 0] == 0
    with pytest.raises(ValueError):
        snapshot.flags.writeable = True
    with pytest.raises(ValueError, match="finite"):
        readonly([0, np.nan], float, "positions")
