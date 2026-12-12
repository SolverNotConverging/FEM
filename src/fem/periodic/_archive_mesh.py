"""Periodic mesh, material and topology records for the HDF5 codec."""
from __future__ import annotations

from typing import Any

import h5py
import numpy as np
from numpy.typing import NDArray

from fem.common.archive_arrays import (
    read_complex, read_int, read_real, read_strings, require_dataset, require_group,
    text, write_filtered, write_text,
)
from fem.common.persistence import content_digest
from .exceptions import PersistenceError
from .results import PeriodicModeSet, PeriodicSampledFields


def _pad_points(points: NDArray[np.float64], dimension: int) -> NDArray[np.float64]:
    points = np.asarray(points, dtype=np.float64)
    if dimension == 3:
        if points.ndim != 2 or points.shape[1] != 3:
            raise PersistenceError("3D points must have shape (N, 3).")
        return np.ascontiguousarray(points)
    if points.ndim != 2 or points.shape[1] != 2:
        raise PersistenceError("2D points must have shape (N, 2) in (x, z) order.")
    result = np.zeros((points.shape[0], 3), dtype=np.float64)
    result[:, 0] = points[:, 0]
    result[:, 2] = points[:, 1]
    return result


def _metadata_array(
    mode_set: PeriodicModeSet,
    fields: PeriodicSampledFields,
    key: str,
    dtype: Any,
) -> NDArray[Any] | None:
    value = fields.metadata.get(key, mode_set.metadata.get(key))
    return None if value is None else np.asarray(value, dtype=dtype)


def cell_materials(
    mode_set: PeriodicModeSet,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.float64]]:
    fields = mode_set[0].fields
    cells = fields.mesh_cells.shape[0]
    epsilon = _metadata_array(mode_set, fields, "cell_epsilon_r", np.complex128)
    mu = _metadata_array(mode_set, fields, "cell_mu_r", np.complex128)
    pml = _metadata_array(mode_set, fields, "cell_pml_fraction", np.float64)

    if epsilon is None:
        epsilon = np.ones((cells, 3), dtype=np.complex128)
        if fields.material is not None:
            counts = np.bincount(fields.sample_element_indices, minlength=cells)
            sample = np.asarray(fields.material, dtype=np.complex128)
            if sample.ndim == 1:
                sample = np.repeat(sample[:, None], 3, axis=1)
            if sample.shape != (fields.coordinates.shape[0], 3):
                raise PersistenceError("Sample material data must have shape (Nsamples, 3).")
            for component in range(3):
                sums = np.bincount(
                    fields.sample_element_indices,
                    weights=sample[:, component].real,
                    minlength=cells,
                ) + 1j * np.bincount(
                    fields.sample_element_indices,
                    weights=sample[:, component].imag,
                    minlength=cells,
                )
                populated = counts > 0
                epsilon[populated, component] = sums[populated] / counts[populated]
    if mu is None:
        mu = np.ones((cells, 3), dtype=np.complex128)
    if pml is None:
        pml = np.zeros(cells, dtype=np.float64)

    epsilon = np.asarray(epsilon, dtype=np.complex128)
    mu = np.asarray(mu, dtype=np.complex128)
    pml = np.asarray(pml, dtype=np.float64)
    if epsilon.shape != (cells, 3) or mu.shape != (cells, 3) or pml.shape != (cells,):
        raise PersistenceError("Cell epsilon, mu, and PML arrays have inconsistent shapes.")
    if not np.isfinite(epsilon).all() or not np.isfinite(mu).all() or not np.isfinite(pml).all():
        raise PersistenceError("Cell material state contains a non-finite value.")
    if np.any((pml < 0.0) | (pml > 1.0)):
        raise PersistenceError("Cell PML fractions must lie in [0, 1].")
    return epsilon, mu, pml


def _validate_3d_edge_topology(
    points: NDArray[np.float64],
    cells: NDArray[np.int64],
    optional: dict[str, NDArray[Any]],
) -> None:
    edge_nodes = optional.get("edge_nodes")
    cell_edges = optional.get("cell_edges")
    cell_edge_signs = optional.get("cell_edge_signs")
    if edge_nodes is None or edge_nodes.ndim != 2 or edge_nodes.shape[1] != 2:
        raise PersistenceError("3D archives require canonical edge_nodes with shape (N, 2).")
    if cell_edges is None or cell_edges.shape != (cells.shape[0], 6):
        raise PersistenceError("3D archives require cell_edges with shape (N_tetrahedra, 6).")
    if cell_edge_signs is None or cell_edge_signs.shape != cell_edges.shape:
        raise PersistenceError("3D archives require cell_edge_signs matching cell_edges.")
    if np.any(edge_nodes[:, 0] >= edge_nodes[:, 1]):
        raise PersistenceError("edge_nodes must use strict ascending canonical orientation.")
    if edge_nodes.size and (np.any(edge_nodes < 0) or np.any(edge_nodes >= points.shape[0])):
        raise PersistenceError("edge_nodes contains an invalid node index.")
    if len({tuple(edge) for edge in edge_nodes.tolist()}) != edge_nodes.shape[0]:
        raise PersistenceError("edge_nodes contains a duplicate canonical edge.")
    if cell_edges.size and (np.any(cell_edges < 0) or np.any(cell_edges >= edge_nodes.shape[0])):
        raise PersistenceError("cell_edges contains an invalid canonical edge index.")
    if not np.all(np.isin(cell_edge_signs, (-1, 1))):
        raise PersistenceError("cell_edge_signs must contain only -1 or +1.")

    local_pairs = ((0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3))
    for row, cell in enumerate(cells):
        for column, ((first, second), edge_index) in enumerate(
            zip(local_pairs, cell_edges[row], strict=True)
        ):
            endpoints = tuple(int(value) for value in edge_nodes[int(edge_index)])
            expected_endpoints = tuple(
                sorted((int(cell[first]), int(cell[second])))
            )
            if endpoints != expected_endpoints:
                raise PersistenceError(
                    "cell_edges columns must follow the declared local Nedelec edge order."
                )
            expected_sign = 1 if int(cell[first]) < int(cell[second]) else -1
            if int(cell_edge_signs[row, column]) != expected_sign:
                raise PersistenceError(
                    "cell_edge_signs disagrees with canonical edge orientation."
                )

    node_pairs = optional.get("periodic_node_pairs")
    edge_pairs = optional.get("periodic_edge_pairs")
    if edge_pairs is not None:
        if node_pairs is None:
            raise PersistenceError("periodic_edge_pairs require periodic_node_pairs.")
        if edge_pairs.ndim != 2 or edge_pairs.shape[1] not in (2, 3):
            raise PersistenceError("periodic_edge_pairs must have two or three columns.")
        if edge_pairs.size and (
            np.any(edge_pairs[:, :2] < 0)
            or np.any(edge_pairs[:, :2] >= edge_nodes.shape[0])
        ):
            raise PersistenceError("A periodic edge pair is invalid.")
        if (
            np.unique(edge_pairs[:, 0]).size != edge_pairs.shape[0]
            or np.unique(edge_pairs[:, 1]).size != edge_pairs.shape[0]
        ):
            raise PersistenceError("Periodic edge_pairs must form a one-to-one map.")
        signs = (
            edge_pairs[:, 2]
            if edge_pairs.shape[1] == 3
            else np.ones(edge_pairs.shape[0], dtype=np.int64)
        )
        if not np.all(np.isin(signs, (-1, 1))):
            raise PersistenceError("Periodic edge signs must contain only -1 or +1.")
        node_map = {
            int(slave): int(master) for slave, master in node_pairs.tolist()
        }
        for (slave_edge, master_edge), sign in zip(
            edge_pairs[:, :2], signs, strict=True
        ):
            slave_endpoints = edge_nodes[int(slave_edge)]
            try:
                mapped = tuple(node_map[int(node)] for node in slave_endpoints)
            except KeyError as exc:
                raise PersistenceError(
                    "A periodic slave edge endpoint is absent from periodic_node_pairs."
                ) from exc
            expected_master = tuple(sorted(mapped))
            actual_master = tuple(int(value) for value in edge_nodes[int(master_edge)])
            expected_sign = 1 if mapped[0] < mapped[1] else -1
            if actual_master != expected_master or int(sign) != expected_sign:
                raise PersistenceError(
                    "Periodic edge pair/sign disagrees with the periodic node map."
                )


def _validate_periodic_node_pairs(
    points: NDArray[np.float64], node_pairs: NDArray[np.int64] | None
) -> None:
    if node_pairs is None:
        return
    if node_pairs.ndim != 2 or node_pairs.shape[1] != 2:
        raise PersistenceError("periodic_node_pairs must have shape (N, 2).")
    if node_pairs.size and (
        np.any(node_pairs < 0)
        or np.any(node_pairs >= points.shape[0])
        or np.any(node_pairs[:, 0] == node_pairs[:, 1])
    ):
        raise PersistenceError("A periodic node pair is invalid.")
    if (
        np.unique(node_pairs[:, 0]).size != node_pairs.shape[0]
        or np.unique(node_pairs[:, 1]).size != node_pairs.shape[0]
    ):
        raise PersistenceError("Periodic node_pairs must form a one-to-one map.")


def mesh_record(mode_set: PeriodicModeSet) -> dict[str, Any]:
    fields = mode_set[0].fields
    for mode in mode_set[1:]:
        other = mode.fields
        if (
            other.dimension != fields.dimension
            or not np.array_equal(other.mesh_points, fields.mesh_points)
            or not np.array_equal(other.mesh_cells, fields.mesh_cells)
            or not np.array_equal(other.coordinates, fields.coordinates)
            or not np.array_equal(other.sample_element_indices, fields.sample_element_indices)
        ):
            raise PersistenceError("All modes in one case must share one mesh and sample grid.")
    points = _pad_points(fields.mesh_points, fields.dimension)
    samples = _pad_points(fields.coordinates, fields.dimension)
    cells = np.asarray(fields.mesh_cells, dtype=np.int64)
    owners = np.asarray(fields.sample_element_indices, dtype=np.int64)
    element_tags = _metadata_array(mode_set, fields, "mesh_element_tags", np.int64)
    if element_tags is None:
        element_tags = np.zeros(cells.shape[0], dtype=np.int64)
    if element_tags.shape != (cells.shape[0],):
        raise PersistenceError("mesh_element_tags must contain one value per cell.")
    optional: dict[str, NDArray[Any]] = {}
    for key, dtype in (
        ("periodic_node_pairs", np.int64),
        ("periodic_edge_pairs", np.int64),
        ("edge_nodes", np.int64),
        ("cell_edges", np.int64),
        ("cell_edge_signs", np.int8),
    ):
        value = _metadata_array(mode_set, fields, key, dtype)
        if value is not None:
            optional[key] = value
    _validate_periodic_node_pairs(points, optional.get("periodic_node_pairs"))
    if fields.dimension == 3:
        _validate_3d_edge_topology(points, cells, optional)
    raw_boundaries = mode_set.metadata.get("boundary_facets", {})
    boundaries: dict[str, NDArray[np.int64]] = {}
    if hasattr(raw_boundaries, "items"):
        for name, values in raw_boundaries.items():
            facets = np.asarray(values, dtype=np.int64)
            if facets.ndim != 2 or facets.shape[1] != fields.dimension:
                raise PersistenceError(
                    f"Boundary {name!r} must have shape (N, {fields.dimension})."
                )
            if np.any(facets < 0) or np.any(facets >= points.shape[0]):
                raise PersistenceError(f"Boundary {name!r} contains an invalid node index.")
            if facets.shape[0]:
                boundaries[str(name)] = facets
    reference_z = float(np.min(points[:, 2]))
    raw_physical_names = mode_set.metadata.get("physical_names", {})
    physical_names = (
        {int(key): str(value) for key, value in raw_physical_names.items()}
        if hasattr(raw_physical_names, "items")
        else {}
    )
    return {
        "dimension": fields.dimension,
        "topology": "triangle3" if fields.dimension == 2 else "tetra4",
        "points": points,
        "cells": cells,
        "samples": samples,
        "owners": owners,
        "element_tags": element_tags,
        "period": float(mode_set.period),
        "reference_z": reference_z,
        "optional": optional,
        "boundaries": boundaries,
        "physical_names": physical_names,
    }


def mesh_key(record: dict[str, Any]) -> str:
    optional = record["optional"]
    values: list[Any] = [
        record["dimension"], record["topology"], record["period"], record["reference_z"],
        record["points"], record["cells"], record["samples"], record["owners"],
        record["element_tags"],
    ]
    for name in sorted(optional):
        values.extend((name, optional[name]))
    for name in sorted(record["boundaries"]):
        values.extend((name, record["boundaries"][name]))
    for identifier, name in sorted(record["physical_names"].items()):
        values.extend(("physical_name", int(identifier), str(name)))
    return content_digest(values)


def coefficient_space(dim, order):
    if dim == 2:
        return "P2-scalar-nodal" if order == 2 else "P1-scalar-nodal"
    return "Nedelec-N2-canonical-edges-faces" if order == 2 else "Nedelec-N1-canonical-edges"


def coefficient_count(mesh, order):
    dim = mesh["dimension"]
    base = len(mesh["points"]) if dim == 2 else len(mesh["optional"]["edge_nodes"])
    if order == 1:
        return base
    # Codimension-one entities are edges in 2D and triangular faces in 3D.
    from itertools import combinations
    cells = mesh["cells"]
    facets = np.concatenate([cells[:, side] for side in combinations(range(dim + 1), dim)])
    count = len(np.unique(np.sort(facets, axis=1), axis=0))
    return base + count if dim == 2 else 2 * (base + count)


def write_mesh(group, mesh):
    group.attrs["dimension"] = mesh["dimension"]
    group.attrs["topology"] = mesh["topology"]
    group.attrs["periodic_axis"] = "z"
    group.attrs["period_m"] = mesh["period"]
    group.attrs["reference_z_m"] = mesh["reference_z"]
    group.attrs["edge_orientation"] = "ascending-node-index"
    write_filtered(group, "points", mesh["points"])
    write_filtered(group, "cells", mesh["cells"])
    write_filtered(group, "cell_region_id", mesh["element_tags"])
    optional = mesh["optional"]
    for name in ("edge_nodes", "cell_edges"):
        if name in optional:
            write_filtered(group, name, optional[name])
    if "cell_edge_signs" in optional:
        write_filtered(group, "cell_edge_sign", optional["cell_edge_signs"])
    if mesh["boundaries"]:
        boundary = group.create_group("boundary")
        boundary_names = sorted(mesh["boundaries"])
        facets = np.concatenate([mesh["boundaries"][name] for name in boundary_names])
        tags = np.concatenate(
            [
                np.full(mesh["boundaries"][name].shape[0], tag, dtype=np.int64)
                for tag, name in enumerate(boundary_names, 1)
            ]
        )
        write_filtered(boundary, "facets", facets)
        write_filtered(boundary, "tag", tags)
        names = boundary.create_group("names")
        names.create_dataset("tag", data=np.arange(1, len(boundary_names) + 1))
        write_text(names, "name", boundary_names)
    if "periodic_node_pairs" in optional:
        periodic = group.create_group("periodic")
        write_filtered(periodic, "node_pairs", optional["periodic_node_pairs"])
        affine = np.eye(4, dtype=np.float64)
        affine[2, 3] = mesh["period"]
        periodic.create_dataset("affine", data=affine)
        if "periodic_edge_pairs" in optional:
            edge_pairs = np.asarray(optional["periodic_edge_pairs"], dtype=np.int64)
            if edge_pairs.ndim != 2 or edge_pairs.shape[1] not in (2, 3):
                raise PersistenceError("periodic_edge_pairs must have two or three columns.")
            write_filtered(periodic, "edge_pairs", edge_pairs[:, :2])
            signs = edge_pairs[:, 2] if edge_pairs.shape[1] == 3 else np.ones(edge_pairs.shape[0])
            write_filtered(periodic, "edge_sign", np.asarray(signs, dtype=np.int8))
    if mesh["physical_names"]:
        names = group.create_group("physical_names")
        ids = sorted(int(value) for value in mesh["physical_names"])
        names.create_dataset("id", data=np.asarray(ids, dtype=np.int64))
        write_text(names, "name", [str(mesh["physical_names"][value]) for value in ids])
    sample_group = group.create_group("samples")
    write_filtered(sample_group, "points", mesh["samples"])
    write_filtered(sample_group, "owner_cell", mesh["owners"])


def write_material(group, material):
    group.attrs["mesh_index"] = material["mesh_index"]
    cells = material["epsilon"].shape[0]
    write_filtered(
        group, "epsilon_r", material["epsilon"], chunks=(min(cells, 16_384), 3)
    )
    write_filtered(group, "mu_r", material["mu"], chunks=(min(cells, 16_384), 3))
    write_filtered(group, "pml_fraction", material["pml"], chunks=(min(cells, 16_384),))


class MeshCache:
    """Only the last mesh and material state remain resident between case reads."""

    def __init__(self):
        self._mesh_cache: dict[int, dict[str, Any]] = {}
        self._material_cache: dict[int, dict[str, Any]] = {}

    def clear(self):
        self._mesh_cache.clear()
        self._material_cache.clear()

    def read_mesh(self, archive: h5py.File, index: int) -> dict[str, Any]:
        if index in self._mesh_cache:
            return self._mesh_cache[index]
        meshes = require_group(archive, "meshes")
        group = require_group(meshes, f"{index:06d}")
        dimension = int(group.attrs.get("dimension", -1))
        topology = text(group.attrs.get("topology", ""))
        if (dimension, topology) not in ((2, "triangle3"), (3, "tetra4")):
            raise PersistenceError("Mesh dimension/topology is unsupported.")
        if text(group.attrs.get("periodic_axis", "")) != "z":
            raise PersistenceError("Only z-periodic meshes are supported.")
        points = read_real(require_dataset(group, "points"))
        cells = read_int(require_dataset(group, "cells"))
        if points.ndim != 2 or points.shape[1] != 3 or not points.shape[0]:
            raise PersistenceError("Mesh points must have shape (N, 3).")
        if cells.ndim != 2 or cells.shape[1] != dimension + 1 or not cells.shape[0]:
            raise PersistenceError("Mesh cells have an invalid shape.")
        if np.any(cells < 0) or np.any(cells >= points.shape[0]):
            raise PersistenceError("Mesh cells contain an out-of-range node index.")
        samples_group = require_group(group, "samples")
        samples = read_real(require_dataset(samples_group, "points"))
        owners = read_int(require_dataset(samples_group, "owner_cell"))
        if samples.ndim != 2 or samples.shape[1] != 3 or owners.shape != (samples.shape[0],):
            raise PersistenceError("Visualization samples have inconsistent shapes.")
        if np.any(owners < 0) or np.any(owners >= cells.shape[0]):
            raise PersistenceError("A visualization sample has an invalid owner cell.")
        optional = {
            name: read_int(group[name])
            for name in ("cell_region_id", "edge_nodes", "cell_edges")
            if name in group
        }
        if "cell_region_id" in optional and optional["cell_region_id"].shape != (
            cells.shape[0],
        ):
            raise PersistenceError("cell_region_id must contain one value per mesh cell.")
        if "cell_edge_sign" in group:
            optional["cell_edge_signs"] = read_int(group["cell_edge_sign"])
        boundaries: dict[str, NDArray[np.int64]] = {}
        if "boundary" in group:
            boundary = require_group(group, "boundary")
            facets = read_int(require_dataset(boundary, "facets"))
            tags = read_int(require_dataset(boundary, "tag"))
            if facets.ndim != 2 or facets.shape[1] != dimension or tags.shape != (facets.shape[0],):
                raise PersistenceError("Boundary facets/tags have inconsistent shapes.")
            if facets.size and (np.any(facets < 0) or np.any(facets >= points.shape[0])):
                raise PersistenceError("A boundary facet contains an invalid node index.")
            tag_names: dict[int, str] = {}
            if "names" in boundary:
                names = require_group(boundary, "names")
                name_tags = read_int(require_dataset(names, "tag"))
                name_values = read_strings(require_dataset(names, "name"))
                tag_names = dict(zip(name_tags.tolist(), name_values, strict=True))
            for tag in np.unique(tags):
                boundaries[tag_names.get(int(tag), f"boundary_{int(tag)}")] = facets[tags == tag]
        if "periodic" in group:
            periodic = require_group(group, "periodic")
            node_pairs = read_int(require_dataset(periodic, "node_pairs"))
            if node_pairs.ndim != 2 or node_pairs.shape[1] != 2:
                raise PersistenceError("Periodic node_pairs must have shape (N, 2).")
            if node_pairs.size and (
                np.any(node_pairs < 0)
                or np.any(node_pairs >= points.shape[0])
                or np.any(node_pairs[:, 0] == node_pairs[:, 1])
            ):
                raise PersistenceError("A periodic node pair is invalid.")
            _validate_periodic_node_pairs(points, node_pairs)
            optional["periodic_node_pairs"] = node_pairs
            if "affine" in periodic:
                affine = read_real(periodic["affine"])
                if affine.shape != (4, 4):
                    raise PersistenceError("Periodic affine must have shape (4, 4).")
            if "edge_pairs" in periodic:
                pairs = read_int(periodic["edge_pairs"])
                signs = read_int(require_dataset(periodic, "edge_sign"))
                if pairs.ndim != 2 or pairs.shape[1] != 2 or signs.shape != (pairs.shape[0],):
                    raise PersistenceError("Periodic edge pairs/signs have inconsistent shapes.")
                edge_count = optional.get("edge_nodes", np.empty((0, 2))).shape[0]
                if pairs.size and (np.any(pairs < 0) or np.any(pairs >= edge_count)):
                    raise PersistenceError("A periodic edge pair is invalid.")
                if not np.all(np.isin(signs, (-1, 1))):
                    raise PersistenceError("Periodic edge signs must contain only -1 or +1.")
                optional["periodic_edge_pairs"] = np.column_stack((pairs, signs))
        physical_names: dict[int, str] = {}
        if "physical_names" in group:
            names_group = require_group(group, "physical_names")
            identifiers = read_int(require_dataset(names_group, "id"))
            names = read_strings(require_dataset(names_group, "name"))
            if identifiers.ndim != 1 or identifiers.shape[0] != len(names):
                raise PersistenceError("physical_names ids/names have inconsistent shapes.")
            if np.unique(identifiers).size != identifiers.size:
                raise PersistenceError("physical_names contains a duplicate id.")
            physical_names = {
                int(identifier): name
                for identifier, name in zip(identifiers.tolist(), names, strict=True)
            }
        if dimension == 3:
            _validate_3d_edge_topology(points, cells, optional)
        record = {
            "dimension": dimension,
            "topology": topology,
            "period": float(group.attrs.get("period_m", np.nan)),
            "reference_z": float(group.attrs.get("reference_z_m", np.nan)),
            "points": points,
            "cells": cells,
            "samples": samples,
            "owners": owners,
            "optional": optional,
            "boundaries": boundaries,
            "physical_names": physical_names,
        }
        if (
            not np.isfinite(record["period"])
            or record["period"] <= 0.0
            or not np.isfinite(record["reference_z"])
        ):
            raise PersistenceError("Mesh period/reference_z metadata is invalid.")
        self._mesh_cache.clear()
        self._mesh_cache[index] = record
        return record

    def read_material(self, archive: h5py.File, index: int) -> dict[str, Any]:
        if index in self._material_cache:
            return self._material_cache[index]
        states = require_group(archive, "material_states")
        group = require_group(states, f"{index:06d}")
        epsilon = read_complex(require_dataset(group, "epsilon_r"))
        mu = read_complex(require_dataset(group, "mu_r"))
        pml = read_real(require_dataset(group, "pml_fraction"))
        if epsilon.ndim != 2 or epsilon.shape[1] != 3 or mu.shape != epsilon.shape:
            raise PersistenceError("Material epsilon_r/mu_r must share shape (Ncells, 3).")
        if pml.shape != (epsilon.shape[0],) or np.any((pml < 0.0) | (pml > 1.0)):
            raise PersistenceError("Material PML fractions are invalid.")
        record = {
            "mesh_index": int(group.attrs.get("mesh_index", -1)),
            "epsilon": epsilon,
            "mu": mu,
            "pml": pml,
        }
        self._material_cache.clear()
        self._material_cache[index] = record
        return record
