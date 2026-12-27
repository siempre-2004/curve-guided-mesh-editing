"""A small, directly solvable curve-editing problem on a regular height field."""

from dataclasses import dataclass

import numpy as np


N = 17
PROFILES = ("Parabola", "Quartic", "Wave")
ENERGIES = ("Edge tension", "Laplacian bending")


@dataclass(frozen=True)
class Edit:
    original: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    curve: np.ndarray
    boundary: np.ndarray
    target: np.ndarray

    @property
    def dz(self):
        return self.vertices[:, 2] - self.original[:, 2]

    @property
    def metrics(self):
        moved = np.abs(self.dz)
        error = self.vertices[self.curve, 2] - self.target[:, 2]
        return {
            "Mean curve error": np.mean(np.abs(error)),
            "Mean boundary drift": np.mean(moved[self.boundary]),
            "Peak displacement": moved.max(),
            "Moved ≥ 0.01": int(np.count_nonzero(moved >= 0.01)),
        }

    def obj(self):
        """OBJ face indices start at 1. The Z axis points up."""
        lines = ["# Curve-guided mesh edit", "o surface"]
        lines.extend(f"v {x:.12g} {y:.12g} {z:.12g}" for x, y, z in self.vertices)
        lines.extend(f"f {a} {b} {c}" for a, b, c in self.faces + 1)
        return "\n".join(lines) + "\n"


def make_grid():
    axis = np.linspace(-1, 1, N)
    x, y = np.meshgrid(axis, axis)
    z = 0.08 * np.sin(np.pi * x) * np.cos(np.pi * y)
    vertices = np.column_stack((x.ravel(), y.ravel(), z.ravel()))
    ids = np.arange(N * N).reshape(N, N)
    a = ids[:-1, :-1].ravel()
    faces = np.vstack((
        np.column_stack((a, a + 1, a + N)),
        np.column_stack((a + 1, a + N + 1, a + N)),
    ))
    # Triangulation is for display and export only. Smooth over horizontal
    # and vertical neighbors, just as in the original four-neighbor model.
    edges = np.vstack((
        np.column_stack((ids[:, :-1].ravel(), ids[:, 1:].ravel())),
        np.column_stack((ids[:-1].ravel(), ids[1:].ravel())),
    ))
    return vertices, faces, edges


def profile_values(x, profile):
    if profile == "Parabola":
        return 1 - x**2
    if profile == "Quartic":
        return 1 - x**4
    if profile == "Wave":
        return np.where(np.abs(x) == 1, 0.0, np.sin(np.pi * x))
    raise ValueError(f"Unknown profile: {profile}")


def edit_mesh(*, lift=0.30, row=N // 2, profile="Parabola", smoothness=3.0,
              energy="Edge tension", pinned=False):
    """Solve for Z offsets. The mesh geometry itself is never smoothed."""
    if not isinstance(row, (int, np.integer)) or not 1 <= row <= N - 2:
        raise ValueError("Choose an interior grid row")
    if not np.isfinite(lift) or not np.isfinite(smoothness) or smoothness <= 0:
        raise ValueError("Lift must be finite and smoothness finite and positive")

    vertices, faces, edges = make_grid()
    curve = np.arange(row * N, (row + 1) * N)
    target = vertices[curve].copy()
    requested = lift * profile_values(target[:, 0], profile)
    target[:, 2] += requested
    perimeter = np.flatnonzero((np.abs(vertices[:, :2]) == 1).any(axis=1))
    # The curve endpoints belong to the handle and are omitted from the
    # original soft boundary penalty. Pinned mode fixes the whole perimeter.
    boundary = np.setdiff1d(perimeter, curve)

    size = len(vertices)
    laplacian = np.zeros((size, size))
    i, j = edges.T
    laplacian[i, j] = laplacian[j, i] = -1
    np.fill_diagonal(laplacian, -laplacian.sum(axis=1))
    if energy == "Edge tension":
        system = (smoothness / len(edges)) * laplacian
    elif energy == "Laplacian bending":
        system = (smoothness / size) * (laplacian.T @ laplacian)
    else:
        raise ValueError(f"Unknown energy: {energy}")

    # Normal equations for the two mean squared errors and the smoothness
    # term. Eliminating pinned unknowns imposes exactly zero displacement.
    rhs = np.zeros(size)
    rhs[curve] = (40 / len(curve)) * requested
    system[curve, curve] += 40 / len(curve)
    edited = vertices.copy()
    if pinned:
        free = np.setdiff1d(np.arange(size), perimeter)
        edited[free, 2] += np.linalg.solve(system[np.ix_(free, free)], rhs[free])
    else:
        system[boundary, boundary] += 40 / len(boundary)
        edited[:, 2] += np.linalg.solve(system, rhs)
    return Edit(vertices, edited, faces, curve, boundary, target)
