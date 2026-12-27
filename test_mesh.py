import unittest

import numpy as np

from mesh import ENERGIES, N, PROFILES, edit_mesh, make_grid


class MeshTests(unittest.TestCase):
    def test_grid_and_obj_round_trip(self):
        edit = edit_mesh()
        lines = edit.obj().splitlines()
        points = np.array([s.split()[1:] for s in lines if s.startswith("v ")], float)
        faces = np.array([s.split()[1:] for s in lines if s.startswith("f ")], int)
        self.assertEqual(points.shape, (289, 3))
        self.assertEqual(faces.shape, (512, 3))
        np.testing.assert_allclose(points, edit.vertices, atol=1e-11)
        np.testing.assert_array_equal(faces - 1, edit.faces)
        a, b, c = points[(faces - 1).T]
        self.assertTrue((np.cross(b - a, c - a)[:, 2] > 0).all())

    def test_default_metrics(self):
        metrics = edit_mesh().metrics
        self.assertAlmostEqual(metrics["Mean curve error"], 0.0002135918)
        self.assertAlmostEqual(metrics["Mean boundary drift"], 0.0001746486)
        self.assertAlmostEqual(metrics["Peak displacement"], 0.2997128228)
        self.assertEqual(metrics["Moved ≥ 0.01"], 221)

    def test_zero_lift_preserves_nonflat_input(self):
        for energy in ENERGIES:
            edit = edit_mesh(lift=0, energy=energy)
            np.testing.assert_array_equal(edit.vertices, edit.original)

    def test_profiles_and_sign(self):
        for profile in PROFILES:
            raised = edit_mesh(profile=profile, row=3)
            lowered = edit_mesh(profile=profile, row=3, lift=-0.3)
            np.testing.assert_allclose(raised.dz, -lowered.dz, atol=1e-14)
            np.testing.assert_array_equal(raised.vertices[:, :2], raised.original[:, :2])
            np.testing.assert_array_equal(raised.curve, np.arange(3 * N, 4 * N))
            target = raised.target[:, 2] - raised.original[raised.curve, 2]
            np.testing.assert_allclose(target[[0, -1]], 0.0, atol=1e-14)
            self.assertAlmostEqual(np.max(target), 0.3)

    def test_gradient_is_zero_on_free_vertices(self):
        # Check stationarity independently by accumulating edge differences.
        _, _, edges = make_grid()
        self.assertEqual(len(edges), 544)
        i, j = edges.T

        def laplace(u):
            out = np.zeros_like(u)
            np.add.at(out, i, u[i] - u[j])
            np.add.at(out, j, u[j] - u[i])
            return out

        for energy in ENERGIES:
            for pinned in (False, True):
                for row in (1, 15):
                    with self.subTest(energy=energy, pinned=pinned, row=row):
                        edit = edit_mesh(energy=energy, pinned=pinned, row=row,
                                         profile="Wave", lift=-0.55, smoothness=20)
                        u, c, b = edit.dz, edit.curve, edit.boundary
                        gradient = 20 * (laplace(u) / len(edges) if energy == "Edge tension"
                                         else laplace(laplace(u)) / len(u))
                        gradient[c] += 40 * (edit.vertices[c, 2] - edit.target[:, 2]) / len(c)
                        if pinned:
                            rim = np.r_[b, c[0], c[-1]]
                            np.testing.assert_array_equal(u[rim], 0)
                            gradient = np.delete(gradient, rim)
                        else:
                            gradient[b] += 40 * u[b] / len(b)
                        np.testing.assert_allclose(gradient, 0, atol=1e-12)

    def test_invalid_controls(self):
        for bad in (dict(row=0), dict(row=16), dict(row=3.5), dict(lift=float("nan")),
                    dict(smoothness=0), dict(energy="unknown"), dict(profile="unknown")):
            with self.assertRaises(ValueError):
                edit_mesh(**bad)


if __name__ == "__main__":
    unittest.main()
