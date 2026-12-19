"""End-to-end CPU collision models and their shared acados interface."""

from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np
import torch

from psdf_ros.core.analytic_psdf_casadi import AnalyticPSDFCasADi
from psdf_ros.core.cpu_distance import CPU_BACKENDS, CpuDistanceWrapper
from psdf_ros.core.obstacle_detector import _cap_vertices_symmetric
from psdf_ros.core.psdf_optimizer import PSDFOptimizer, PSDFOptimizerConfig
from psdf_ros.core.utils import AckermannSystem, DifferentialDriveSystem, State


SQUARE = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
NATIVE_BUILT = all(find_spec("psdf_ros." + mod) for mod in ("_psdf_cpu", "_gjk_muli32"))


@unittest.skipUnless(NATIVE_BUILT, "build with catkin_make psdf_cpu_backends")
class CpuDistanceTests(unittest.TestCase):
    def test_clockwise_laser_cap_and_offset_footprint_gradient(self):
        # Scout's line converter returns clockwise thin rectangles. The robot
        # origin need not coincide with the footprint centre (CARLA).
        cap = _cap_vertices_symmetric(np.array([2., -2.]), np.array([2., 2.]), .002)
        a = torch.tensor(cap, dtype=torch.float32)
        yaw = .24
        poses = np.array([[0., 0., yaw], [1.6, 0., yaw], [1.373, 0., 0.]])
        for backend in CPU_BACKENDS:
            with self.subTest(backend=backend):
                model = CpuDistanceWrapper(SQUARE + [.125, -.1], 2, 4, backend)
                model.update_edge_clusters([a], [a.roll(-1, 0)])
                bridge = AnalyticPSDFCasADi(model)
                with patch.object(model, "_scene", wraps=model._scene) as scene:
                    params = bridge.get_params(poses[::-1])[::-1]
                    scene.query_params.assert_called_once()
                    scene.query.assert_not_called()
                    self.assertTrue(np.shares_memory(scene.query_params.call_args.args[0], poses))
                self.assertEqual(params.shape, (3, 7))
                expected_pose = poses.astype(np.float32) if backend == "psdf_cpu" else poses
                np.testing.assert_array_equal(params[:, :3], expected_pose)
                front = .625 * np.cos(yaw) + .6 * np.sin(yaw)
                yaw_grad = .625 * np.sin(yaw) - .6 * np.cos(yaw)
                np.testing.assert_allclose(params[:, 3], [1.998 - front, .398 - front, 0.], atol=5e-7)
                np.testing.assert_allclose(params[:2, 4:], [[-1., 0., yaw_grad]] * 2, atol=5e-7)
                params[0, 3] = -1.
                self.assertGreater(bridge.get_params(poses[0])[3], 0.)

    def test_batched_endpoints_match_original_query_and_refresh_every_frame(self):
        poses = np.random.default_rng(256).uniform(-.5, .5, (16, 3))
        poses[0] = 0.
        for backend in CPU_BACKENDS:
            with self.subTest(backend=backend):
                model = CpuDistanceWrapper(SQUARE, 50, 4, backend)
                bridge = AnalyticPSDFCasADi(model)
                for count in (50, 1, 30, 50):
                    ccw = np.stack([SQUARE + [2. + (count-i)*.07, .2] for i in range(count)]).astype("f")
                    starts = ccw.copy()
                    starts[::2] = starts[::2, ::-1]
                    ends = np.roll(starts, -1, axis=1)
                    reference = model._scene_type(model._robot, list(ccw))
                    d, g = reference.query(poses.astype("f"))
                    expected = np.column_stack((poses.astype("f") if backend == "psdf_cpu" else poses, d, g))
                    for a, b in ((starts, ends), (list(torch.from_numpy(starts)), list(torch.from_numpy(ends)))):
                        with patch("psdf_ros.core.cpu_distance._polygon", side_effect=AssertionError):
                            model.update_edge_clusters(a, b)
                        actual = bridge.get_params(poses)
                        self.assertEqual(actual.dtype, np.float64)
                        self.assertTrue(actual.flags.c_contiguous)
                        self.assertEqual(actual.tobytes(), expected.astype(float).tobytes())
                for value in (np.nan, np.inf, 1e100):
                    bad = poses.copy()
                    bad[-1, -1] = value
                    with self.assertRaisesRegex(ValueError, "finite"):
                        bridge.get_params(bad)

    def test_packed_updates_validate_each_polygon_before_reuse(self):
        starts = np.stack((SQUARE + [2., 0.], SQUARE + [4., 0.])).astype("f")
        ends = np.roll(starts, -1, axis=1)
        for backend in CPU_BACKENDS:
            with self.subTest(backend=backend):
                model = CpuDistanceWrapper(SQUARE, 2, 4, backend)
                model.update_edge_clusters(starts, ends)
                for value in (99., np.nan):
                    invalid = ends.copy()
                    invalid[-1, -1, 0] = value
                    with self.assertRaises(ValueError):
                        model.update_edge_clusters(starts, invalid)
                    with self.assertRaisesRegex(RuntimeError, "Invalid obstacle"):
                        model.cpu_params(np.zeros((1, 3)))
                    model.update_edge_clusters(starts[1:], ends[1:])
                    self.assertEqual(model.cpu_params(np.zeros((1, 3)))[0, 3], 3.)
                for a, b in ((starts, ends[:, :-1]), (starts[:, :2], ends[:, :2]),
                             (np.tile(starts, (1, 2, 1)), np.tile(ends, (1, 2, 1)))):
                    with self.assertRaises(ValueError):
                        model.update_edge_clusters(a, b)

    def test_tie_policy_replacement_and_invalid_update_recovery(self):
        triangle = np.array([[1.5, -1.], [3., 0.], [1.5, 1.]])
        left = SQUARE - [2., 0.]
        for backend in CPU_BACKENDS:
            with self.subTest(backend=backend):
                model = CpuDistanceWrapper(SQUARE, 2, 4, backend)
                bridge = AnalyticPSDFCasADi(model)
                for polygons, sign in (([triangle, left], -1), ([left, triangle], 1)):
                    model.update_edge_clusters(polygons, [np.roll(p, -1, 0) for p in polygons])
                    # PSDF averages tied gradients. Muli keeps the first obstacle.
                    gx = 0. if backend == "psdf_cpu" else sign
                    np.testing.assert_allclose(bridge.get_params(np.zeros(3))[3:6], [1., gx, 0.])
                with self.assertRaisesRegex(ValueError, "closed"):
                    model.update_edge_clusters([left], [left])
                with self.assertRaisesRegex(RuntimeError, "Invalid obstacle"):
                    bridge.get_params(np.zeros(3))
                model.update_edge_clusters([], [])
                self.assertEqual(model.active_clusters, 0)
                np.testing.assert_array_equal(bridge.get_params(np.zeros(3)), [0, 0, 0, 1000, 0, 0, 0])
                with self.assertRaisesRegex(ValueError, "finite"):
                    bridge.get_params([np.nan, 0., 0.])

    def test_shared_rti_solver_horizon_bounds_and_clear(self):
        for backend in CPU_BACKENDS:
            for vehicle, system_cls in (("differential", DifferentialDriveSystem),
                                        ("ackermann", AckermannSystem)):
                with self.subTest(backend=backend, vehicle=vehicle), \
                        patch("torch.cuda.is_available", side_effect=AssertionError("unexpected CUDA")):
                    cfg = PSDFOptimizerConfig()
                    cfg.psdf_backend, cfg.device = backend, "cuda"
                    cfg.horizon, cfg.tf, cfg.trust_region_stages = 3, .3, 1
                    cfg.vehicle_model = vehicle
                    system = system_cls(np.zeros(3), vertices=SQUARE)
                    ref = np.tile([.45, 0., 0.], (cfg.horizon, 1))
                    opt = PSDFOptimizer()
                    self.addCleanup(opt.cleanup)
                    opt.setup(cfg, system, ref, [])
                    self.assertEqual(opt.device, "cpu")
                    opt.apply_slowdown(.5, .5)
                    wall = SQUARE + [1.09, 0.]
                    opt.update_edge_clusters([wall], [np.roll(wall, -1, 0)])
                    ok, u, x, info = opt.solve(system._state, ref)
                    self.assertTrue(ok, info)
                    self.assertEqual(x.shape, (3, cfg.horizon + 1))
                    self.assertLessEqual(abs(u[0]), .5 * cfg.vmax + 1e-6)
                    rows = np.stack([opt.solver.get(k, "p") for k in range(4)])
                    np.testing.assert_allclose(rows[[0, 2, 3], 3], .09, atol=2e-7)
                    self.assertLess(rows[1, 3], .09)
                    np.testing.assert_allclose(rows[:, 4], -1., atol=1e-6)
                    opt.update_obstacles([])
                    ok, _, _, info = opt.solve(State(x[:, 1], u), ref)
                    self.assertTrue(ok, info)
                    self.assertEqual(opt.solver.get(cfg.horizon, "p")[3], 1000.)
