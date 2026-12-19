"""Regression tests for the acados RTI bounds and PSDF safety rows."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from psdf_ros.core.psdf_optimizer import PSDFOptimizer, PSDFOptimizerConfig
from psdf_ros.core.utils import AckermannSystem, DifferentialDriveSystem, State


class PSDFOptimizerTests(unittest.TestCase):
    def test_query_latency_ends_when_cpu_receives_result(self):
        # Only a pending query overlaps bounds updates. A synchronous CPU
        # query does not start until those updates are complete.
        opt = PSDFOptimizer()
        opt.psdf_model = Mock()
        params = np.zeros((16, 7))
        pending = Mock()
        with patch("psdf_ros.core.psdf_optimizer.time") as clock:
            def bounds(_):
                clock.perf_counter.return_value = 3.

            def received(*args, **kwargs):
                clock.perf_counter.return_value = 5.
                return params

            opt._update_state_bounds = bounds
            opt.psdf_model.get_params.side_effect = received
            pending.finish.side_effect = received
            for handle, elapsed in ((pending, 5.), (None, 2.)):
                opt.psdf_model.start_params.return_value = handle
                clock.perf_counter.return_value = 0.
                self.assertIs(opt._query_and_update_bounds(params[:, :3]), params)
                self.assertEqual(opt.last_query_sec, elapsed)

    def make_optimizer(self, horizon=3, stages=1, ackermann=False, soft=False, device="cpu"):
        cfg = PSDFOptimizerConfig()
        cfg.device = device
        if device == "cuda":
            cfg.psdf_backend = "cuda"
        cfg.horizon, cfg.tf = horizon, 0.1 * horizon
        cfg.trust_region_stages = stages
        cfg.vmin, cfg.vmax = -0.9, 0.6  # the forward limit defines the box
        cfg.omegamin, cfg.omegamax = -0.5, 0.5
        cfg.d_safe = 0.01
        cfg.mat_Q = np.diag([15.0, 15.0, 1.0])
        cfg.mat_R = np.diag([0.05, 0.1])
        cfg.tol = 1e-7
        cfg.use_soft_constraint, cfg.slack_weight = soft, 2e3
        vertices = [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]]
        if ackermann:
            cfg.vehicle_model = "ackermann"
            cfg.wheelbase = 2.0
            cfg.steering_min, cfg.steering_max = -0.6, 0.6
            system = AckermannSystem(np.zeros(3), wheelbase=cfg.wheelbase, vertices=vertices)
        else:
            system = DifferentialDriveSystem(np.zeros(3), vertices=vertices)
        opt = PSDFOptimizer()
        self.addCleanup(opt.cleanup)
        opt.setup(cfg, system, np.zeros((horizon, 3)), [])
        return opt

    def solve_wall(self, opt, allowed_travel):
        # Bootstrap at the origin, then receive a measurement far from it.
        state = State(np.array([2.0, 1.0, 0.0]), np.zeros(2))
        ref = np.tile([2.25, 1.0, 0.0], (opt.N, 1))
        wall = 2.0 + 0.1 + opt.param.d_safe + allowed_travel
        opt.psdf_wrapper.add_rectangle_obstacle(wall, wall + 1, 0.0, 2.0)
        ok, command, trajectory, info = opt.solve(state, ref)
        self.assertTrue(ok, info)
        np.testing.assert_allclose(trajectory[:, 0], state._x, atol=1e-7)
        return command, trajectory, ref

    def test_leading_box_and_tightening_with_untightened_terminal(self):
        opt = self.make_optimizer()
        command, x, ref = self.solve_wall(opt, 0.145)
        half_width = 0.06 / np.sqrt(2)
        np.testing.assert_allclose(x[0] - 2.0, [0, half_width, half_width + 0.06, 0.145],
                                   atol=1e-6)
        gamma = 0.5 * (np.hypot(0.1, 0.1) + 0.155) * 0.05**2 + 0.06 * 0.05
        params = np.array([opt.solver.get(i, "p") for i in range(4)])
        np.testing.assert_allclose(params[:, 3], [0.155, 0.155 - gamma, 0.155, 0.155],
                                   atol=3e-7)

        # The next linearization uses the shifted solution, even after the
        # obstacle disappears. The original trajectory must remain intact.
        last_v = opt.solver.get(2, "u")[0]
        opt.update_obstacles([])
        ok, _, _, info = opt.solve(State(x[:, 1].copy(), command), ref)
        self.assertTrue(ok, info)
        params = np.array([opt.solver.get(i, "p") for i in range(4)])
        np.testing.assert_allclose(params[:-1, :3], x[:, 1:].T, atol=3e-7)
        np.testing.assert_allclose(params[-1, :3], x[:, -1] + [0.1 * last_v, 0, 0], atol=3e-7)
        np.testing.assert_array_equal(params[:, 3], 1000.0)

    def test_shift_across_pi_and_restart_after_failure(self):
        opt = self.make_optimizer(horizon=8, stages=5)
        pose = np.array([2.0, 1.0, np.pi - 1e-5])
        ref = np.tile(pose + [-1.0, -0.7, 0.5], (opt.N, 1))
        ok, command, x, info = opt.solve(State(pose, [0.5, 0.0]), ref)
        self.assertTrue(ok, info)
        self.assertGreater(x[2, 1], np.pi)
        inputs = np.stack([opt.solver.get(i, "u") for i in range(opt.N)])
        np.testing.assert_allclose(opt._next_nominal[1], np.vstack((inputs[1:], inputs[-1])))

        wrapped = x[:, 1] - [0, 0, 2 * np.pi]
        ref[:, 2] -= 2 * np.pi
        ok, _, _, info = opt.solve(State(wrapped, command), ref)
        self.assertTrue(ok, info)
        nominal = np.stack([opt.solver.get(i, "p")[:3] for i in range(opt.N)])
        np.testing.assert_allclose(nominal, x[:, 1:].T - [0, 0, 2 * np.pi], atol=3e-7)

        # A localization jump makes the old trust region unreachable.
        jump = State(wrapped + [5, 5, 0], np.zeros(2))
        ref[:, :2] += 5
        ok, command, _, _ = opt.solve(jump, ref)
        self.assertFalse(ok)
        np.testing.assert_array_equal(command, [0, 0])
        ok, _, _, info = opt.solve(jump, ref)
        self.assertTrue(ok, info)
        np.testing.assert_allclose(opt.solver.get(1, "p")[:3], jump._x, atol=5e-7)

    def test_one_step_ackermann_tightens_terminal(self):
        opt = self.make_optimizer(horizon=1, stages=5, ackermann=True)
        _, x, _ = self.solve_wall(opt, 0.025)
        rho_theta = 0.06 * np.tan(0.6) / 2.0
        gamma = 0.5 * (np.hypot(0.1, 0.1) + 0.035) * rho_theta**2 + 0.06 * rho_theta
        self.assertAlmostEqual(x[0, -1] - 2.0, 0.025 - gamma, delta=1e-6)

    def test_soft_terminal_without_tightening(self):
        opt = self.make_optimizer(stages=0, soft=True)
        _, x, _ = self.solve_wall(opt, 0.145)
        self.assertAlmostEqual(x[0, 1] - 2.0, 0.06, delta=1e-6)
        slack = opt.solver.get(opt.N, "sl")[0]
        self.assertGreater(slack, 0.0)
        self.assertAlmostEqual(x[0, -1] - 2.0 - 0.145, slack, delta=1e-6)

    def test_one_horizon_and_flat_solver_io(self):
        opt = self.make_optimizer(horizon=15, stages=5)
        solver = opt.solver
        with patch.object(solver, "set_flat", wraps=solver.set_flat) as write, \
                patch.object(solver, "get_flat", wraps=solver.get_flat) as read, \
                patch.object(opt.psdf_model, "get_params", wraps=opt.psdf_model.get_params) as query:
            solution = opt.solve_nlp()
        self.assertEqual(solution.status, 0)
        query.assert_called_once()
        self.assertEqual(query.call_args.args[0].shape, (16, 3))
        self.assertEqual([(c.args[0], c.args[1].size) for c in write.call_args_list],
                         [("x", 48), ("u", 30), ("p", 112)])
        self.assertEqual([c.args[0] for c in read.call_args_list], ["x", "u"])
        self.assertEqual(solution.get_state_trajectory().shape, (3, 16))
        self.assertEqual(solution.get_input_trajectory().shape, (2, 15))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_failed_setter_drains_graph_before_next_update(self):
        opt = self.make_optimizer(horizon=15, stages=5, device="cuda")
        graph = opt.psdf_wrapper._mpc_graph
        opt.psdf_wrapper.add_rectangle_obstacle(2., 3., -1., 1.)
        with patch.object(opt.solver, "constraints_set", side_effect=RuntimeError("setter failed")):
            with self.assertRaisesRegex(RuntimeError, "setter failed"):
                opt.solve_nlp()
        self.assertFalse(graph.pending)
        opt.psdf_wrapper.add_rectangle_obstacle(4., 5., -1., 1.)
        with patch.object(opt.psdf_model, "get_params", side_effect=AssertionError):
            self.assertEqual(opt.solve_nlp().status, 0)
        self.assertIs(graph, opt.psdf_wrapper._mpc_graph)
        self.assertAlmostEqual(opt.solver.get(15, "p")[3], 3.9, places=6)
