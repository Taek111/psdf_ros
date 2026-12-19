"""Check the generated acados update against the individual Python setters."""

import unittest
from unittest.mock import patch

import numpy as np

from psdf_ros.core.psdf_optimizer import PSDFOptimizer, PSDFOptimizerConfig
from psdf_ros.core.utils import AckermannSystem, DifferentialDriveSystem, State


class BatchSolverUpdateTests(unittest.TestCase):
    def make_optimizer(self, batch, vehicle, horizon, stages):
        cfg = PSDFOptimizerConfig()
        cfg.batch_solver_updates = batch
        cfg.device, cfg.psdf_backend = "cpu", "torch"
        cfg.horizon, cfg.tf = horizon, .1 * horizon
        cfg.trust_region_stages = stages
        cfg.vehicle_model = vehicle
        cfg.mat_Q = np.diag([20., 20., 2.])
        system_cls = AckermannSystem if vehicle == "ackermann" else DifferentialDriveSystem
        system = system_cls(np.zeros(3), vertices=[[-.1, -.1], [.1, -.1], [.1, .1], [-.1, .1]])
        opt = PSDFOptimizer()
        self.addCleanup(opt.cleanup)
        opt.setup(cfg, system, np.zeros((horizon, 3)), [])
        return opt

    def test_same_references_qp_bounds_and_solution(self):
        for vehicle, n, stages in (("differential", 5, 2), ("ackermann", 1, 5),
                                   ("ackermann", 3, 0)):
            with self.subTest(vehicle=vehicle, n=n, stages=stages):
                scalar = self.make_optimizer(False, vehicle, n, stages)
                batch = self.make_optimizer(True, vehicle, n, stages)
                state = State(np.array([1.2, -.4, .13]), [.1, 0.])
                for count in (n, n + 1):
                    # Exercise both an implicit terminal target and an explicit
                    # extra target, and a shifted warm start on the second solve.
                    ref = state._x + np.arange(1, count + 1)[:, None] * [.12, .01, -.01]
                    ok, u, x, info = scalar.solve(state, ref)
                    self.assertTrue(ok, info)
                    with patch.object(batch.solver, "custom_update",
                                      wraps=batch.solver.custom_update) as update:
                        ok, u_batch, x_batch, info = batch.solve(state, ref)
                        self.assertTrue(ok, info)
                        update.assert_called_once()
                    np.testing.assert_array_equal(u_batch, u)
                    np.testing.assert_array_equal(x_batch, x)
                    for k in range(n + 1):
                        np.testing.assert_array_equal(batch.solver.cost_get(k, "yref"),
                                                      scalar.solver.cost_get(k, "yref"))
                        for field in ("lbx", "ubx"):
                            np.testing.assert_array_equal(batch.solver.get_from_qp_in(k, field),
                                                          scalar.solver.get_from_qp_in(k, field))
                    state = State(x[:, 1] + [.001, .001, .001], u)

    def test_rejected_reference_prevents_solve(self):
        opt = self.make_optimizer(True, "differential", 2, 1)
        with self.assertRaises(ValueError):
            opt.set_reference_trajectory(np.zeros((1, 3)))
        opt.set_reference_trajectory(np.full((2, 3), np.nan))
        with patch.object(opt.solver, "solve") as solve:
            with self.assertRaisesRegex(RuntimeError, "failed to update"):
                opt.solve_nlp()
            solve.assert_not_called()
