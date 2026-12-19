"""Correctness, synchronization and ownership of the mapped CUDA MPC graph."""

import gc
import unittest
import weakref

import numpy as np
import torch

from psdf_ros.core.analytic_psdf_casadi import AnalyticPSDFCasADi
from psdf_ros.core.psdf_wrapper import PSDFWrapper


SQUARE = torch.tensor([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]], dtype=torch.float32)


def make_wrapper(dtype=torch.float32, slots=4, batch=16):
    wrapper = PSDFWrapper(SQUARE.to(dtype), 50, slots, device="cuda", backend="cuda",
                          graph_batch_size=batch)
    wrapper.warmup_mpc()
    return wrapper


def upload(wrapper, count, x):
    """A thin wall in the last active slot, preceded by more distant walls."""
    wall = torch.tensor([[0., 1.], [.004, 1.], [.004, -1.], [0., -1.]], dtype=wrapper.A.dtype)
    starts = [wall + wall.new_tensor([4. + i, 0.]) for i in range(count)]
    if starts:
        starts[-1] = wall + wall.new_tensor([x, 0.])
    wrapper.update_edge_clusters(starts, [p.roll(-1, 0) for p in starts])


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class CudaMPCGraphTests(unittest.TestCase):
    def test_auto_graph_with_oversized_obstacle_capacity(self):
        # ROS can reserve more than 16 edges. The graph must keep the actual
        # row stride, and must never drop edges on a wider active polygon.
        wrapper = PSDFWrapper(SQUARE, 50, 64, "cuda", graph_batch_size=16)
        wrapper.warmup_mpc()
        graph = wrapper._mpc_graph
        self.assertIsNotNone(graph)
        poses = np.zeros((16, 3))
        upload(wrapper, 50, .75)
        np.testing.assert_array_equal(wrapper.start_mpc_query(poses).finish()[:, 3], .25)
        angles = torch.arange(17) * (2 * torch.pi / 17)
        polygon = torch.stack([3 + angles.cos(), angles.sin()], dim=1)
        wrapper.update_edge_clusters([polygon], [polygon.roll(-1, 0)])
        self.assertIsNone(wrapper.start_mpc_query(poses))
        reference = PSDFWrapper(SQUARE, 1, 17, backend="torch")
        reference.update_edge_clusters([polygon], [polygon.roll(-1, 0)])
        expected = AnalyticPSDFCasADi(reference).get_params(poses)
        actual = AnalyticPSDFCasADi(wrapper, "cuda").get_params(poses)
        np.testing.assert_allclose(actual, expected, atol=1e-5)
        upload(wrapper, 2, 1.25)
        self.assertIs(wrapper.start_mpc_query(poses), graph)
        np.testing.assert_array_equal(graph.finish()[:, 3], .75)

    def test_padded_scene_written_on_another_stream(self):
        # The private graph stream must see the mask and both endpoints
        # without an extra synchronization from the caller.
        writer = torch.cuda.Stream()
        for dtype, batch in ((torch.float32, 5), (torch.float64, 21)):
            with self.subTest(dtype=dtype, batch=batch):
                wrapper = make_wrapper(dtype, slots=8, batch=batch)
                poses = np.zeros((batch, 3), dtype=np.float32)
                for x, mask_near, expected in ((.75, False, .25), (1.25, True, 1.5), (.5, False, 0.)):
                    with torch.cuda.stream(writer):
                        square = SQUARE.to("cuda", dtype)
                        starts = torch.stack([square + square.new_tensor([x + .5, 0.]),
                                              square + square.new_tensor([2.5, 0.])])
                        mask = torch.ones(2, 4, device="cuda", dtype=torch.bool)
                        mask[0] = not mask_near
                        wrapper.update_edge_clusters(starts, starts.roll(-1, 1), mask)
                    result = wrapper.start_mpc_query(poses).finish(dtype=np.float64)
                    np.testing.assert_array_equal(result[:, 3], expected)
                wrapper.clear_clusters()
                self.assertIsNone(wrapper.start_mpc_query(poses))

    def test_changing_geometry_matches_direct_cuda_tensor_queries_bitwise(self):
        for dtype, slots, batch in ((torch.float32, 4, 16), (torch.float64, 16, 7)):
            with self.subTest(dtype=dtype, slots=slots, batch=batch):
                wrapper = make_wrapper(dtype, slots, batch)
                model = AnalyticPSDFCasADi(wrapper, "cuda")
                graph = wrapper._mpc_graph
                self.assertIsNotNone(graph)
                reference = PSDFWrapper(SQUARE.to(dtype), 50, slots, device="cuda",
                                        backend="cuda", use_cuda_graph=False)
                rng = np.random.default_rng(581)
                poses = rng.uniform([-.5, -.1, -.4], [1.5, .1, .4], (batch, 3))
                poses[0] = 0.
                # Keep the nominal identical on the first A -> B -> A sequence.
                # A stale mask leaves the previous, nearer wall in the last slot.
                frames = [(50, .75, poses), (1, 1.25, poses), (50, .75, poses),
                          (0, 0., poses), (3, .25, poses[::-1]), (49, .5, poses), (0, 0., poses)]
                results, expected = [], []
                for count, x, nominal in frames:
                    upload(reference, count, x)
                    q = torch.as_tensor(np.ascontiguousarray(nominal), device="cuda", dtype=dtype)
                    distance, gradient = reference(q)
                    expected.append(torch.cat((q, distance[:, None], gradient), dim=1).cpu().numpy())

                    upload(wrapper, count, x)
                    request = model.start_params(nominal)
                    if count:
                        self.assertIs(request, graph)
                        results.append(request.finish())
                    else:
                        self.assertIsNone(request)
                        results.append(model.get_params(nominal))
                        np.testing.assert_array_equal(results[-1][:, 3], 1000.)
                        np.testing.assert_array_equal(results[-1][:, 4:], 0.)
                    self.assertFalse(graph.pending)
                    self.assertIs(wrapper._mpc_graph, graph)
                self.assertEqual([p[0, 3] for p in results[:3]], [.25, .75, .25])
                # Compare after replays to catch output aliasing across calls.
                for actual, want in zip(results, expected):
                    self.assertEqual(actual.shape, (batch, 7))
                    self.assertEqual(actual.dtype, want.dtype)
                    self.assertEqual(actual.tobytes(), want.tobytes())

    def test_invalid_pose_and_single_in_flight_contract(self):
        poses = np.zeros((16, 3))
        wrapper = make_wrapper()
        upload(wrapper, 2, .75)
        graph = wrapper._mpc_graph
        self.assertIsNone(wrapper.start_mpc_query(poses[:-1]))
        with self.assertRaises(ValueError):
            graph.start(poses[:-1])
        with self.assertRaises(RuntimeError):
            graph.finish()
        for value in (np.nan, np.inf, 1e100):
            bad = poses.copy()
            bad[-1, -1] = value
            with np.errstate(over="ignore"), self.assertRaises(ValueError):
                wrapper.start_mpc_query(bad)
            self.assertFalse(graph.pending)
        self.assertIs(wrapper.start_mpc_query(poses), graph)
        self.assertTrue(graph.pending)
        try:
            with self.assertRaises(RuntimeError):
                wrapper.start_mpc_query(poses + .25)
            with self.assertRaises(RuntimeError):
                upload(wrapper, 1, 1.25)
            with self.assertRaises(RuntimeError):
                wrapper.clear_clusters()
        finally:
            actual = graph.finish(dtype=float)
        self.assertFalse(graph.pending)
        self.assertEqual(actual.dtype, np.float64)
        np.testing.assert_array_equal(actual[:, :3], poses)
        np.testing.assert_array_equal(actual[:, 3], .25)
        with self.assertRaises(RuntimeError):
            graph.finish()
        self.assertEqual(wrapper.start_mpc_query(poses).finish()[0, 3], .25)

    def test_explicit_reset_closes_pending_engine_before_recapture(self):
        poses = np.zeros((16, 3))
        wrapper = make_wrapper()
        upload(wrapper, 50, .75)
        old = wrapper.start_mpc_query(poses)
        wrapper._reset_cuda_graph()
        self.assertIsNone(wrapper._mpc_graph)
        self.assertFalse(old.pending)
        with self.assertRaises(RuntimeError):
            old.finish()
        old.close()
        with self.assertRaises(RuntimeError):
            old.start(poses)
        upload(wrapper, 1, 1.25)
        fresh = wrapper.start_mpc_query(poses)
        self.assertIsNot(fresh, old)
        np.testing.assert_array_equal(fresh.finish()[:, 3], .75)

    def test_graph_keeps_pending_buffers_alive_and_drains_abandoned_request(self):
        poses = np.zeros((16, 3))
        wrapper = make_wrapper()
        upload(wrapper, 1, .75)
        owner = weakref.ref(wrapper)
        request = wrapper.start_mpc_query(poses)
        del wrapper
        gc.collect()
        np.testing.assert_array_equal(request.finish()[:, 3], .25)
        del request
        gc.collect()
        self.assertIsNone(owner())

        wrapper = make_wrapper()
        upload(wrapper, 2, 1.25)
        owner = weakref.ref(wrapper)
        wrapper.start_mpc_query(poses)
        del wrapper
        gc.collect()
        torch.cuda.synchronize()
        self.assertIsNone(owner())
        replacement = make_wrapper()
        upload(replacement, 1, .5)
        np.testing.assert_array_equal(replacement.start_mpc_query(poses).finish()[:, 3], 0.)


if __name__ == "__main__":
    unittest.main()
