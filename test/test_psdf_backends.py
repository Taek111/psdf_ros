"""Regression tests for the ROS and distance-only PSDF interfaces."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from psdf_ros.core import PSDF, PSDFWrapper
from psdf_ros.core.analytic_psdf_casadi import AnalyticPSDFCasADi
from psdf_ros.core.psdf_torch import PSDFTorch
from psdf_ros.core.psdf_wrapper import psdfWrapper


SQUARE = torch.tensor([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
POSES = torch.tensor([[0., 0., 0.], [1.5, 0., 0.], [1.75, 0., 0.]])


class PSDFBackendTests(unittest.TestCase):
    def test_ros_shapes_witness_gradient_and_casadi_parameters(self):
        wrapper = PSDFWrapper(SQUARE, 2, 4)
        wrapper.add_rectangle_obstacle(2., 3., 0., 1.)
        # The closest faces overlap along y in [0, 0.5]. The midpoint
        # witness gives a yaw derivative of 0.25 on both sides of contact.
        distance, gradient = wrapper(POSES.double())
        torch.testing.assert_close(distance, torch.tensor([1.5, 0., -0.25]))
        torch.testing.assert_close(gradient, torch.tensor([[-1., 0., 0.25]]).expand(3, -1))
        bridge = AnalyticPSDFCasADi(wrapper)
        expected = torch.cat((POSES, distance[:, None], gradient), 1).numpy()
        np.testing.assert_array_equal(bridge.get_params(POSES), expected)
        np.testing.assert_array_equal(bridge.get_params(POSES[0]), expected[0])

    def test_source_wrapper_and_backward(self):
        wrapper = psdfWrapper(SQUARE, 2, 4, backend="torch")
        wrapper.add_rectangle_obstacle(2., 3., 0., 1.)
        pose = POSES.clone().requires_grad_()
        distance = wrapper(pose)
        self.assertEqual(distance.shape, (3, 1))
        distance.sum().backward()
        values, gradient = wrapper.distance_and_gradient(pose)
        torch.testing.assert_close(values, distance)
        torch.testing.assert_close(gradient, pose.grad)

    def test_replacing_masked_and_empty_obstacles(self):
        wrapper = PSDFWrapper(SQUARE, 3, 8)
        near, far = SQUARE + torch.tensor([2., 0.]), SQUARE + torch.tensor([5., 0.])
        starts = torch.stack([near, far])
        ends = starts.roll(-1, 1)
        mask = torch.tensor([[False] * 4, [True] * 4])
        for a, b in [(list(starts), list(ends)), (starts, ends)]:
            wrapper.update_edge_clusters(a, b, mask)
            self.assertEqual(wrapper.get_cluster_info()["total_active_edges"], 4)
            self.assertEqual(wrapper(POSES[0, :, None])[0].item(), 4.)
        wrapper.update_edge_clusters([], [])
        distance, gradient = wrapper(POSES[0])
        torch.testing.assert_close(distance, torch.tensor([1000.]))
        torch.testing.assert_close(gradient, torch.zeros(1, 3))

    def test_backend_selection(self):
        with self.assertRaisesRegex(ValueError, "Unknown PSDF backend"):
            PSDF(SQUARE, backend="invalid")
        wrapper = PSDFWrapper(SQUARE, 1, 4, device="cpu", backend="cuda")
        with self.assertRaisesRegex(ValueError, "requires"):
            wrapper.warmup()
        wrapper.add_rectangle_obstacle(2., 3., 0., 1.)
        with self.assertRaisesRegex(ValueError, "requires"):
            wrapper(POSES)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_large_obstacle_keeps_all_edges_on_torch_fallback(self):
        angles = torch.arange(17) * (2 * torch.pi / 17)
        starts = (torch.stack((angles.cos() + 3, angles.sin()), 1)).unsqueeze(0)
        ends = starts.roll(-1, 1)
        wrapper = PSDFWrapper(SQUARE.cuda(), 2, 64)
        wrapper.update_edge_clusters(starts, ends)
        with patch("psdf_ros.core.psdf_cuda.evaluate", side_effect=AssertionError("unsupported fusion")):
            actual = wrapper(POSES)
        self.assertTrue(actual[0].is_cuda)
        reference = PSDFWrapper(SQUARE, 1, 17, backend="torch")
        reference.update_edge_clusters(starts, ends)
        torch.testing.assert_close(tuple(t.cpu() for t in actual), reference(POSES))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_default_fusion_and_mpc_graph_replay(self):
        # Exercise both tile widths and an oversized ROS allocation. A fallback
        # would hide JIT or dispatch failures in a simple numerical comparison.
        for dtype, capacity in [(torch.float32, 4), (torch.float64, 64)]:
            with self.subTest(dtype=dtype, capacity=capacity):
                wrapper = PSDFWrapper(SQUARE.to(dtype), 20, capacity, "cuda", graph_batch_size=3)
                poses = POSES.to("cuda", dtype)
                starts = torch.stack([SQUARE + torch.tensor([5., 0.]), SQUARE + torch.tensor([2., 0.])])
                ends = starts.roll(-1, 1)
                with patch.object(PSDFTorch, "forward", side_effect=AssertionError("unexpected fallback")):
                    wrapper.warmup()
                    graph = wrapper._cuda_graph
                    self.assertIsNotNone(graph)
                    wrapper.update_edge_clusters(list(starts), list(ends))
                    first = wrapper(poses)
                    wrapper.update_edge_clusters(starts[:1], ends[:1])
                    second = wrapper(poses)
                    self.assertEqual(wrapper(poses[0])[0].item(), 4.)
                    self.assertIs(graph, wrapper._cuda_graph)
                reference = PSDFWrapper(SQUARE.to(dtype), 2, 4, backend="torch")
                for count, actual in [(2, first), (1, second)]:
                    reference.update_edge_clusters(starts[:count], ends[:count])
                    expected = reference(POSES)
                    torch.testing.assert_close(tuple(t.cpu() for t in actual), expected)
