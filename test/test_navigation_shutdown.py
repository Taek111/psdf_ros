"""Trial teardown checks with real runner code and simulated ROS boundaries."""

import ast
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace as Namespace


SOURCE = Path(__file__).resolve().parents[1] / "scripts/scout/experiment_runner.py"


class NavigationShutdownTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.old_uri = "http://localhost:12345/"
        self.current_uri = self.old_uri
        self.exited = False
        self.exit_on_shutdown = True
        self.stopping = False
        self.lookups = 0
        self.popen = Namespace(poll=lambda: 0 if self.exited else None)
        self.process = Namespace(name="rda_mpc_service-1", popen=self.popen)
        self.child = Namespace(
            pm=Namespace(plock=threading.Lock(), procs=[self.process]),
            shutdown=self.shutdown)

        def api_uri(master, name, skip_cache):
            self.assertTrue(skip_cache)
            self.assertEqual(name, "/rda_mpc_service")
            self.lookups += 1
            return self.old_uri if self.lookups == 1 else self.current_uri

        namespace = dict(
            rosgraph=Namespace(Master=lambda _: "master"),
            rosnode=Namespace(
                get_api_uri=api_uri,
                cleanup_master_blacklist=lambda master, names: self.events.append(("clean", names))),
            rospy=Namespace(is_shutdown=lambda: self.stopping,
                            get_name=lambda: "/experiment_runner", logwarn=lambda *args: None),
            Twist=lambda: "zero")
        tree = ast.parse(SOURCE.read_text())
        cls_node = next(node for node in tree.body
                        if isinstance(node, ast.ClassDef) and node.name == "ExperimentRunner")
        exec(compile(ast.Module(body=[cls_node], type_ignores=[]), str(SOURCE), "exec"), namespace)
        cls = namespace["ExperimentRunner"]
        self.node = cls.__new__(cls)
        self.node.child = self.child
        self.node.client = None
        self.node.close_gate = lambda: self.events.append("close_gate")
        self.node.velocity_pub = Namespace(publish=self.events.append)
        self.node.wait_until = self.wait_until

    def shutdown(self):
        self.events.append("shutdown")
        self.process.popen = None  # roslaunch clears this, even after SIGKILL.
        self.exited = self.exit_on_shutdown

    def wait_until(self, predicate, timeout, description):
        self.assertEqual(timeout, 5.0)
        if not predicate():
            raise RuntimeError("controller still alive")

    def test_dead_owned_process_with_stale_registration_does_not_block_next_trial(self):
        self.node.stop_navigation()
        self.assertEqual(self.events, ["close_gate", "shutdown",
                                      ("clean", ["/rda_mpc_service"]), "zero"])
        self.assertIsNone(self.node.child)
        self.assertIsNone(self.node.client)

    def test_clean_exit_needs_no_master_cleanup(self):
        self.current_uri = None
        self.node.stop_navigation()
        self.assertEqual(self.events, ["close_gate", "shutdown", "zero"])

    def test_still_running_process_aborts_without_removing_registration(self):
        self.exit_on_shutdown = False
        with self.assertRaisesRegex(RuntimeError, "still alive"):
            self.node.stop_navigation()
        self.assertEqual(self.events, ["close_gate", "shutdown", "zero"])

    def test_replacement_node_is_not_unregistered(self):
        self.current_uri = "http://localhost:54321/"
        with self.assertRaisesRegex(RuntimeError, "replaced"):
            self.node.stop_navigation()
        self.assertEqual(self.events, ["close_gate", "shutdown", "zero"])

    def test_shutdown_does_not_depend_on_master_during_global_ros_exit(self):
        self.stopping = True
        self.node.stop_navigation()
        self.assertEqual(self.lookups, 0)
        self.assertEqual(self.events, ["close_gate", "shutdown", "zero"])

    def test_master_lookup_failure_still_stops_controllers_and_publishes_zero(self):
        def failed_lookup(*args, **kwargs):
            raise RuntimeError("master unavailable")
        self.node.shutdown_child.__globals__["rosnode"].get_api_uri = failed_lookup
        with self.assertRaisesRegex(RuntimeError, "master unavailable"):
            self.node.stop_navigation()
        self.assertTrue(self.exited)
        self.assertEqual(self.events, ["close_gate", "shutdown", "zero"])


if __name__ == "__main__":
    unittest.main()
