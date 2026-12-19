"""Own one headless Gazebo launch and stop it when its Scout runner finishes."""

import argparse
import json
import os
from pathlib import Path
import socket
import time

import roslaunch
import yaml

from psdf_ros.core.experiment import PSDF_SERVICE_PLANNERS


class LaunchListener(roslaunch.pmon.ProcessListener):
    stopped = None

    def process_died(self, process_name, exit_code):
        # The model spawner and per-trial controllers are expected to exit.
        name = process_name.rsplit("-", 1)[0].lstrip("/")
        if name in {"gazebo", "experiment_runner", "master"}:
            self.stopped = f"{name} exited early (status {exit_code})"


def wait_for_results(parent, listener, batch, expected_attempts):
    # The existing experiment_runner stays in rospy.spin() after either outcome.
    # Read only this invocation's events, ignoring any line still being written.
    while True:
        parent.spin_once()
        if (batch / "cancel").exists():
            raise SystemExit("Scout cancelled")
        if listener.stopped:
            raise SystemExit(listener.stopped)
        events = next(batch.glob("*/events.jsonl"), None)
        if events:
            lines = events.read_bytes().split(b"\n")
            if len(lines) > 1:
                event = json.loads(lines[-2])
                if event["event"] == "experiment_aborted":
                    raise SystemExit(event["reason"])
                if event["event"] == "experiment_complete":
                    if event["attempts"] != expected_attempts:
                        raise SystemExit(f"Expected {expected_attempts} Scout trials, got {event['attempts']}")
                    return events.parent / "summary.csv"
        time.sleep(1)


def main(batch, trials, compare_cpu=False, config_dir=None):
    root = Path(__file__).resolve().parents[2]
    config_dir = config_dir.resolve() if config_dir else root / "config/scout"
    config = yaml.safe_load((config_dir / "experiment_tasks.yaml").read_text())
    segments = [(t["start"], t["goal"]) for t in config["tasks"]]
    if segments != [("A", "B"), ("B", "C"), ("C", "D")]:
        raise SystemExit("Expected Scout segments A→B, B→C, C→D")
    if not compare_cpu and config["planners"] != ["psdf"]:
        raise SystemExit("The default Scout batch expects planners: [psdf]")
    if trials == 20 and any(t["trials"] != 20 for t in config["tasks"]):
        raise SystemExit("The full Scout batch expects 20 trials per segment in the YAML")
    navigation_args = ["autorun:=true", "use_rviz:=false", f"trials:={trials}", f"output_dir:={batch}",
                       f"config_dir:={config_dir}"]
    expected_attempts = len(segments) * trials
    if compare_cpu:
        params = yaml.safe_load((config_dir / "psdf_local_planner.yaml").read_text())
        if params.get("psdf_backend", "auto") not in ("auto", "cuda", "torch"):
            raise SystemExit("Set psdf_backend to auto, cuda or torch for the reference PSDF run")
        navigation_args.append("planners:=" + json.dumps(PSDF_SERVICE_PLANNERS))
        expected_attempts *= len(PSDF_SERVICE_PLANNERS)
    if not batch.is_dir() or any(batch.glob("*/events.jsonl")) or (batch / "cancel").exists():
        raise SystemExit("Expected a fresh shared Scout batch directory")

    # The container uses host networking. Keep this launch off any live ROS graph.
    with socket.socket() as ros, socket.socket() as gazebo:
        ros.bind(("127.0.0.1", 0))
        gazebo.bind(("127.0.0.1", 0))
        port = ros.getsockname()[1]
        os.environ["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
        os.environ["GAZEBO_MASTER_URI"] = f"http://127.0.0.1:{gazebo.getsockname()[1]}"

    launch_dir = root / "launch/scout"
    files = [
        (str(launch_dir / "scout_gazebo.launch"), []),
        (str(launch_dir / "experiment_navigation.launch"), navigation_args),
    ]
    run_id = roslaunch.rlutil.get_or_generate_uuid(None, False)
    roslaunch.configure_logging(run_id)
    listener = LaunchListener()
    parent = roslaunch.parent.ROSLaunchParent(run_id, files, port=port, process_listeners=[listener])
    try:
        parent.start(auto_terminate=False)
        summary = wait_for_results(parent, listener, batch, expected_attempts)
    finally:
        parent.shutdown()
    if not summary.is_file() or (batch / "cancel").exists():
        raise SystemExit("Missing Scout summary or cancelled batch")
    (batch / "scout.complete").write_text(str(summary.relative_to(batch)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--trials", type=int, choices=range(1, 21), default=20)
    parser.add_argument("--config-dir", type=Path, help="Use an isolated copy of the Scout configuration")
    parser.add_argument("--compare-cpu", action="store_true",
                        help="Run PSDF, native CPU PSDF and CPU GJK/EPA on each segment")
    args = parser.parse_args()
    main(args.batch, args.trials, args.compare_cpu, args.config_dir)
