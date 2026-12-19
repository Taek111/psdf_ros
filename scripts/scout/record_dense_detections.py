#!/usr/bin/env python3
"""Record actual Scout /line_segments in a stationary, dense Gazebo scene.

Run in a sourced Noetic workspace, for example
    python3 -B scripts/scout/record_dense_detections.py --output /tmp/lines.jsonl

Only Gazebo sees the wall geometry. The recorder uses the stock Scout VLP-16,
cloud conversion and laser_line_extraction node. With 440 azimuth samples the
default 10 points per fitted line cannot yield 50 lines. The dense test lowers
only this threshold. Set --min-line-points 10 to check the original setting.
"""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
from queue import Empty, Queue
import random
import socket
import tempfile
import time
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]


def gazebo_world(path, panels, seed):
    """Replace corridor obstacles by a ring of alternating, angled wall faces."""
    tree = ET.parse(ROOT / "assets/worlds/corridor_world.world")
    world = tree.find("world")
    for model in world.findall("model"):
        if model.get("name") != "ground":
            world.remove(model)
    # Adjacent faces share vertices. Their depth variation makes the corners
    # distinguishable by the stock split threshold without occluding the apex.
    phase = random.Random(seed).uniform(0, math.tau / panels)
    vertices = []
    for i in range(panels):
        angle = phase + math.tau * i / panels
        radius = 6.4 + (0.12 if i % 2 else -0.12)
        vertices.append((radius * math.cos(angle), radius * math.sin(angle)))
    for i, ((x, y), (u, v)) in enumerate(zip(vertices, vertices[1:] + vertices[:1])):
        yaw = math.atan2(v - y, u - x)
        length = math.hypot(u - x, v - y)
        model = ET.SubElement(world, "model", name=f"panel_{i}")
        ET.SubElement(model, "static").text = "true"
        ET.SubElement(model, "pose").text = f"{(x+u)/2} {(y+v)/2} 0.75 0 0 {yaw}"
        link = ET.SubElement(model, "link", name="body")
        for tag in ("collision", "visual"):
            element = ET.SubElement(link, tag, name=tag)
            box = ET.SubElement(ET.SubElement(element, "geometry"), "box")
            ET.SubElement(box, "size").text = f"{length} 0.025 1.5"
    tree.write(path)


def launch_file(tmp, args, *, gated=True):
    scene = tmp / "dense.world"
    gazebo_world(scene, args.panels, args.seed)
    launch = ET.Element("launch")
    include = ET.SubElement(launch, "include", file=str(ROOT / "launch/scout/scout_gazebo.launch"))
    for name, value in (("world_name", scene), ("x", 0), ("y", 0), ("yaw", 0)):
        ET.SubElement(include, "arg", name=name, value=str(value))
    # Gate the input to avoid counting the extractor's 30 Hz republishes of
    # a 20 Hz scan as independent sensor frames. No range sample is changed.
    if gated:
        ET.SubElement(launch, "param", name="/line_extractor/scan_topic", value="/dense_scan")
    ET.SubElement(launch, "param", name="/line_extractor/min_line_points",
                  type="int", value=str(args.min_line_points))
    path = tmp / "dense.launch"
    ET.ElementTree(launch).write(path)
    return str(path)


def record(args, parent, on_frame=None):
    import rospy
    from laser_line_extraction.msg import LineSegmentList
    from sensor_msgs.msg import LaserScan

    rospy.init_node("record_dense_detections", disable_signals=True)
    scans, lines = Queue(), Queue()
    relay = rospy.Publisher("/dense_scan", LaserScan, queue_size=1)
    scan_sub = rospy.Subscriber("/scan", LaserScan, scans.put, queue_size=1)
    line_sub = rospy.Subscriber("/line_segments", LineSegmentList, lines.put, queue_size=1)
    deadline = time.monotonic() + args.timeout

    def receive(stream):
        while not rospy.is_shutdown() and time.monotonic() < deadline:
            parent.spin_once()
            try:
                return stream.get(timeout=0.2)
            except Empty:
                pass
        raise RuntimeError("Timed out or ROS shut down while collecting detections")

    for _ in range(20):
        receive(scans)  # allow the spawned Scout to settle
    if not (relay.get_num_connections() and scan_sub.get_num_connections() and line_sub.get_num_connections()):
        raise RuntimeError("Missing a scan, relay or extractor ROS connection")

    counts = Counter()
    accepted = 0
    previous = -1
    with args.output.open("x", encoding="utf-8") as out:
        while accepted < args.frames:
            scan = receive(scans)
            while not scans.empty():
                scan = scans.get_nowait()
            stamp = scan.header.stamp.to_nsec()
            if stamp <= previous:
                continue
            previous = stamp
            sent = rospy.Time.now()
            relay.publish(scan)
            # The extractor processes subscriptions after publishing each
            # cycle. Hold this scan across three publications before recording.
            cycles = 0
            while cycles < 3:
                msg = receive(lines)
                if msg.header.stamp > sent:
                    cycles += 1
            if msg.header.frame_id != "base_link" or scan.header.frame_id != "base_link":
                raise RuntimeError("Expected the stock base_link scan and line frames")
            detected = msg.line_segments
            count = len(detected)
            counts[count] += 1
            if count >= args.min_count:
                row = dict(frame_id=msg.header.frame_id, seq=msg.header.seq,
                           stamp_ns=msg.header.stamp.to_nsec(), scan_stamp_ns=stamp,
                           sensor_to_base=[0, 0, 0], min_line_points=args.min_line_points,
                           seed=args.seed, panels=args.panels,
                           scan_returns=sum(map(math.isfinite, scan.ranges)),
                           segments=[[*s.start, *s.end] for s in detected],
                           radius=[s.radius for s in detected], angle=[s.angle for s in detected],
                           covariance=[s.covariance for s in detected])
                out.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                if on_frame is not None:
                    on_frame(row)
                accepted += 1
            attempts = sum(counts.values())
            if attempts == 1 or attempts % 25 == 0 or accepted == args.frames:
                out.flush()
                print(f"accepted={accepted}/{args.frames} attempts={attempts} "
                      f"finite scan bins={sum(map(math.isfinite, scan.ranges))} "
                      f"line count histogram={dict(counts)}", flush=True)
            if attempts >= 25 and not accepted:
                raise RuntimeError(f"No frames with K >= {args.min_count}, observed {dict(counts)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--live", action="store_true", help="Serve the ungated /line_segments until shutdown")
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--min-count", type=int, default=50)
    parser.add_argument("--min-line-points", type=int, default=5)
    parser.add_argument("--panels", type=int, default=56)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--timeout", type=float, default=120.0, help="collection wall timeout in seconds")
    args = parser.parse_args()
    if (args.frames < 1 or args.min_count < 0 or args.panels < 4 or args.panels % 2
            or args.min_line_points < 3 or not 0 < args.timeout < math.inf):
        parser.error("Expected positive frames and timeout, an even panel count >= 4 and >= 3 points per line")
    if args.output:
        args.output = args.output.resolve()
        if args.output.exists():
            parser.error(f"Refusing to overwrite {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    with dense_launch(args.panels, args.seed, args.min_line_points, gated=not args.live) as parent:
        if args.live:
            parent.spin()
        else:
            record(args, parent)


@contextmanager
def dense_launch(panels=56, seed=20261219, min_line_points=5, *, gated=False):
    """Run Scout with a private master. Live consumers can subscribe inside this context."""
    os.environ["ROS_IP"] = "127.0.0.1"
    os.environ.pop("ROS_HOSTNAME", None)
    with socket.socket() as ros, socket.socket() as gazebo:
        ros.bind(("127.0.0.1", 0))
        gazebo.bind(("127.0.0.1", 0))
        port = ros.getsockname()[1]
        os.environ["ROS_MASTER_URI"] = f"http://127.0.0.1:{port}"
        os.environ["GAZEBO_MASTER_URI"] = f"http://127.0.0.1:{gazebo.getsockname()[1]}"

    import roslaunch
    with tempfile.TemporaryDirectory(prefix="dense_scout_") as tmp:
        args = argparse.Namespace(panels=panels, seed=seed, min_line_points=min_line_points)
        launch = launch_file(Path(tmp), args, gated=gated)
        run_id = roslaunch.rlutil.get_or_generate_uuid(None, False)
        roslaunch.configure_logging(run_id)
        parent = roslaunch.parent.ROSLaunchParent(run_id, [launch], port=port)
        try:
            parent.start(auto_terminate=False)
            print(f"ROS_MASTER_URI={os.environ['ROS_MASTER_URI']} "
                  f"GAZEBO_MASTER_URI={os.environ['GAZEBO_MASTER_URI']} "
                  f"panels={panels} seed={seed} min_line_points={min_line_points} gated={gated}", flush=True)
            yield parent
        finally:
            parent.shutdown()


if __name__ == "__main__":
    main()
