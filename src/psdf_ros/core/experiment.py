"""ROS-independent experiment validation, progress detection, and statistics."""

import math
import random
import statistics
from collections import defaultdict, deque


PSDF_SERVICE_PLANNERS = ("psdf", "psdf_cpu", "gjk_epa_cpu")
PLANNERS = PSDF_SERVICE_PLANNERS + ("teb", "rda")


def validate_config(config, trials_override=0):
    """Validate the effective schedule, applying an optional per-segment count.

    A zero override preserves YAML counts. Positive overrides update the loaded
    config before it is saved with the results; the source YAML is not edited.
    """
    if (isinstance(trials_override, bool) or not isinstance(trials_override, int)
            or trials_override < 0):
        raise ValueError("trials override must be a nonnegative integer (0 keeps YAML counts)")
    if config.get("frame_id") != "map":
        raise ValueError("This experiment expects aligned map and Gazebo world coordinates")
    stddev = config.setdefault("initial_pose_stddev", [0.02, 0.02, 0.05])
    if (not isinstance(stddev, (list, tuple)) or len(stddev) != 3
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) or value < 0 for value in stddev)):
        raise ValueError("initial_pose_stddev must be three finite, nonnegative numbers (x, y, yaw)")
    planners = config.get("planners", [])
    if not planners or len(set(planners)) != len(planners):
        raise ValueError("planners must be a nonempty, unique list")
    if any(planner not in PLANNERS for planner in planners):
        raise ValueError("Supported planners: " + ", ".join(PLANNERS))
    poses = config.get("poses", {})
    for name, pose in poses.items():
        if any(not math.isfinite(float(pose[key])) for key in ("x", "y", "z", "yaw")):
            raise ValueError("Nonfinite pose: " + name)
    tasks = config.get("tasks", [])
    if not tasks or len({task["name"] for task in tasks}) != len(tasks):
        raise ValueError("tasks must have unique names")
    for task in tasks:
        if task["start"] not in poses or task["goal"] not in poses:
            raise ValueError("Unknown pose in task " + task["name"])
        if task["start"] == task["goal"]:
            raise ValueError("Start and goal must differ")
        if trials_override:
            task["trials"] = trials_override
        trials = task["trials"]
        if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
            raise ValueError("trials must be a positive integer")
    limits = config["limits"]
    limits.setdefault("min_cmd_vel", 1e-5)
    limits.setdefault("goal_send_delay_sec", 1.0)
    nonnegative = {"min_cmd_vel", "goal_send_delay_sec"}
    for key, value in limits.items():
        valid = (not isinstance(value, bool) and math.isfinite(float(value))
                 and (float(value) >= 0 if key in nonnegative else float(value) > 0))
        if not valid:
            requirement = "nonnegative" if key in nonnegative else "positive"
            raise ValueError("Limit must be " + requirement + ": " + key)
    return config


def perturb_initial_pose(pose, stddev, rng=None):
    """Copy a nominal pose and add independent zero-mean Gaussian x/y/yaw noise.

    Standard deviations are in meters, meters, and radians. Leave z unchanged;
    each call samples a new pose without accumulating noise in the named poses.
    """
    rng = random if rng is None else rng
    perturbed = dict(pose)
    for axis, sigma in zip(("x", "y", "yaw"), stddev):
        perturbed[axis] += rng.gauss(0.0, sigma)
    return perturbed


def pose_close(actual, target, xy_tolerance, yaw_tolerance):
    """Compare planar poses, wrapping the heading error at +/- pi."""
    distance = math.hypot(actual[0] - target["x"], actual[1] - target["y"])
    yaw_error = math.atan2(math.sin(actual[2] - target["yaw"]),
                           math.cos(actual[2] - target["yaw"]))
    return distance <= xy_tolerance and abs(yaw_error) <= yaw_tolerance


class ProgressWindow:
    """Keep a sample at/before the window boundary so stuck detection can fire."""

    def __init__(self, window_sec, min_progress_m, min_cmd_vel=0.0):
        self.window_sec = window_sec
        self.min_progress_m = min_progress_m
        self.min_cmd_vel = min_cmd_vel
        self.samples = deque()

    def update(self, stamp, x, y, command_magnitude=None):
        """Report little movement only while a supplied command requests motion.

        Stamps are simulation seconds. Omitting the optional command preserves
        the original position-only detector; command magnitude must use the same
        units/convention as the caller's min_cmd_vel setting.
        """
        if self.samples and stamp < self.samples[-1][0]:
            self.samples.clear()
        self.samples.append((stamp, x, y))
        cutoff = stamp - self.window_sec
        while len(self.samples) > 2 and self.samples[1][0] <= cutoff:
            self.samples.popleft()
        first = self.samples[0]
        if stamp - first[0] < self.window_sec:
            return False
        if command_magnitude is not None and command_magnitude < self.min_cmd_vel:
            return False
        # A robot moving in a loop is different from one remaining stationary.
        extent = max(math.hypot(px - first[1], py - first[2])
                     for _, px, py in self.samples)
        return extent < self.min_progress_m


def describe(values):
    """Describe nonnegative seconds; p95 uses linear interpolation of sorted data.

    The percentile index is (count - 1) * 0.95, matching NumPy's default linear
    percentile. Missing samples remain None for CSV blank cells. Invalid samples
    are rejected instead of silently changing the denominator.
    """
    values = [float(value) for value in values]
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("Timing samples must be finite, nonnegative seconds")
    if not values:
        return {"count": 0, "mean": None, "stddev": None, "max": None, "p95": None}
    ordered = sorted(values)
    position = (len(ordered) - 1) * 0.95
    lower = math.floor(position)
    upper = math.ceil(position)
    p95 = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    return {"count": len(values), "mean": statistics.mean(values),
            "stddev": statistics.pstdev(values), "max": ordered[-1], "p95": p95}


def controller_metrics(durations_sec):
    """Report complete computeVelocityCommands calls in milliseconds."""
    stats = describe(durations_sec)
    return {
        "controller_sample_count": stats["count"],
        "computation_time_mean_ms": stats["mean"] * 1000 if stats["count"] else None,
        "computation_time_p95_ms": stats["p95"] * 1000 if stats["count"] else None,
    }


def _durations_by_run(results, calls):
    samples = defaultdict(list)
    if calls is None:
        return samples
    runs = {row["run_id"]: row for row in results}
    if len(runs) != len(results):
        raise ValueError("Trial run_id values must be unique")
    for sample in calls:
        row = runs.get(sample.get("run_id"))
        if row is None or sample.get("planner", row["planner"]) != row["planner"]:
            continue
        duration = float(sample["duration_sec"])
        if not math.isfinite(duration) or duration < 0:
            raise ValueError("Timing samples must be finite, nonnegative seconds")
        samples[row["run_id"]].append(duration)
    return samples


def summarize(results, solver_calls=None, controller_calls=None):
    """Aggregate navigation outcomes, controller calls and internal solver times.

    Computation time pools all complete controller calls from success and failure
    trials, including false returns. Exclude infrastructure errors. Require raw
    calls for both metrics so partial logs and old solver-only data stay blank.

    attempts/success_rate include infrastructure errors in their denominator.
    navigation_attempts/navigation_success_rate separately cover success/failure
    outcomes. Navigation durations are successful goal-to-outcome simulation
    seconds; wall durations are reported separately. Solver durations are wall
    seconds across all outcomes, including calls collected before an error.

    Exact pooled solver p95 requires the original solver_calls (run_id,
    duration_sec, optional planner). Per-trial means/stddev/max remain usable
    without raw calls, but a pooled percentile cannot be reconstructed from
    per-trial percentiles. Incomplete raw data therefore leaves p95 blank.
    """
    results = list(results)
    samples_by_run = _durations_by_run(results, solver_calls)
    controller_by_run = _durations_by_run(results, controller_calls)
    grouped = defaultdict(list)
    for result in results:
        grouped[(result["planner"], result["task"])].append(result)
    rows = []
    for (planner, task), group in sorted(grouped.items()):
        navigation_attempts = [r for r in group if r["result"] in ("success", "failure")]
        successes = [r for r in group if r["result"] == "success"]
        navigation = describe(r["navigation_time_sec"] for r in successes
                              if r.get("navigation_time_sec") not in (None, ""))
        navigation_wall = describe(r["navigation_wall_time_sec"] for r in successes
                                   if r.get("navigation_wall_time_sec") not in (None, ""))
        controller_count = sum(r.get("controller_sample_count", 0) for r in navigation_attempts)
        controller_complete = (controller_calls is not None and controller_count > 0 and all(
            len(controller_by_run[r["run_id"]]) == r.get("controller_sample_count")
            for r in navigation_attempts))
        computation = controller_metrics(
            duration for r in navigation_attempts for duration in controller_by_run[r["run_id"]]
        ) if controller_complete else controller_metrics([])
        for result in group:
            count = result["solver_sample_count"]
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError("solver_sample_count must be a nonnegative integer")
        measured = [r for r in group if r["solver_sample_count"]]
        count = sum(r["solver_sample_count"] for r in measured)
        for result in measured:
            metrics = (result.get("solver_time_mean_sec"),
                       result.get("solver_time_stddev_sec"),
                       result.get("solver_time_max_sec"))
            if any(value is None or not math.isfinite(float(value)) or float(value) < 0
                   for value in metrics):
                raise ValueError("Measured solver trials require finite timing statistics")
        mean = (sum(r["solver_sample_count"] * r["solver_time_mean_sec"]
                    for r in measured) / count) if count else None
        variance = (sum(r["solver_sample_count"] * (
            r["solver_time_stddev_sec"] ** 2 + (r["solver_time_mean_sec"] - mean) ** 2)
            for r in measured) / count) if count else None
        raw = [duration for result in group
               for duration in samples_by_run[result.get("run_id")]]
        complete = (solver_calls is not None and count > 0 and all(
            len(samples_by_run[result.get("run_id")]) == result["solver_sample_count"]
            for result in group))
        pooled = describe(raw) if complete else None
        rows.append({
            "planner": planner, "task": task, "attempts": len(group),
            "successes": len(successes),
            "failures": len(navigation_attempts) - len(successes),
            "errors": len(group) - len(navigation_attempts),
            "success_rate": len(successes) / len(group),
            "navigation_attempts": len(navigation_attempts),
            "navigation_success_rate": (len(successes) / len(navigation_attempts)
                                        if navigation_attempts else None),
            "navigation_sample_count": navigation["count"],
            "navigation_time_mean_sec": navigation["mean"],
            "navigation_time_stddev_sec": navigation["stddev"],
            "navigation_time_p95_sec": navigation["p95"],
            "navigation_time_max_sec": navigation["max"],
            "navigation_wall_time_mean_sec": navigation_wall["mean"],
            "navigation_wall_time_p95_sec": navigation_wall["p95"],
            **computation,
            "controller_timing_complete": controller_complete,
            "trials_without_solver_samples": len(group) - len(measured),
            "solver_sample_count": count,
            "solver_time_mean_sec": pooled["mean"] if pooled else mean,
            "solver_time_stddev_sec": (pooled["stddev"] if pooled
                                       else math.sqrt(variance) if count else None),
            "solver_time_max_sec": (pooled["max"] if pooled else
                                     max(r["solver_time_max_sec"] for r in measured) if count else None),
            "solver_time_p95_sec": pooled["p95"] if pooled else None,
            "solver_p95_sample_count": len(raw),
            "solver_p95_complete": complete,
        })
    return rows
