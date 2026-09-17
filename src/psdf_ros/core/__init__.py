"""Core PSDF-ROS modules shared across nodes."""

from importlib import import_module

# Experiment orchestration and statistics do not require Torch/Acados. Preserve
# the public exports while loading those optional heavy dependencies on demand.
_MODULES = {
    "PSDF": "psdf",
    "PSDFWrapper": "psdf_wrapper",
    "PSDFOptimizer": "psdf_optimizer",
    "PSDFOptimizerConfig": "psdf_optimizer",
    "line_segments_to_edgeclusters": "obstacle_detector",
}


def __getattr__(name):
    if name not in _MODULES:
        raise AttributeError(name)
    value = getattr(import_module("psdf_ros.core." + _MODULES[name]), name)
    globals()[name] = value
    return value

__all__ = [
    "PSDF",
    "PSDFWrapper",
    "PSDFOptimizer",
    "PSDFOptimizerConfig",
    "line_segments_to_edgeclusters",
]
