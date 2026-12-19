#!/usr/bin/env python3
"""Build isolated FP32 CPU queries returning (distances, gradients, loop_ns)."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
CPU = ROOT / "src/cpu"


def instrument(name):
    source = (CPU / name).read_text()
    if name == "psdf_cpu.cpp":
        loop = "        for (py::ssize_t k=0; k<q.shape(0); ++k) {"
        end = "        return py::make_tuple(distances,gradients);"
    else:
        loop = "        for (py::ssize_t i = 0; i < q.shape(0); ++i) {"
        end = ("        if (witnesses) return py::make_tuple(distances, gradients, *witnesses);\n"
               "        return py::make_tuple(distances, gradients);")
    if source.count(loop) != 1 or source.count(end) != 1 or source.index(loop) > source.index(end):
        raise RuntimeError(f"Review {name} query loop before instrumenting it")
    start = "        const auto started = std::chrono::steady_clock::now();\n"
    finish = """        const auto elapsed_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count();
        return py::make_tuple(distances, gradients, elapsed_ns);"""
    return "#include <chrono>\n" + source.replace(loop, start + loop).replace(end, finish)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", type=Path, help="Dedicated directory outside the source tree")
    parser.add_argument("--muli", type=Path, default=ROOT.parents[1] / "build/psdf_ros/cpu/_deps/muli-src")
    args = parser.parse_args()
    scratch = args.scratch.resolve()
    if ROOT == scratch or ROOT in scratch.parents or scratch in ROOT.parents:
        parser.error("Select a separate scratch directory outside the source tree")
    if not (args.muli / "include/muli/collision.h").is_file():
        parser.error("Specify an existing cached Muli source tree using --muli")
    src, build, output = (scratch / name for name in ("src", "build", "output"))
    src.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(CPU / "CMakeLists.txt", src / "CMakeLists.txt")
    shutil.copyfile(CPU / "mpc_io.hpp", src / "mpc_io.hpp")
    for name in ("psdf_cpu.cpp", "gjk_muli.cpp"):
        (src / name).write_text(instrument(name))
    subprocess.run(["cmake", "-S", str(src), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
                    "-DCMAKE_CXX_COMPILER=/usr/bin/g++-10", f"-DPython3_EXECUTABLE={sys.executable}",
                    f"-DFETCHCONTENT_SOURCE_DIR_MULI={args.muli.resolve()}",
                    f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={output}"], check=True)
    subprocess.run(["cmake", "--build", str(build), "--parallel", "2"], check=True)
    print(f"Profiling modules built in {output}")


if __name__ == "__main__":
    main()
