#!/usr/bin/env bash
# One real trial per Scout segment and per Maze/controller pair (3 + 4).
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$root/run_scout_then_maze.sh" --test "$@"
