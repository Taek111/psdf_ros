#!/usr/bin/env bash
# Run once from Ubuntu. The container and the host share the Scout output directory.
set -euo pipefail
if (( $# == 0 )); then
    trials=20
    prefix=scout_maze
elif (( $# == 1 )) && [[ $1 == --test ]]; then
    trials=1
    prefix=scout_maze_test
else
    echo "Usage: $0 [--test]" >&2
    exit 2
fi

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
container=ros-noetic
package=/home/dev/catkin_ws/src/psdf_ros
mpc="${PSDF_MPC_DIR:-$HOME/projects/psdf_mpc}"
maze_script="$mpc/run_obca_dcbf.sh"
[[ -r "$maze_script" ]] || { echo "Missing $maze_script" >&2; exit 1; }

mkdir -p "$root/experiments"
exec 9<"$root/experiments"
flock -n 9 || { echo "Another Scout and Maze batch is running." >&2; exit 1; }
if [[ $(docker inspect -f '{{.State.Running}}' "$container") != true ]]; then
    docker start "$container"
fi

batch=$(mktemp -d "$root/experiments/${prefix}_$(date +%Y%m%d_%H%M%S)_XXXXXX")
id=${batch##*/}
maze_out="$mpc/benchmark_runs/$id"
echo "[1/2] Docker Scout PSDF, 3 x $trials trials"
echo "Scout output: $batch"
echo "Maze output:  $maze_out"

# Ctrl+C can detach docker exec without signalling the process inside Docker.
# The supervisor also watches this run's cancellation file and shuts down its launch.
trap 'touch "$batch/cancel"; echo "Cancelling Scout. Maze will not start." >&2; exit 130' INT TERM HUP
docker exec "$container" bash -ec '
    package=$1
    id=$2
    trials=$3
    shift 3
    source /opt/ros/noetic/setup.bash
    source /home/dev/.venvs/psdf/bin/activate
    source /home/dev/catkin_ws/devel/setup.bash
    export ACADOS_SOURCE_DIR=/home/dev/psdf-deps/acados
    export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:${LD_LIBRARY_PATH:-}"
    exec python3 -Bu "$package/scripts/scout/run_scout_batch.py" "$package/experiments/$id" --trials "$trials"
' bash "$package" "$id" "$trials" > >(tee "$batch/scout.log") 2>&1 &
scout_pid=$!
wait "$scout_pid" || { echo "Scout stopped. See $batch/scout.log" >&2; exit 1; }
trap - INT TERM HUP
[[ ! -e "$batch/cancel" && -f "$batch/scout.complete" ]] || exit 1

echo "[2/2] Ubuntu OBCA and DCBF, 2 maps x 2 controllers x $trials trials"
bash "$maze_script" "$maze_out" "$trials"
echo "Scout summary: $batch/$(cat "$batch/scout.complete")"
echo "Maze comparison: $maze_out/comparison.csv"
