# ROS Noetic에서 CPU MPC 비교하기

세 플래너는 `psdf_ros/PSDFLocalPlanner`와 `/psdf_mpc` 서비스를 사용한다. 같은 로봇 형상, 참조 경로 생성 방식, acados SQP-RTI 문제, 예측 구간, 비용, 입력 제한, warm start, trust region과 안전거리 보정을 공유한다. 달라지는 부분은 각 예측 자세에서 부호 거리와 기울기를 계산하는 모델이다.

| Scout의 `planner` | 노드의 `~psdf_backend` | 거리 계산 |
| --- | --- | --- |
| `psdf` | 설정 파일의 값, 기본 `auto` | 지원되는 GPU에서 C++ CUDA Graph와 mapped pinned memory를 사용한다. |
| `psdf_cpu` | `psdf_cpu` | C++ PSDF, 단일 스레드 FP32 |
| `gjk_epa_cpu` | `gjk_epa_cpu` | Muli GJK/EPA, 단일 스레드 FP32 |

두 CPU 옵션은 `device` 설정에 관계없이 CPU에서 실행한다. 필요한 모듈이 없으면 노드 시작 시 오류를 낸다. 기존 `device: cpu`와 `psdf_backend: torch` 조합도 계속 사용할 수 있다. GPU 비교를 강제하려면 Scout의 `psdf_local_planner.yaml`에서 `psdf_backend: cuda`로 설정한다.

[CPU 입력 처리 개선 전후 측정과 재현 방법](experiments/scout_k50_20261219/cpu_fairness/README.md)에서 검출 갱신, 거리·기울기 질의 및 solve 시간을 구분해 비교한다. 이전 빌드를 사용해 왔다면 새 C++ 바인딩을 사용할 수 있도록 아래 CPU 모듈 빌드를 다시 실행한다.

## 빌드

저장소에서 사용하는 `ros-noetic` 컨테이너의 셸에서 아래 명령을 실행한다. 기본 워크스페이스와 acados가 이미 빌드되어 있다고 가정한다.

```bash
source /opt/ros/noetic/setup.bash
source /home/dev/.venvs/psdf/bin/activate
cd /home/dev/catkin_ws
export ACADOS_SOURCE_DIR=/home/dev/psdf-deps/acados
export LD_LIBRARY_PATH="$ACADOS_SOURCE_DIR/lib:${LD_LIBRARY_PATH:-}"

catkin_make psdf_cpu_backends -DPSDF_CPU_CXX=/usr/bin/g++-10
source devel/setup.bash
pkg=$(rospack find psdf_ros)
python3 -B -m unittest discover -s "$pkg/test" -v
```

CPU 모듈은 별도 빌드 대상이다. CMake 3.19 이상, C++20 컴파일러, catkin에서 사용하는 Python의 개발 헤더와 PyTorch에 포함된 pybind11 헤더가 필요하다. 처음 빌드할 때 [Muli 9b4d419](https://github.com/Sopiro/Muli/tree/9b4d4193646c69c03c73a8b4d08999556e31d0de)를 내려받아 SHA-256을 확인한다. 오프라인에서는 빌드 명령에 `-DPSDF_MULI_SOURCE_DIR=/path/to/Muli`를 추가해 같은 버전의 압축을 푼 디렉터리를 지정한다. 빌드 결과는 catkin devel 공간에 생성되며 실행 시 참고 프로젝트가 필요 없다.

## 실행

Scout 시뮬레이터가 실행 중이면 다음 중 한 명령으로 내비게이션을 시작한다.

```bash
roslaunch psdf_ros experiment_navigation.launch planner:=psdf_cpu
roslaunch psdf_ros experiment_navigation.launch planner:=gjk_epa_cpu
```

CARLA에서는 `roslaunch psdf_ros carla_navigation.launch psdf_backend:=gjk_epa_cpu`와 같이 선택한다. Python에서는 `PSDFOptimizerConfig.psdf_backend`를 설정한 뒤 기존 `PSDFOptimizer.setup()`과 `solve()`를 사용한다.

### Scout 세 플래너 일괄 비교

아래 명령은 독립된 ROS 및 Gazebo master를 시작한다. 각 플래너로 A→B, B→C, C→D를 한 번씩 주행하고 총 9회 시도 후 종료한다. 구간별 20회 실험은 `--trials 20`으로 실행한다.

```bash
batch=$(mktemp -d "$pkg/experiments/scout_cpu_XXXXXX")
python3 -Bu "$pkg/scripts/scout/run_scout_batch.py" "$batch" --compare-cpu --trials 1
cat "$batch/$(cat "$batch/scout.complete")"
```

이미 실행 중인 Scout 시뮬레이터에서 두 CPU 모델만 자동 비교할 수도 있다.

```bash
roslaunch psdf_ros experiment_navigation.launch autorun:=true use_rviz:=false \
  'planners:=[psdf_cpu, gjk_epa_cpu]' trials:=1
```

`summary.csv`의 `computation_time_mean_ms`와 `computation_time_p95_ms`는 전체 `computeVelocityCommands` 호출 시간이다. `solver_time_mean_sec`와 `solver_time_p95_sec`는 거리 선형화를 포함한 `PSDFOptimizer.solve` 호출 시간이다. 개별 실패와 초기 자세는 `trials.csv`, 호출별 기록은 `solver_calls.csv`와 `controller_calls.csv`에서 확인한다. `solver_calls.csv`의 `active_clusters`는 해당 solve에서 실제로 사용한 장애물 클러스터 개수다. 각 시도의 초기 자세에는 가우시안 오차가 추가된다. `experiment_tasks.yaml`에 `initial_pose_seed: 20261219`를 지정하면 같은 구간과 반복 번호의 초기 오차를 모든 플래너에서 동일하게 적용할 수 있다.

### Scout에서 검출된 장애물로 성능 측정하기

Scout의 세 MPC 플래너는 최대 50개 클러스터를 사용한다. 실제 수는 매 스캔에서 검출된 선분 수에 따라 달라진다. 시작할 때 빈 버퍼와 CUDA Graph를 준비하고 센서 입력이 도착하면 좌표와 마스크를 갱신한다. CARLA의 설정은 60개다.

- `batch_solver_updates: true`는 모든 MPC 백엔드에서 참조와 상태 제약을 하나의 acados 호출로 설정한다.
- GPU MPC는 고정된 예측 구간의 자세 입력과 거리·기울기 출력에 mapped pinned memory를 사용한다. C++에서 자세 변환과 검증, CUDA Graph 시작과 완료 확인, acados에 넘길 독립적인 결과 생성을 처리한다. 같은 크기의 장애물 다각형은 매 검출 프레임에서 양 끝점 배열을 모아 두 번에 전송한다.
- Scout와 CARLA의 기본 `psdf_backend: auto` 설정에서 지원되는 CUDA 장치와 사각형 로봇 형상을 사용하면 이 경로가 자동으로 선택된다. ROS 초기화 로그에서 `mapped_cuda_graph=True`로 확인할 수 있다. 처음 초기화할 때 CUDA 확장을 빌드한다.
- GPU 커널은 FP32와 FP64 및 다각형당 최대 16개 변을 지원한다. `auto`는 CUDA가 없는 환경이나 지원 범위를 벗어나는 입력에서 일반 텐서 연산을 사용한다. GPU 실험에서 CUDA 확장 로딩 실패를 바로 확인하려면 `psdf_backend: cuda`로 지정한다.

[Gazebo 주행, 실시간 검출 시험, 같은 스캔 재생 실험의 결과와 재현 명령](experiments/scout_k50_20261219/README.md)을 참고한다.

## 수치 및 입력 규약

- `psdf_mpc` 커밋 `823f1bed9703`의 `benchmarks/psdf_cpu/query.cpp`와 `benchmarks/gjk_muli/query.cpp`를 사용한다. Muli의 MIT 라이선스는 `src/cpu/MULI_LICENSE.txt`에 있다.
- 하나의 클러스터는 꼭짓점이 순서대로 이어진 닫힌 볼록 다각형이다. Scout와 CARLA의 직사각형에는 `max_edges_per_cluster`가 4 이상이어야 한다. 회전 방향은 자동 변환한다. GJK/EPA는 연속된 세 꼭짓점이 일직선에 놓이지 않는 엄격한 볼록 다각형을 요구한다. 잘못된 경계가 입력되면 다음 유효한 갱신까지 풀이를 실패 처리하며, 빈 목록은 장애물을 모두 지운다.
- 장애물 갱신 시 C++ 장면을 만들고 매 제어 주기마다 전체 `N+1` 자세를 한 번에 계산한다. 분리 시 거리는 양수, 침투 시 음수다. 기울기 순서는 월드 좌표계의 x, y, yaw다.
- 원본과 동일하게 PSDF는 FP32 질의 자세를, GJK/EPA는 원래의 FP64 기준 자세를 선형화 파라미터에 넣는다. 최단 거리가 같은 장애물이 여럿이면 PSDF는 기울기를 평균하며 GJK/EPA는 첫 장애물을 선택한다.
