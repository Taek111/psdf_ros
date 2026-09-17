# Scout 구간별 반복 실험

`launch/scout/scout_experiment_autorun.launch`가 Gazebo, 지도, AMCL, 실험 실행기를 시작합니다.
`launch/experiment_autorun.launch`도 같은 launch로 인자를 전달하는 진입점입니다.
`config/scout/experiment_tasks.yaml`의 기본 일정은 PSDF → TEB → RDA 순서로
A→B, B→C, C→D를 각각 **100회 시도**, 총 **900회**입니다. 실패도 100회에 포함합니다.
각 시도 전에 지정 시작 좌표의 x·y·yaw에 평균 0, 표준편차 **(0.02 m, 0.02 m, 0.05 rad)**인
독립 Gaussian perturbation을 새로 더해 재배치합니다. Gazebo와 AMCL initial pose에
동일한 샘플을 적용하며 z와 goal 좌표는 유지합니다. 노이즈는 이전 trial에 누적되지 않습니다.
기존 AMCL의 localization 및 센서 모델은 유지합니다. Gazebo 시계는 리셋하지 않습니다.

좌표와 실패 조건은 `references/psdf_thesis-main`의 실험을 참고했습니다.

| Pose | x (m) | y (m) | yaw (rad) |
|---|---:|---:|---:|
| A | 1.890 | -0.0459 | -0.2 |
| B | 9.2848 | -1.1449 | 0.0 |
| C | 14.8377 | -0.333 | 0.0 |
| D | 27.436 | -0.150 | 0.0 |

각 trial은 이전 controller 종료 확인 → 0 속도 → Gazebo 일시 정지 중 위치·속도 초기화와
적용 확인 → 물리 재개 → 새 odom 및 위치추정 확인 → 새 controller와 센서·계측 연결 확인
→ 1초 대기 → goal 전송 순서입니다. 참고본처럼 기본 초기화는 `set_model_state`를 사용해
Gazebo drive/sensor plugin을 유지합니다. 반복적인 모델 삭제·재생성은 하지 않습니다.
정착 대기 기본값은 2초이며, goal 전송 전 1초와 합쳐 설정상 대기는 약 3초입니다.
controller·센서·위치추정 준비에 걸리는 시간은 별도로 더해질 수 있습니다.
응답 대기는 simulation clock이 아닌 wall clock으로 제한합니다.
처음부터 Gazebo가 정지된 상태이면 초기화 오류로 기록하므로 시작 전에 재생 상태여야 합니다.

## 빌드와 실행

ROS Noetic과 기존 PSDF/TEB/RDA 의존성이 있는 환경에서 실행합니다.
RDA에는 현재 워크스페이스의 **로컬 수정판** `rda_ros/src/rda_core.py`와
`RDA_planner`, `gctl` 등이 필요합니다. 서비스는 이 로컬 버전의 경로 보간과
지연 MPC 생성을 사용하며, GitHub 원본 버전과의 호환성을 가정하지 않습니다.
현재 워크스페이스의 TEB 소스에도 timing publisher를 추가했으므로 **TEB도 재빌드**해야 합니다.
다른 워크스페이스로 옮길 때는 `patches/teb_solver_timing.patch`를 해당 TEB 소스에
한 번 적용합니다. 현재 워크스페이스에는 이미 적용되어 있습니다.

```bash
cd ~/noetic_ws
catkin_make --pkg psdf_ros teb_local_planner
source devel/setup.bash
roslaunch psdf_ros scout_experiment_autorun.launch use_rviz:=false
```

기존 `test_psdf.launch`, `test_teb.launch`, `test_rda.launch`, `rda_scout.launch`는 함께 실행하지 않습니다.
실행기가 매 회차 `experiment_navigation.launch`를 시작하고 종료합니다. 세 플래너 모두
같은 move_base/Navfn, 10 Hz 제어, 지도, AMCL, costmap, 도착 기준을 사용합니다.
각 회차 새 프로세스로 시작하므로 solver warm start, 경로 진행 상태, costmap이 남지 않습니다.
초기화와 프로세스 시작·종료 시간은 주행시간에 포함하지 않습니다.

Gazebo와 선분 추출기만 이미 실행 중이라면 `launch_gazebo:=false`를 사용합니다.
autorun은 `odom_to_tf.py`로 `odom → base_link`를 발행합니다. 이 노드는 회차 사이에도
유지되며, AMCL이 `map → odom`을 담당합니다. 다른 노드가 이미 odometry TF를
발행한다면 `publish_odom_tf:=false`로 중복 발행을 피합니다. odometry 입력은
`odom_topic:=/odom`으로 지정할 수 있습니다.
수동 test launch들과 같은 Gazebo ground-truth 위치를 사용하려면 `use_amcl:=false`를
지정합니다. 이 경우 `map → odom`은 identity TF이고 도착 판정도 odom을 사용합니다.
세 controller와 모든 trial에 같은 localization 모드를 적용합니다.
실험을 준비한 뒤 수동으로 시작하려면:

```bash
roslaunch psdf_ros experiment_autorun.launch autostart:=false
rosservice call /experiment_runner/start "{}"
```

시행 횟수는 launch의 `trials` 인자로 모든 controller·구간에 동일하게 지정할 수 있습니다.
예를 들어 `trials:=10`이면 세 controller × 세 구간 × 10회 = 총 90 trial입니다.

```bash
roslaunch psdf_ros experiment_autorun.launch trials:=10
```

`trials`를 생략하거나 `trials:=0`이면 YAML의 구간별 횟수를 사용합니다.
`scout_experiment_autorun.launch`에서도 같은 인자를 지원합니다. 덮어쓴 실제 횟수는
결과 폴더의 `experiment.yaml`에 저장되며, 원본 YAML은 변경하지 않습니다.
초기 자세 노이즈의 표준편차는 두 launch의 `initial_pose_stddev` 인자로 변경할 수 있습니다.
예를 들어 `initial_pose_stddev:="[0.0, 0.0, 0.0]"`이면 노이즈를 끕니다.
적용한 표준편차는 `experiment.yaml`에, 각 trial에서 샘플링한 초기 자세는
`trials.csv`와 `events.jsonl`의 `initial_pose_x`, `initial_pose_y`, `initial_pose_yaw`에
각각 m, m, rad 단위로 기록합니다.
실험 구간·플래너·타임아웃 및 구간마다 다른 시행 횟수는 YAML에서 변경합니다.
별도 설정을 지정할 수도 있습니다.

```bash
roslaunch psdf_ros experiment_autorun.launch \
  experiment_config:=/absolute/path/experiment_tasks.yaml \
  output_dir:=/absolute/path/results
```

세 controller × 세 구간을 한 번씩 확인하는 9-trial 설정도 제공합니다.

```bash
roslaunch psdf_ros scout_experiment_autorun.launch \
  experiment_config:=$(rospack find psdf_ros)/config/scout/experiment_smoke.yaml \
  launch_gazebo:=false use_rviz:=false
```

## 측정 정의

| 항목 | 정의 |
|---|---|
| Success rate | 성공 수 / 기록한 전체 trial 수. 초기화·실행환경 오류도 포함. 아직 시작하지 않은 일정은 포함하지 않음 |
| Navigation success rate | 초기화·실행환경 오류를 제외한 성공 수 / 성공·주행 실패 수. `navigation_success_rate`로 별도 제공 |
| Navigation time | goal 전송부터 move_base 성공 또는 공통 XY 도착 반경 진입, 혹은 실패 판정까지의 **ROS simulation time** |
| Summary navigation time | **성공한 시도만**의 평균·표준편차·p95. 실패 시도의 시간도 `trials.csv`에는 저장 |
| Solver computation time | 아래 solver API 한 번 호출의 **wall time**. 실패한 호출도 포함. ROS 통신·시각화·기록 시간을 제외 |
| Summary solver time | 오류 종료 trial까지 포함한 모든 측정 호출의 평균·표준편차·p95·최대값. trial별 평균/p95를 단순 평균하지 않음 |

모든 시간 열의 단위는 초(`_sec`)입니다. p95는 정렬한 원시 샘플의 `(N-1)×0.95` 위치를
선형 보간합니다. 매 trial의 `success`는 1 또는 0이며 success rate는 `summary.csv`에서
controller·구간별로 집계합니다. 샘플이 없으면 시간 셀은 공란입니다.
종료 시 즉시 명령을 차단하고 0.1초 동안 늦게 도착한 계측 메시지를 받습니다. 발행 시각이
goal 전송~종료 구간인 샘플만 포함하며, 수신 대기 시간은 navigation time에서 제외합니다.

계측 경계는 PSDF `PSDFOptimizer.solve`, TEB `PlannerInterface::plan`,
RDA `MPC.control`입니다. 각 API 내부의 문제 구성·선형화·최적화 작업을 포함하며
순수 QP 커널 실행시간만을 의미하지 않습니다. `solver_calls.csv`의 `scope`에 경계를 남깁니다.
TEB의 시간은 `plan` 호출만 측정하지만 `solver_success`는 그 뒤 trajectory feasibility와
속도 추출까지 완료한 제어 결과로 기록합니다. Homotopy `plan()`의 반환값만으로 성공을
판정하면 실행 불가능한 경로를 성공으로 기록할 수 있기 때문입니다.
이 변경을 사용하려면 TEB를 다시 빌드해야 합니다. 예전 계측 바이너리를 사용하면
`trials.csv`의 `detail`에 재빌드 안내를 남기고 중단합니다.
RDA 호출의 `solver_success`는 유한한 2×1 명령과 마지막 상태·제어 최적화 문제
(`prob_su`)의 `optimal` 또는 `optimal_inaccurate` 상태를 요구합니다. 라이브러리가
infeasible 상태에서 이전 제어값을 반환하더라도 서비스는 실패와 0 속도를 반환합니다.
외부 기하 충돌 검사, 예측 궤적 후검사 또는 별도 residual 기준으로 명령을 거부하지
않습니다. 이 상태는 ADMM 전체의 수렴이나 충돌 부재를 보증하지 않으며, 주행 성공
여부는 세 방법 모두 같은 위치·방향 기준으로 별도 판정합니다.

공통 도착 기준은 goal 중심 **반경 0.40 m 이내**이며 yaw는 무시합니다.
`limits.goal_xy_tolerance`는 면적이나 거리 제곱이 아닌 거리(m)입니다. 회차당 제한은
시뮬레이션 **100초**, 정체 조건은 최근 **10초**의 이동 범위 **0.05 m 미만**이면서
명령 크기가 **0.00001 이상**, 목표 XY 범위 밖인 경우입니다. 명령 크기는
`max(abs(vx), abs(vy), abs(wz))`로 참고본의 판정 방식을 따릅니다. 목표 위치에서
yaw 정렬은 trial 성공 조건에 포함하지 않습니다. 공통 XY 도착 반경 안에 들어오면
다음 감시 주기(약 0.05초)에서 성공 처리하고 명령을 차단한 뒤 CSV 저장·다음 trial
초기화로 진행합니다. `goal_yaw_tolerance`는 controller에 전달하는 설정으로만 남으며
autorun의 XY 도착 판정을 제한하지 않습니다. 초기화 시의 자세 검증은 계속 적용합니다.
solver 연속 실패 **20회**도 주행 실패로 판정합니다. 별도의 **600초 wall watchdog**은
정지한 시뮬레이션 등 실행환경 문제를 감지합니다.

시작·reset·계측 publisher 연결 실패, 센서 중단, 시계 역행 등은 `error`로 기록하고
전체 실행을 중단합니다. 이들은 success rate 분모에 포함되며 summary의 `errors`에도 남습니다.
주행 실패는 기록 후 다음 trial을 계속합니다. 빈 장애물 메시지는 정상 관측으로 처리하고,
원시 scan timestamp 진행과 선분·변환 장애물 메시지 수신 중단을 구분해 확인합니다.
solver 샘플이 없으면 계산시간을 0으로 대체하지 않습니다.

## 플래너 연결과 설정

- PSDF: 기존 `/psdf_mpc` 서비스와 nav_core 플러그인을 사용합니다.
- TEB: 기존 가짜 속도 토픽 대신 실험 command gate로 연결합니다. costmap 장애물 입력이
  꺼진 기존 설정에 맞춰 `/line_segments`를 TEB custom obstacle 토픽으로 전달합니다.
- RDA: `rda_mpc_service.py`가 기존 `rda_core`의 경로 처리·장애물 처리·MPC를 재사용합니다.
  `/rda_mpc`로 move_base의 현재 자세와 경로를 받아 계산하며, 기존 독립 50 Hz control loop는
  실행하지 않습니다. 따라서 전역 계획과 제어 주기가 다른 플래너들과 같습니다.
  로컬 코드의 최근접점+5 자르기와 2×horizon 보간은 유지합니다. Navfn에는 gear 정보가
  없으므로 `enable_reverse: true`일 때 보간 경로에 전진 gear `+1`을 추가합니다.
  목표 XY 허용범위에 들어오면 현재 XY와 목표 yaw를 참조하고 기준속도를 0으로 하여
  같은 MPC로 방향을 정렬합니다. `goal_xy_tolerance`는 move_base와 동일하게 전달하지만,
  autorun은 XY 도착 시 trial을 끝내므로 이 방향 정렬의 완료를 기다리지 않습니다.
  장애물은 요청 시점에 TF 변환 후 로컬 변환기에 전달하며, TF 실패 또는 5초 이상
  오래된 입력에는 실패·0 속도를 반환합니다. 빈 장애물 배열은 정상 입력으로 처리합니다.
  선분 변환기는 기존대로 입력 순서의 첫 `max_clusters=20`개를 전달합니다. 이후 로컬
  RDA의 `obstacle_order` 정렬과 `max_obs_num` 제한을 사용하며, 서비스에서 추가로
  장애물을 재정렬하거나 footprint 거리로 선택하지 않습니다. 최적화 출력과 선택에서
  제외된 장애물에 대한 별도 충돌 검사도 없습니다. 검증에 개입하던 외부 후검사와
  장애물 선택 변경은 사용자 요청으로 제거했습니다. 오프라인 수치 관찰과 입력 제한은
  [RDA 장애물 감사](rda_obstacle_audit.md)를 참고합니다.
  서비스는 `target_frame: map`, `use_scan_obstacle: false`인 기존 Scout 구성을 사용합니다.
  서비스 진입점은 RDA의 Pool 생성 함수에 worker initializer를 추가합니다.
  worker는 SIGINT를 무시하고 SIGTERM은 기본 종료 동작으로 처리하여, fork로
  상속한 ROS shutdown hook이 worker 안에서 실행되지 않도록 합니다.
  기존 solver initializer와 `process_num`은 유지하며 외부 RDA 소스는 수정하지 않습니다.
  회차 종료 시 신규 MPC 요청을 거절하고 worker pool을 정리합니다. `terminate()`
  자체의 대기도 포함해 3초를 기다린 뒤, 남은 worker에만 SIGKILL을 보내고 최대
  1초 동안 회수합니다. 정리가 실패해도 ROS의 등록 해제 절차는 계속 진행합니다.
  runner는 roslaunch가 정리 전에 사용하던 Popen 핸들로 실제 프로세스 종료를
  확인합니다. 종료가 확인된 trial 노드의 URI가 그대로 남았을 때만 Master 등록을
  제거합니다. 같은 이름의 새 노드가 발견되면 등록을 지우지 않고 실험을 중단합니다.
- 세 플래너의 실험 footprint는 `robot_footprint.yaml`과 같은 **0.62 × 0.68 m**로 맞췄습니다.
  TEB의 polygon과 RDA의 length/width도 실험 launch에서 맞춥니다.
- 속도 제한과 비용 가중치는 각 기존 Scout YAML을 유지하며, 결과 디렉터리의
  `planner_configs/` 스냅샷으로 사용한 값을 확인합니다.
- 수동 PSDF/TEB test launch의 모든 설정을 그대로 복제하는 것은 아닙니다. 실험은 위의
  공통 footprint·costmap·도착 기준을 적용합니다. 특히 수동 `test_teb.launch`의 출력은
  `/cmd_vel_fake`이지만 자동실험은 command gate를 통해 실제 `/cmd_vel`로 전달합니다.
- reset과 준비·완료 구간에는 command gate가 0 속도를 전달합니다. 활성 구간에도
  0.5초 이상 새 명령이 없으면 0 속도를 전달합니다.

## 결과 파일

실행마다 패키지 루트의 `experiments/<UTC timestamp>_<trial 횟수>/`를 생성합니다.
예: `experiments/20260917T093000.123456Z_100/`. UTC 시각에는 같은 초에 시작한
실행을 구분하도록 마이크로초를 포함합니다. 횟수는 전체 시도 수가 아닌 각 구간의
반복 횟수이며, `trials:=10`이면 접미사는 `_10`입니다. 구간별 횟수가 다르면
`_A_to_B-2_B_to_C-7_C_to_D-13`처럼 구간 이름과 횟수를 함께 기록합니다.
`output_dir` 인자로 기본 저장 위치를 변경할 수 있습니다.

- `experiment.yaml`, `planner_configs/`: 사용한 설정 스냅샷
- `trials.csv`: planner/task/trial, success(0/1)·결과·사유, reset/goal 여부,
  simulation/wall 주행시간, solver sample count·mean·p95·stddev·max, 연속 실패 최댓값
- `solver_calls.csv`: 개별 solver 호출 시간·성공 여부·계측 경계
- `summary.csv`: 플래너·구간별 success rate, 오류 수, 성공 주행시간, 전체 solver 호출 mean/p95
- `events.jsonl`: 회차 시작·종료, controller 준비, 전체 완료·중단 이벤트

각 회차 종료마다 저장하며 summary도 갱신합니다. 새 실행은 별도 디렉터리를 사용합니다.

## 검증

```bash
python3 -m unittest discover -s test -p 'test_*.py' -v
```

`test_rda_mpc_service.py`는 실제 로컬 core/MPC 메서드를 사용하고 ROS 및 수치 solver
경계는 대체합니다. `test_rda_obstacle_solver.py`는 실제 CVXPY/ECOS 최적화와 서비스의
장애물 `A,b` 전달 및 원본 명령 전달을 검증하며, 해당 의존성이 없으면 skip합니다.
별도 기하 충돌 검사 구현은 이 테스트에도 포함하지 않습니다. 실제 ROS 서비스 통신,
10 Hz 달성 여부와 Gazebo 전체 주행은 별도 검증입니다.

`test_worker_pool.py`는 Linux/pathos 환경에서 실제 worker 4개에 process-group
SIGINT를 보내 유휴 상태와 계산 중 종료, 3회 연속 생성·종료, SIGTERM을 무시하는
worker의 제한 시간 내 정리를 검증합니다. 각 시나리오는 별도 프로세스 그룹과
10초 제한을 사용합니다. 의존성이 없으면 실제 worker 테스트만 skip합니다.
`test_navigation_shutdown.py`는 ROS 경계를 대체하여 stale 등록 정리, 살아 있는
프로세스 및 같은 이름으로 교체된 노드 보호, 오류 시 0 속도 발행을 검증합니다.

Gazebo에서 종료 수정을 확인할 때는 RDA만 지정한 실험 설정으로
`roslaunch psdf_ros scout_experiment_autorun.launch trials:=2`를 실행합니다.
첫 회차의 `trial_end` 다음에 다음 회차의 `trial_start`가 기록되고, 정상 종료에서는
`rda_mpc_service`의 SIGTERM/SIGKILL escalation 및 `controller_shutdown_failed`가
없어야 합니다. 모든 회차가 완료된 뒤 Gazebo/RViz와 runner의 `rospy.spin()`이
남아 있는 것은 관찰용 동작이며, 회차 간 RDA 종료 대기와는 별개입니다.

RDA만 수동 goal로 확인하려면 기존 `test_teb.launch`, `rda_scout.launch`를 종료한 뒤
`roslaunch psdf_ros test_rda.launch`를 사용합니다. 이미 켜진 Gazebo를 사용하고,
`move_base → /rda_mpc → /cmd_vel` 경로로 제어합니다. `odom_to_tf.py`를 포함하며
기본값은 `use_amcl:=false`인 ground-truth 위치입니다. `use_amcl:=true`로 AMCL을
선택할 수 있습니다. RViz의 **2D Nav Goal**로 목표를 보냅니다. 추가 RViz가 필요하면
`use_rviz:=true`, 속도 출력만 확인하려면 `cmd_vel_topic:=/cmd_vel_fake`를 사용합니다.

이미 Gazebo가 실행 중이고 TEB를 확인했다면, 기존 `test_teb.launch`와
`rda_scout.launch`를 종료한 뒤 같은 ROS 환경에서 아래처럼 실행합니다.
`experiment_psdf_rda_smoke.yaml`은 PSDF → RDA 순서로 세 구간을 각 1회, 총 6회 시도합니다.
Gazebo는 재시작하지 않으며 각 회차 전에 시작 위치로 재배치합니다.

```bash
source ~/catkin_ws/devel/setup.bash  # 해당 실행 환경의 실제 catkin 경로 사용
roslaunch psdf_ros experiment_autorun.launch launch_gazebo:=false use_rviz:=false \
  experiment_config:=$(rospack find psdf_ros)/config/scout/experiment_psdf_rda_smoke.yaml
```

다른 odometry TF 발행기가 남아 있다면 위 명령에 `publish_odom_tf:=false`를 추가합니다.
`trials.csv`의 6개 결과, `events.jsonl`의 controller 준비·회차 종료 순서를 확인합니다.
`solver_calls.csv`에는 PSDF `PSDFOptimizer.solve`, RDA `MPC.control` 샘플이 있어야 합니다.
RDA의 `/rda_ref_path`, `/rda_ref_states`, `/rda_opt_path`, `/rda_obs_markers`로 경로와
장애물 좌표를 확인하고, 도착 반경 진입 시 yaw와 무관하게 성공하는지와 종료 시 0 속도도 확인합니다.
