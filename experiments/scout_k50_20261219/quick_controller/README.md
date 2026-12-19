# Scout Gazebo의 제어 명령 계산 시간

Scout 기본 복도 환경에서 A→B, B→C, C→D를 백엔드별로 한 번씩 주행했다. 각 구간의 초기 자세는 같은 난수 시드로 맞췄다. 모든 백엔드는 검출기에서 받은 선분을 최대 50개까지 사용했다. GPU는 CUDA와 기본 pinned 복사 방식을 썼다. 컴퓨터는 i9-13900KF와 RTX 4090이다.

| Method | Mean query [ms] | Mean computation time [ms] | P95 [ms] | Deadline miss [%] |
|---|---:|---:|---:|---:|
| GJK-EPA-MPC (CPU) | 0.044 | 2.738 | 4.659 | 0.00 |
| PSDF-MPC (CPU) | 0.040 | 2.796 | 4.472 | 0.00 |
| PSDF-MPC (GPU) | 0.196 | 2.930 | 4.601 | 0.00 |

실제 검출 클러스터는 평균 약 7개, 최대 17개였다. GPU PSDF와 CPU GJK-EPA는 세 구간 모두 완주했다. CPU PSDF는 C→D에서 solver가 20회 연속 실패해 중단됐다. 중단 전 호출도 위 표에 포함했다. 전체 호출 1,605회 중 100 ms를 초과한 호출은 없었다.

- **Mean query**는 거리·기울기 질의 시작부터 CPU에서 16개 자세의 결과를 사용할 수 있을 때까지의 평균이다. GPU는 비동기 질의 중 CPU가 진행한 참조 및 상태 제약 설정과 시간이 겹친다. CPU는 제약 설정을 마친 뒤 동기 질의를 시작한다. 장애물 장면 갱신은 별도의 ROS 콜백이다.
- **Mean computation time**과 **P95**는 플래너의 `computeVelocityCommands()` 전체 호출을 `steady_clock`으로 잰 값이다. ROS 서비스 왕복, 참조 생성, MPC와 명령 후처리를 포함한다. 구간별 평균을 재평균하지 않고 실패 호출을 포함한 원본 시간을 합쳤다. P95는 선형 보간으로 계산했다.
- **Deadline miss**는 계산 소요 시간이 10 Hz의 주기인 100 ms를 초과한 호출의 비율이다. 호출 전 스케줄링 지연, 누락된 제어 주기, 센서 입력부터 명령 발행까지의 지연은 이 기록에서 알 수 없다. 최적화 실패 수는 별도로 제공한다.

[비교표와 표본 수](controller_table.csv) · [세 방식이 모두 완주한 구간만 비교](completed_segments.csv) · [주행별 결과](trials.csv) · [제어 호출](controller_calls.csv.gz) · [쿼리와 풀이 기록](solver_calls.csv.gz)

NumPy가 설치된 환경에서 `python3 -B summarize.py`를 실행하면 보관된 주행 기록으로 표를 다시 생성한다.
