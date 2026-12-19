# Scout PSDF-MPC의 장애물 수와 연산 시간 · 2026-12-19 실험 기록

[CPU 입력 처리 개선 후의 세 백엔드 비교](cpu_fairness/README.md)에서 현재 구현의 측정 결과를 확인할 수 있다. 아래 과거 CPU 측정에는 다각형별 변환과 별도 결과 배열 생성 비용이 포함되어 있다.

**현재 GPU MPC는 `psdf_backend: cuda`에서 C++ CUDA Graph와 mapped pinned memory를 사용한다.** GPU 호출 방식을 따로 선택할 필요가 없다. 이 방식의 측정치는 [후속 실험](DISPATCH.md)의 **C++ · mapped** 행에서 확인할 수 있다. [현재 코드로 측정하는 방법](#현재-코드로-새로-측정하기)은 문서 끝에 정리했다.

**아래 1~5절은 C++ 호출 도입 전의 기록이다.** 표와 그림의 ‘GPU 기본’은 PyTorch에서 CUDA Graph를 호출하고 pinned 버퍼를 복사한 방식이며, ‘GPU mapped’는 같은 PyTorch 호출에서 자세와 결과 버퍼를 GPU가 직접 읽고 쓴 방식이다. 두 방식 모두 현재 GPU MPC에서 선택할 수 없다. [주행 로그](raw/)의 YAML도 당시 설정을 기록한 자료다.

2026-12-19에 Intel Core i9-13900KF와 GeForce RTX 4090 24 GB에서 측정했다. ROS Noetic, Gazebo 11.15.1, Python 3.8, PyTorch 2.4.1+cu121, acados SQP-RTI를 사용했다. Scout의 예측 구간은 15단계, 간격은 0.1초다. 각 호출에서 말단을 포함한 16개 자세를 평가한다. 세 모델의 거리 계산은 FP32다. GPU 실험에서는 `psdf_backend: cuda`를 강제했고 두 CPU 모델은 단일 스레드 C++을 사용했다.

## 검출과 시간 측정

- Gazebo의 지형 정보는 시뮬레이터에서 레이저 반사점을 생성하는 데만 썼다. MPC는 빈 장면으로 시작한다. `/velodyne_points → /scan → laser_line_extraction → /line_segments`에서 얻은 각 선분을 두께가 있는 사각형 하나로 변환한다. 여기서 K는 **사용한 검출 선분 수**다. 물체 하나가 여러 선분으로 검출될 수 있다. 검출 순서대로 상한까지만 사용한다. 장애물 좌표를 사전 전송하거나 다른 스캔의 장애물로 부족한 수를 채우지 않았다.
- **solve**는 `PSDFOptimizer.solve()` 전체의 벽시계 시간이다. 참조와 warm start, 거리와 기울기, 제약 설정, acados 최적화, 결과 추출과 다음 궤적 생성이 들어간다. 실패 호출도 포함한다. **검출 후 처리**는 선분 좌표 변환, 사각형·텐서 생성, 장면 갱신, solve의 합이다. GPU는 좌표 전송과 동기화까지, CPU는 입력 검증과 C++ 장면 생성까지 포함한다.
- 일반 주행에서는 센서 콜백과 제어 요청이 비동기로 실행된다. **컨트롤러**는 `computeVelocityCommands()` 호출 한 번이며 ROS 서비스 왕복을 포함한다. 컨트롤러 시간에 비동기 콜백 시간을 다시 더하지 않았다. 두 측정 모두 라이다 노출에서 모터 작동까지의 전체 지연이나 제어 주기의 스케줄링 지터를 나타내지 않는다.
- 밀집 시험은 동일한 스캔을 비교할 수 있도록 변환부터 solve까지 순차 실행했다. 센서 생성, 선분 추출, 파일 디코딩, ROS 통신, TF 조회, 마커 발행, 모델 초기화와 컴파일은 이 시간에서 제외했다.

## 1. 기본 Gazebo 주행

세 구간 A→B, B→C, C→D를 각 방식으로 한 번씩 주행했다. 상한은 모두 50개지만 실제 사용 개수는 본 실험에서 3~17개였다. 기본 검출기 설정을 유지했다. 초기 자세 오차는 `initial_pose_seed=20261219`로 맞췄고 각 구간의 x, y, yaw가 완전히 같은지 확인했다. 주행 중 센서와 제어 시각은 서로 달라질 수 있다. 표의 평균은 구간별 평균을 다시 평균하지 않고 모든 호출에 같은 가중치를 줬다. 단위는 ms다.

| 방식 | 도착 | 평균 K | 실패 / solve 호출 | solve 평균 | solve p95 | 컨트롤러 평균 | 컨트롤러 p95 | 컨트롤러 최대 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPU PSDF 일괄 처리 전 | 3/3 | 7.16 | 11 / 580 | 0.926 | 1.602 | 3.135 | 4.802 | 44.915 |
| GPU PSDF 기본 | 3/3 | 7.12 | 6 / 555 | 0.653 | 0.943 | 2.965 | 4.821 | 44.221 |
| GPU PSDF mapped | 2/3 | 7.00 | 24 / 434 | 0.659 | 1.214 | 2.940 | 4.516 | 49.352 |
| CPU PSDF | 3/3 | 7.10 | 8 / 563 | 0.509 | 0.759 | 3.069 | 4.892 | 40.043 |
| CPU GJK-EPA | 3/3 | 7.19 | 9 / 582 | 0.479 | 0.758 | 2.853 | 4.583 | 38.172 |

GPU 기본의 solve 평균은 일괄 처리 전보다 **29.5%**, p95는 **41.2%** 감소했다. 컨트롤러 평균은 5.4% 감소했고 p95는 거의 같았다. 10 Hz 기준 100 ms를 넘긴 컨트롤러 호출은 기본 GPU에서 0/555였다. 이 범위에서는 두 CPU의 solve 평균이 더 짧았다.

mapped의 C→D 첫 시도는 acados 상태 4와 함께 20회 연속 실패로 중단되어 호출 구성이 다르다. 같은 초기 자세로 C→D를 한 번씩 더 달렸을 때 두 방식 모두 도착했다. 별도 재시험에서 GPU 기본은 283회 중 8회 실패, 평균 0.663 ms였고 mapped는 296회 중 8회 실패, 평균 0.658 ms였다. 첫 실패가 메모리 방식 때문인지는 이 실험으로 판단할 수 없다. [호출별 원본](raw/)과 [주행 및 재시험 요약](gazebo_summary.csv)을 함께 제공한다.

## 2. 50개를 검출한 밀집 장면

Gazebo에 56개 벽면을 둔 별도 환경에서 Scout를 정지시켰다. 이 시험에서만 선분당 최소 점 수를 10개에서 5개로 낮췄다. 스캔의 유효 각도 bin은 440개였다. 같은 스캔을 중복 집계하지 않도록 고유한 `/scan` 메시지를 변경 없이 `/dense_scan`으로 하나씩 중계하고, 추출기 발행 3회를 기다린 후 한 번만 사용했다. 유효 검출이 50개 이상인 스캔을 선택하며 51개 이상이면 앞 50개를 쓴다. 검출 밀도가 높은 조건으로 선별한 실험이다.

### 실시간 검출을 받은 온라인 시험

온라인에서는 매번 새 검출 결과가 도착한 뒤에만 네 백엔드에 그 프레임을 전달했다. 프레임마다 실행 순서를 순환시켰다. 방식별로 30회 준비 후 200회씩 측정했다. 선택된 프레임 사이의 대기 시간은 포함하지 않았다. 정지한 로봇에서 MPC 명령은 계산만 했고 실행하지 않았다. 이 시험은 실제 50개 검출 입력에서의 연산 비용을 측정한다. 50개를 회피하는 주행 성공률은 이 시험으로 알 수 없다.

목표 0.10 m에서 스캔 426개 중 조건을 만족한 230개를 사용했다. 아래 수치는 모두 ms이며 4가지 방식의 800회 호출이 모두 성공했다.

| 방식 | solve 평균 | solve p95 | 변환 평균 | 장면 갱신 평균 | 검출 후 처리 평균 | 검출 후 처리 p95 | 최대 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPU PSDF 기본 | 0.328 | 0.429 | 0.839 | 0.168 | 1.334 | 1.555 | 3.652 |
| GPU PSDF mapped | 0.315 | 0.423 | 0.831 | 0.168 | 1.314 | 1.533 | 3.108 |
| CPU PSDF | 0.279 | 0.337 | 0.827 | 0.659 | 1.765 | 1.901 | 4.868 |
| CPU GJK-EPA | 0.296 | 0.356 | 0.858 | 0.692 | 1.846 | 1.958 | 5.057 |

GPU 기본에서 검출 후 처리 평균은 CPU PSDF보다 24.4%, CPU GJK-EPA보다 27.7% 짧았다. solve만 비교하면 CPU PSDF가 가장 빨랐다. [온라인 결과](live_summary.csv)와 [사용한 검출 프레임](raw/live_detections.jsonl.gz)을 제공한다.

첫 시험에서는 0.75 m 직선 경로를 주고 정지한 로봇에 이전 해를 한 단계씩 이동해 적용했다. 모든 방식에서 200번 중 40번씩 실패했다. 이 조건에서는 전진을 전제로 한 초기 궤적과 측정된 정지 상태가 어긋난다. [첫 시험 전체 결과](long_summary.csv)에는 실패도 포함했다. GPU 기본의 solve 평균은 0.484 ms, 검출 후 처리 평균은 1.545 ms였다. 이후 정지 상태에서 0.10 m 앞의 목표점을 향하는 경로를 따로 측정했다. 선분 추출 설정, 안전거리, 속도 한계, trust region과 solver 실패 처리 규칙은 그대로 유지했다. 두 온라인 시험은 별개의 스캔에서 측정했다.

### 같은 검출 프레임으로 측정한 확장성

별도의 기록에서 431회 중 검출 48개 34회, 49개 157회, 50개 222회, 51개 18회였다. 50개 이상인 240개 스캔 중 처음 30개로 워밍업하고 다음 200개를 측정했다. K별로 첫 K개 선분만 사용하고 CUDA Graph 용량도 K로 맞췄다. 0.10 m 목표를 썼다. 다섯 가지 방식과 여섯 가지 K를 3회씩 반복했다. 실행 순서와 K 증감 방향을 번갈아 바꿨다. 매번 CPU의 검출 프레임에서 시작해 장면을 갱신하고 solve를 호출했다. 18,000회 모두 성공했다. 각 조합의 600개 표본은 200개 고유 스캔의 반복 측정이다. 표는 ms 단위의 평균이다.

![같은 Gazebo 검출 스캔을 사용한 solve와 검출 후 처리 시간](scaling.png)

| K | GPU solve | CPU PSDF solve | CPU GJK-EPA solve | GPU 검출 후 처리 | CPU PSDF 검출 후 처리 | CPU GJK-EPA 검출 후 처리 |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0.220 | 0.167 | 0.168 | 0.422 | 0.380 | 0.381 |
| 10 | 0.219 | 0.174 | 0.179 | 0.489 | 0.520 | 0.527 |
| 20 | 0.225 | 0.181 | 0.189 | 0.639 | 0.767 | 0.774 |
| 30 | 0.225 | 0.195 | 0.207 | 0.778 | 1.030 | 1.056 |
| 40 | 0.225 | 0.207 | 0.216 | 0.913 | 1.298 | 1.291 |
| 50 | 0.228 | 0.212 | 0.225 | 1.049 | 1.528 | 1.514 |

- K를 5에서 50으로 늘렸을 때 solve 평균 증가율은 GPU 3.8%, CPU PSDF 26.3%, CPU GJK-EPA 34.2%였다. 50개에서도 solve 평균이 가장 짧은 방식은 CPU PSDF였다.
- 당시 구현에서 변환과 장면 갱신까지 합친 평균은 측정한 K 중 10개부터 GPU가 두 CPU보다 짧았다. K=50에서 GPU는 CPU PSDF 대비 31.4%, CPU GJK-EPA 대비 30.8% 짧았다. CPU의 다각형 검증 및 C++ 장면 재생성 시간이 각각 0.587, 0.573 ms였고, GPU의 묶음 전송과 마스크 갱신은 0.086 ms였다. 이 차이에는 Python 입력 처리 방식의 영향도 있으므로 거리 알고리즘 자체의 속도 차이로 해석할 수 없다.
- K=50에서 GPU 일괄 처리 전후의 solve 평균은 0.372→0.228 ms, 검출 후 처리는 2.052→1.049 ms였다. 기본 GPU에서 선분을 사각형과 텐서로 바꾸는 데 0.735 ms, 전체의 70%를 썼다. 다음 최적화 우선순위는 이 변환을 한 번의 벡터 연산으로 묶고 프레임별 ROS 객체와 작은 텐서 생성을 줄이는 것이다.
- 재생은 대기 시간 없이 연속 실행되므로 실제 주행과 GPU 가동 상태가 다르다. 밀집 장면의 벽은 약 6.4 m 거리에 있어 회피 제약이 강하게 활성화되는 상황을 재현하지 않는다. 10 Hz 주기의 시간 여유는 확인했으나 실차 적용에는 탑재 컴퓨터에서 센서 지연, 제어 주기와 근접 장애물 대응을 다시 측정해야 한다.

[평균·p50·p95·p99·최대·반복별 평균 범위](scaling_summary.csv) · [반복별 결과](raw/runs.csv) · [호출별 원본](raw/samples.csv.gz) · [검출 원본](raw/detections.jsonl.gz)

## 3. 당시 구현과 mapped pinned memory 검토

1. `batch_solver_updates`는 모든 백엔드에 같은 방식으로 적용했다. 16개 참조와 초기 상태 및 5개 미래 단계의 상하한을 acados의 C `custom_update` 한 번으로 설정한다. 거리 제약과 비용식은 유지했다.
2. `batch_cuda_edges`는 한 프레임에서 검출된 동일 크기 다각형의 시작점과 끝점을 모아 각각 한 번 전송한다. 50개일 때 좌표 전송 호출이 100회에서 2회로 줄었다. 버퍼와 그래프만 사전 준비한다. 매 갱신 때 유효 마스크를 새로 만들며 GPU 전송이 완료된 후 해당 장면을 사용한다.
3. 이 실험에서는 참고 구현인 `psdf_mpc`의 mapped pinned memory를 PyTorch 호출 경로에 적용했다. 두 방식 모두 pinned memory를 썼다. mapped에서는 GPU가 `cudaHostGetDevicePointer`로 예측 자세 192 B와 출력 448 B를 직접 읽고 썼다. 별도 자세·출력 복사가 줄고 결과를 읽기 전 스트림 동기화가 필요했다. 장애물 갱신은 양쪽에서 동일했다. 참고 구현의 상주 커널은 최대 64회 또는 약 120 ms 동안 요청을 기다린다. 이 주행은 10 Hz이고 그사이에 장애물 검출이 갱신되므로, 장면 수명과 대기 비용을 고려해 요청마다 CUDA Graph를 실행했다.
4. 6가지 K × 230프레임을 대조했다. 두 GPU 모드의 거리·기울기, acados 파라미터, 상태 코드, 명령, 전체 제어와 상태 궤적이 1,380쌍 모두 비트 단위로 같았다. [대조 결과](verified.json)는 이 검출 데이터에 한정된다. K=50 재생에서 mapped의 solve는 0.223 ms, 검출 후 처리는 1.051 ms였다. 기본 주행과 재생에서 처리 시간의 일관된 개선을 확인하지 못해 당시에는 PyTorch 복사 방식을 기본으로 유지했다.

주행 기록 중 [original](raw/original/)은 두 일괄 처리 기능을 도입하기 전의 결과다. [graph](raw/graph/)는 도입 후의 PyTorch 복사 방식이며 [mapped](raw/mapped/)에는 PyTorch mapped와 두 CPU 방식이 함께 들어 있다.

## 4. 부호 거리와 기울기 계산 시간

`update_edge_clusters()`는 장애물 장면만 갱신한다. `solve_nlp()`에서 N+1개 자세의 부호 거리와 (x, y, yaw) 기울기를 함께 구한 뒤, 안전거리 보정과 acados 파라미터 설정을 수행한다. 기존의 solve 기록에는 질의만 따로 계측한 값이 없어 아래 결과를 별도로 측정했다.

새 온라인 시험에서 408개 스캔 중 선분이 50개 이상인 230개를 사용했다. 정지한 Scout와 0.10 m 목표에서 앞의 30회를 제외하고 200회 측정했다. 네 방식은 매 스캔마다 최초 50개 선분과 동일한 16개 자세를 사용했다. 이전 CPU PSDF 해를 이동한 궤적을 공통 입력으로 삼고, 네 방식의 측정이 끝난 뒤 기준 solver를 실행해 다음 궤적을 만들었다. GPU는 매번 새로 검출된 좌표를 전송하고 완료를 확인한 뒤 질의했다. 표는 16개 자세 전체에 대한 1회 평균이며 단위는 μs다.

| 방식 | 재생 시 연산 자체 | 재생 시 결과 수신까지 | 온라인 결과 수신까지 | 온라인 p95 |
|---|---:|---:|---:|---:|
| CPU PSDF | 31.52 | 42.22 | 61.45 | 69.70 |
| CPU GJK-EPA | 51.59 | 61.75 | 74.82 | 84.00 |
| GPU PSDF 기본 | 3.80 | 56.69 | 73.40 | 104.45 |
| GPU PSDF mapped | 5.16 | 49.87 | 66.20 | 97.69 |

- **연산 자체**는 같은 스캔을 재생하며 각 조건에서 200회씩 3번 측정했다. CPU는 운영 코드와 같은 컴파일 옵션으로 별도 빌드한 모듈에서 C++ 자세 반복문만 `steady_clock`으로 쟀다. GPU는 별도 실행에서 PyTorch profiler의 CUDA 활동 기록으로 `batch_query` 커널만 쟀다. 일반 GPU의 별도 입력·출력 복사는 제외했다. mapped 커널 내부의 호스트 메모리 접근은 포함했다. 계측한 각 결과가 원래 모듈의 거리·기울기와 완전히 일치하는지 확인했다.
- **결과 수신까지**는 프로파일러 없이 MPC의 동일한 호출 경로로 측정한 벽시계 시간이다. 자세 입력부터 CPU의 FP64 파라미터가 준비될 때까지 자료형 변환, 호출, 전송 또는 매핑, 동기화와 검사를 포함한다. 장애물 장면 갱신, 상태 제약 설정, 안전거리 보정, acados 풀이는 제외했다. 실제 solve에서는 GPU 연산 일부가 CPU의 상태 제약 설정과 겹치므로 이 시간을 기존 solve에 더하거나 빼서 다른 단계의 시간을 추정할 수 없다.
- K=50에서 기본 CUDA 커널은 CPU PSDF 루프보다 8.3배, CPU GJK-EPA 루프보다 13.6배 빨랐다. 온라인에서 CPU가 결과를 받기까지 걸린 평균은 CPU PSDF가 가장 짧았다. mapped는 일반 GPU 대비 이 시간을 약 9.8% 줄였다. 검출된 벽이 로봇에서 떨어진 시험이며 GJK-EPA의 침투 처리 비용을 대표하지 않는다.

[전체 K별 요약](query_summary.csv) · [온라인 기록](raw/query_live.csv.gz) · [재생 기록](raw/query_replay.csv.gz) · [검출 프레임](raw/query_detections.jsonl.gz)

## 5. 비동기 실행으로 줄어든 시간

**K=50에서 기본 GPU의 직렬 실행과 비교하면, 겹쳐 실행한 구간은 평균 11.0%, 전체 MPC solve는 3.18% 짧아졌다.** 이때 CUDA 커널 자체의 속도는 별도 지표다. 4절의 CPU PSDF 대비 8.3배, GJK-EPA 대비 13.6배는 거리·기울기 연산에만 해당한다. 두 실험의 배율이나 절감률을 더하거나 곱할 수 없다.

![거리 및 기울기 연산의 확장성과 CPU·GPU 동시 실행의 효과](overlap.png)

[논문용 벡터 그림](overlap.svg) · [수치 요약](overlap_summary.csv) · [방법별 차이와 신뢰구간](overlap_effects.csv) · [재생 원본](raw/overlap_replay.csv.gz) · [온라인 원본](raw/overlap_live.csv.gz)

### 측정 범위

- 직렬 GPU는 거리·기울기 질의를 시작한 뒤 즉시 결과 수신을 완료하고 CPU에서 acados 참조와 상태 제약을 설정한다. 비동기 GPU는 같은 질의를 시작하고 CPU 설정을 먼저 처리한 다음 결과를 수신한다. 양쪽 모두 CUDA Graph를 한 번 실행하고 같은 스트림을 한 번 동기화한다. 각 쌍에서 바뀌는 것은 두 작업의 순서뿐이다.
- **질의+설정**은 두 작업이 모두 끝날 때까지의 벽시계 시간이다. 여기에는 자세와 결과의 전달, 자료형 변환, 동기화, CPU의 참조 및 상태 제약 설정이 포함된다. **solve**에는 이 구간과 warm start, 안전거리 보정, acados 최적화, 결과 추출 등이 포함된다. 장애물은 각 방법에서 같은 검출 프레임으로 새로 갱신하고 GPU 전송을 완료한 뒤 solve를 측정했다. 두 지표 모두 장애물 갱신 시간은 제외한다.
- 실험 전용 직렬 비교군을 위해 기존 최적화 코드에서 질의와 상태 제약 설정을 별도 메서드로 분리했다. 당시 배포 코드의 실행 순서는 유지했다. 8가지 방식에 서로 독립된 solver를 사용했다. 각 스캔에서 실행 순서와 직전 실행 방식을 균형화했다. 모든 GPU 방식에서 원본 거리·기울기, 보정 후 파라미터, 상태 코드, 제어 입력과 궤적이 비트 단위로 일치함을 측정 밖에서 확인했다.
- 정지한 Scout, 0.10 m 전방 목표, 15단계, 16개 자세, K=50, RTX 4090 조건이다. 4절의 [Gazebo 검출 프레임](raw/query_detections.jsonl.gz)을 초기 30개와 측정 200개로 나누어 16회 반복했다. 모든 25,600회가 성공했다. 매 반복마다 solver 상태를 초기화했다. 동일한 200개 스캔에 대한 반복이므로 신뢰구간은 이 조건에서의 실행시간 변동만 반영한다. 16개 반복 평균의 짝을 유지하면서 20,000회 복원추출한 95% 백분위 구간을 사용했다.

### 동일 스캔 재생 결과

단위는 μs다. 상대 단축률은 100 × (1 − 비동기 평균 / 직렬 평균)으로 계산했다.

| GPU 메모리 처리 | 측정 구간 | 직렬 평균 | 비동기 평균 | 절감 | 단축률 [95% 구간] |
|---|---|---:|---:|---:|---:|
| Pinned 복사 | 질의+설정 | 66.30 | 59.02 | 7.28 | 10.98% [9.57, 12.48] |
| Pinned 복사 | solve | 230.64 | 223.32 | 7.33 | 3.18% [2.73, 3.69] |
| Mapped | 질의+설정 | 59.10 | 54.68 | 4.42 | 7.49% [5.41, 9.69] |
| Mapped | solve | 222.92 | 217.88 | 5.05 | 2.26% [1.68, 2.88] |

- 기본 GPU에서 중첩 실행의 이득은 16회 모두 양수였다. 전체 solve의 p95는 274.62→272.20 μs였다. 복사 방식의 직렬 GPU와 mapped 비동기 GPU를 비교하면 solve가 5.53% 줄었다. 여기에는 메모리 방식 변경 효과도 포함된다.
- 같은 실험에서 CPU PSDF, CPU GJK-EPA, GPU 기본 비동기, GPU mapped 비동기 순으로 질의+설정 평균은 61.63, 74.34, 59.02, 54.68 μs였고 solve 평균은 220.33, 232.27, 223.32, 217.88 μs였다. 기본 GPU는 CPU PSDF에 비해 질의+설정이 4.23% 짧았으나 전체 solve는 1.36% 길었다. GJK-EPA와 비교하면 각각 20.61%, 3.85% 짧았다. 전체 solve p95는 CPU PSDF 242.66 μs, CPU GJK-EPA 255.16 μs로 두 GPU 방식보다 낮았다.
- 보조 비교군은 장애물 일괄 전송을 유지하고 acados의 개별 setter를 사용했다. 이때 참조 설정은 질의 시작 전이므로 상태 제약 설정만 질의와 동시에 실행된다. solve 평균은 직렬 379.57 μs, 비동기 370.17 μs였다. 일괄 처리 도입 전후의 차이 전체를 비동기 효과에 귀속하지 않았다.

### 온라인 교차 확인

별도로 새로운 [Gazebo 검출 데이터](raw/overlap_detections.jsonl.gz)를 사용했다. 408개 스캔 중 50개 이상 검출된 230개를 사용했고, 30회 준비 후 방식마다 200회 측정했다. 총 1,600회가 모두 성공했다. 한 번의 온라인 실험이므로 반복 간 신뢰구간을 제시하지 않는다.

| 방식 | 질의+설정 평균 (μs) | solve 평균 (μs) | solve p95 (μs) |
|---|---:|---:|---:|
| CPU PSDF | 76.22 | 268.11 | 334.26 |
| CPU GJK-EPA | 91.18 | 289.59 | 374.16 |
| Pinned 복사 직렬 | 105.75 | 307.10 | 476.29 |
| Pinned 복사 비동기 | 95.42 | 295.77 | 460.96 |
| Mapped 직렬 | 86.93 | 288.40 | 458.18 |
| Mapped 비동기 | 85.91 | 287.35 | 464.16 |

기본 GPU의 평균 solve가 11.32 μs(3.69%) 줄었다. mapped에서는 1.05 μs(0.37%) 줄었고 p95가 증가했다. 이 시험에서도 평균 solve가 가장 짧은 쪽은 CPU PSDF였다. 동시 실행의 효과와 CPU 대비 비교는 구분해야 한다. 이 정지 장면은 근접 회피와 침투 상황, 실차의 시간 변동을 대표하지 않는다.

### 당시 PyTorch 호출 실험의 영문 요약

> At 50 detected obstacle segments and 16 prediction poses, the CUDA kernel evaluated signed distances and pose gradients in 3.80 µs on average, compared with 31.52 µs for the single-threaded CPU PSDF loop and 51.59 µs for the CPU GJK–EPA loop. In a paired replay experiment using pinned transfers, overlapping the GPU query with CPU reference and bound updates reduced the mean latency of this stage by 11.0% and the mean MPC solve time by 3.18% (95% paired bootstrap interval across 16 passes, 2.73–3.69%) relative to serial GPU execution. Mean solve time decreased by 3.69% in a separate online Gazebo run. The CPU PSDF baseline retained the lowest mean online solve time.

## 보관된 측정값 다시 분석하기

저장소 루트에서 NumPy와 Matplotlib을 사용해 [기존 주행·확장성·질의 분석](analyze.py), [중첩 실행 분석](analyze_overlap.py), [그림 생성](plot_overlap.py)을 순서대로 실행한다. 이 명령은 `raw/`의 기록을 읽고 이 폴더의 요약 CSV와 그림을 다시 쓴다. ROS나 GPU를 실행할 필요가 없다.

```bash
report=experiments/scout_k50_20261219
python3 -B "$report/analyze.py"
python3 -B "$report/analyze_overlap.py"
python3 -B "$report/plot_overlap.py"
```

## 현재 코드로 새로 측정하기

[빌드 및 환경 설정](../../CPU_BASELINES.md)을 마친 컨테이너에서 실행한다. 현재 비교 대상은 C++ CUDA Graph mapped(`cuda`), CPU PSDF(`psdf_cpu`), CPU GJK-EPA(`gjk_epa_cpu`) 세 가지다. 새 결과는 임시 디렉터리에 저장한다. 위 표와는 GPU 호출 방식과 비교군 구성이 다르다.

```bash
cd "$(rospack find psdf_ros)"
report=experiments/scout_k50_20261219
scratch=$(mktemp -d)
frames="$report/raw/detections.jsonl.gz"
python3 -Bu scripts/scout/benchmark_mpc_scaling.py --detections "$frames" \
  --counts 5 10 20 30 40 50 --backends cuda psdf_cpu gjk_epa_cpu \
  --warmup 30 --steps 200 --repeats 3 --output "$scratch/runs.csv" --samples "$scratch/samples.csv.gz"
python3 -Bu "$report/verify_mapped.py" --detections "$frames" --warmup 30 --steps 200 --output "$scratch/verified.json"
python3 -Bu "$report/overlap.py" "$scratch/replay" --detections "$report/raw/query_detections.jsonl.gz" --repeats 16
```

첫 명령은 보관한 검출 프레임으로 K별 시간을 측정한다. [검증 스크립트](verify_mapped.py)는 현재 MPC의 mapped 질의 결과를 별도로 계산한 CUDA 결과와 대조한다. [중첩 실행 실험](overlap.py)은 같은 GPU 경로에서 질의 결과를 기다리는 순서와 acados 설정 방식을 바꿔 비교한다.

아래 명령은 같은 셸에서 각각 독립적으로 실행한다. 첫 두 명령은 새 Gazebo 검출을 사용해 전체 처리 시간과 질의 시간을 측정한다. 마지막 두 명령은 임시 CPU 모듈을 빌드하고 보관한 검출로 거리·기울기 연산 시간을 계측한다.

```bash
python3 -Bu "$report/live.py" "$scratch/near" --panels 56 --min-line-points 5 --goal-distance 0.10
python3 -Bu "$report/query_latency.py" "$scratch/live"
python3 -B "$report/build_query_timers.py" "$scratch/native"
PYTHONPATH="$scratch/native/output:$PYTHONPATH" python3 -Bu "$report/profile_query.py" \
  "$report/raw/query_detections.jsonl.gz" "$scratch/query_replay.csv.gz"
```

새로 검출한 프레임을 재생하려면 마지막 명령의 입력을 `"$scratch/live/query_detections.jsonl"`로 바꾼다.
