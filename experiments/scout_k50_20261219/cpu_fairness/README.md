# CPU 백엔드의 입력 처리 비용과 MPC 실행시간

기준 커밋은 `ccedaa9`다. **같은 검출 기록에서 평균 질의와 solve는 GPU PSDF가 가장 짧았고, 매번 장애물 갱신을 포함하면 CPU PSDF가 가장 짧았다.** 이 결과는 정지한 Scout의 고밀도 장면에 한정한다. [호출별 기록에서 집계한 표](summary.csv)는 μs 단위다.

## 변경 범위

두 CPU 백엔드 모두 크기가 같은 장애물의 시작점과 끝점을 각각 한 묶음으로 C++에 전달한다. C++에서 각 변이 연결되는지 확인하고 꼭짓점 방향을 정규화한다. 다각형의 크기가 섞인 경우도 기존 순서로 처리한다. 각 검출에서 장면을 새로 구성하며, 누락된 장애물을 이전 프레임에서 가져오지 않는다. Muli가 원점에서 사용하는 보조 로봇 형상은 장면당 한 번 생성한다.

질의 결과는 C++에서 acados용 FP64 배열에 직접 쓴다. 기존 단일 스레드 거리·기울기 계산과 유한성 검사, 동점 정책, 정밀도를 유지한다. 두 모델은 FP32로 계산하고, 기준 자세는 PSDF가 FP32로 변환한 값, GJK-EPA가 원래 FP64 값을 사용한다. 근사, 장애물 선별, 장면 재사용, 추가 병렬화는 도입하지 않았다. GPU 커널, CUDA Graph, 검출 처리 및 acados 문제는 두 버전에서 같다.

## 측정 결과

| 방식 | 갱신 평균 전 → 후 | 직접 질의 평균 전 → 후 | solve 평균 전 → 후 | 변경 후 solve p95 | 변경 후 갱신 + solve 평균 | 변경 후 전처리 + 갱신 + solve 평균 |
|---|---:|---:|---:|---:|---:|---:|
| GJK-EPA CPU | 604.99 → 44.81 | 62.27 → 54.24 | 242.31 → 220.09 | 239.89 | 264.90 | 978.65 |
| PSDF CPU | 588.45 → 41.02 | 43.58 → 33.98 | 221.39 → 205.97 | 224.53 | 246.99 | 971.19 |
| PSDF GPU | 92.05 → 88.50 | 15.56 → 15.37 | 192.24 → 187.59 | 210.15 | 276.08 | 994.15 |

- **전처리**는 검출 선분 좌표 변환, 사각형 생성과 CPU 텐서 구성이다. **갱신**은 각 방식의 장면 준비이며 GPU 전송과 동기화를 포함한다. **직접 질의**는 기준 자세 입력부터 거리·기울기가 포함된 독립적인 FP64 결과 반환까지다. 별도 패스에서 측정했다.
- **solve**는 `PSDFOptimizer.solve()` 전체다. 거리·기울기 질의를 이미 포함하며 GPU는 CPU의 참조·제약 설정과 중첩한다. **갱신 + solve**는 새 검출 한 건마다 갱신과 solve를 순차 실행한 값이다. 실제 ROS에서는 센서 콜백과 제어 주기가 독립적이므로 이 합을 `computeVelocityCommands()` 시간으로 해석할 수 없다.
- CPU 갱신 시간은 PSDF 93.0%, GJK-EPA 92.6% 감소했다. 질의 시간은 각각 22.0%, 12.9% 감소했다. GPU solve 평균도 실행 간 2.4% 달라졌다. CPU solve 차이 전부를 코드 변경에 귀속할 수 없다.
- 변경 후 GPU PSDF가 CPU PSDF보다 평균 질의 54.8%, 평균 solve 8.9% 짧았다. 반대로 갱신까지 포함하면 CPU PSDF가 GPU보다 10.5% 짧았다. 공통 전처리를 포함하면 두 방식의 평균 차이는 약 23 μs였다. 이 실험에서는 ROS 통신, 제어 주기 마감, 주행 성공률을 측정하지 않았다.

## 동일 조건과 결과 검증

- Intel Core i9-13900KF와 RTX 4090, ROS Noetic, Python 3.8, NumPy 1.24.4, PyTorch 2.4.1+cu121, acados SQP-RTI를 사용했다. 두 CPU 모듈은 변경 전후 모두 GCC 10.5, C++20, Release `-O3 -DNDEBUG`로 빌드했다. PSDF의 `-ffp-contract=off`와 Muli의 소스 버전도 고정했다.
- [동일한 Gazebo 검출 기록](../raw/query_detections.jsonl.gz)에서 스캔별로 처음 검출된 50개 선분을 사용했다. 정지한 Scout의 전방 목표는 0.10 m, 예측 구간은 15단계, 평가 자세는 말단 포함 16개다. [검출 조건](../README.md)은 일반 주행과 다르다. 50개는 사용한 검출 선분 수다.
- [기존 1](before/summary.csv) → [변경 1](after/summary.csv) → [변경 2](after2/summary.csv) → [기존 2](before2/summary.csv) 순으로 별도 프로세스에서 실행했다. 각 프로세스에서 백엔드 실행 순서를 순환하며 3회 반복했다. 매회 30프레임 준비 후 같은 200프레임을 측정했다. 각 버전과 방식마다 직접 질의 1,200회, solve 1,200회다. 총 7,200회의 측정 solve가 모두 성공했다. 같은 스캔을 반복했으므로 독립적인 주행 표본으로 볼 수 없다.
- 각 실행 폴더에 원본 `calls.csv.gz`, 버전 및 경로 `modules.json`, 출력 검증용 `digests.csv`를 저장했다. 3개 방식 × 2개 측정 구간 × 230프레임의 1,380개 항목에서 각 방식의 변경 전후 결과가 비트 단위로 일치했다. 직접 질의는 기준 자세와 거리·기울기, solve는 기준 자세·보정 파라미터·상태·명령·전체 상태 및 제어 궤적을 비교했다.
- [별도 프로파일링](profile.csv.gz)에서 변경 후 직접 질의 평균과 C++ 내부 루프 평균의 차이는 CPU PSDF 3.82 μs(34.04 − 30.22), GJK-EPA 3.53 μs(54.85 − 51.32)였다. GPU의 질의와 CUDA 커널 평균 차이는 10.03 μs(15.15 − 5.12)였다. 독립된 측정 패스의 평균 차이로, 검증·배열 구성·스케줄링 등의 비용이 함께 들어 있다.

## 재현

저장소 루트에서 `python3 -B experiments/scout_k50_20261219/cpu_fairness/summarize.py`를 실행하면 저장된 호출과 출력 일치 여부를 확인하고 요약을 다시 만든다.

새로 실행하려면 [빌드 안내](../../../CPU_BASELINES.md)에 따라 변경 후 모듈과 catkin 환경을 준비한다. 아래 명령은 원래 소스와 빌드 결과를 별도 디렉터리에 둔다. 두 버전 모두 같은 [비교 스크립트](../cpu_compare.py)를 사용한다.

```bash
cd "$(rospack find psdf_ros)"
report=experiments/scout_k50_20261219
work=$(mktemp -d)
mkdir -p "$work/before_src" "$work/before_pkg"
git archive ccedaa9 src/psdf_ros/core src/cpu | tar -x -C "$work/before_src"
cp -r "$work/before_src/src/psdf_ros/core" "$work/before_pkg/"
cmake -S "$work/before_src/src/cpu" -B "$work/before_build" \
  -DCMAKE_CXX_COMPILER=/usr/bin/g++-10 -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$(command -v python3)" \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$work/before_pkg" \
  -DFETCHCONTENT_SOURCE_DIR_MULI=/home/dev/catkin_ws/build/psdf_ros/cpu/_deps/muli-src
cmake --build "$work/before_build" --parallel 2
python3 -Bu "$report/cpu_compare.py" "$work/before" --baseline-package "$work/before_pkg"
python3 -Bu "$report/cpu_compare.py" "$work/after"
python3 -Bu "$report/cpu_compare.py" "$work/after2"
python3 -Bu "$report/cpu_compare.py" "$work/before2" --baseline-package "$work/before_pkg"
python3 -B "$report/build_query_timers.py" "$work/timers"
PYTHONPATH="$work/timers/output:$PYTHONPATH" python3 -Bu "$report/profile_query.py" \
  "$report/raw/query_detections.jsonl.gz" "$work/profile.csv.gz" --counts 50 --repeats 3
python3 -B "$report/cpu_fairness/summarize.py" "$work"
```
