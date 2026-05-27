# 조건 → 구현 매핑 (v0.3) · MPC vs CNN(ResNet) 비교

참빛설계학기 2026 (서정호 · 윤성민) · Waveshare JetRacer Pro AI Kit
(Jetson Nano · Waveshare 사전 빌드 이미지 = JetPack 4.5, NVIDIA-AI-IOT/jetracer 기반)

이 문서는 요청하신 **6가지 조건**이 코드의 어디에서 어떻게 충족되는지를
한 곳에 정리한 마스터 문서입니다. 패키지별 상세는 각
`mpc_jetracer/README.md`, `cnn_lstm_jetracer/README.md`, 그리고
두 `DEPLOY.md` 를 참고하세요.

---

## 한눈에 보기

| # | 조건 | 핵심 구현 위치 | 상태 |
|---|------|----------------|------|
| 1 | Waveshare JP4.5 / jetracer 기반 | 전 패키지가 `jetracer.nvidia_racecar` 전제·재현 | ✅ |
| 2 | MPC: 고전 CV(HSV·**Canny**·BEV·다항식) + **자전거 모델** + MPC | `lane_utils.py`, `mpc_solver.py`, `mpc_control_node.py` | ✅ |
| 3 | CNN: **ResNet** + `road_following`·`interactive_regression` 를 **ROS**로 | `model.py`, `cnnlstm_inference_node.py`, `interactive_label_node.py` | ✅ |
| 4 | I2C: 서보·구동모터 **둘 다 0x40** | `jetracer_driver.py` (단일 PCA9685 0x40) | ✅ |
| 5 | 검증된 파라미터(throttle 0.15 / gain 1.5 / bias 0 / thr_gain 0.8, deadband 없음) | `jetracer_driver.py`, `default_cnnlstm.yaml`, `default_mpc.yaml` | ✅ |
| 6 | 주행 성능 지표(CTE 등) | `metrics_observer_node.py` + `metrics_{mpc,cnn}.launch` + `metrics_compare.py` | ✅ |

---

## 조건 1 — Waveshare JetPack 4.5 / jetracer 기반

Waveshare 사전 빌드 이미지는 NVIDIA-AI-IOT/jetracer 를 그대로 포함합니다.
두 패키지 모두 별도 모터 라이브러리를 새로 만들지 않고, 이미지에 설치된
`jetracer.nvidia_racecar.NvidiaRacecar` 를 그대로 쓰도록 작성했습니다.
즉 카메라(gscam `csi_camera.launch`), I2C, 액추에이터 경로가 모두 이미지의
기본 jetracer 스택을 따릅니다.

---

## 조건 2 — MPC (고전 CV + 자전거 모델 + MPC)

**인식 (classic CV)** — `mpc_jetracer/src/mpc_jetracer/lane_utils.py`
`preprocess_hsv()` 단계: HSV inRange(+CLAHE) → 흰 중앙선 하드 제거 →
**Canny 엣지 융합** → 형태학 → 연결성분 필터 → BEV 워프 → 슬라이딩 윈도우 →
2차 다항식 피팅 → 룩어헤드 **CTE / EPSI / 곡률** 계산.

- Canny 는 `feature_mode` 로 제어합니다: `0`=색상만, `1`=엣지만,
  `2`=**융합(기본값)**. 엣지는 CLAHE 그레이에 적용한 뒤, *팽창한 주황 ROI*
  안으로 교집합해서 배경/흰 중앙선 엣지를 떨궈냅니다. 관련 파라미터:
  `feature_mode, canny_low(50), canny_high(150), canny_roi_dilate(15)`
  (rqt_reconfigure 의 `CannyEdge` 그룹, 또는 `default_hsv.yaml`).

**모델 (kinematic bicycle)** — `mpc_solver.py` 의 `LateralMPC`
JetRacer Pro 제원에 맞춘 자전거 모델로 횡방향 상태(e_cte, e_psi)를 예측,
L-BFGS-B 로 스티어 시퀀스를 풉니다. **휠베이스는 측정해서 넣는 rosparam**
입니다(기본 `0.165 m`). 실제 차량의 앞·뒤 차축 중심 거리를 자로 재서
`wheelbase` 에 넣는 것이 가장 큰 정확도 요인입니다.
속도 스케줄은 `CurvatureThrottle` 가 담당하며, 출력은 아래 조건 5에 맞춰
**car.throttle 단위**(직선 ≈0.17, 급커브 ≈0.12)로 나옵니다.

부호 규약은 전 구간 **오른쪽 양수**(cte>0 = 차가 중앙보다 오른쪽,
steer>0 = 우회전)로 일관됩니다.

---

## 조건 3 — CNN (ResNet, 노트북을 ROS로 충실히 이식)

**모델** — `cnn_lstm_jetracer/src/cnn_lstm_jetracer/model.py`
`road_following.ipynb` 와 동일하게 **ResNet18 + `Linear(512,2)`** 회귀
헤드(apex x,y)를 사용합니다. `model_type:=cnn` 이 기본이며 추론은
`.cuda().eval().half()` → (옵션) torch2trt FP16 경로까지 노트북과 동일합니다.
`cnn_lstm` 변종은 추가 학습용 옵션으로만 남겨 두었습니다.

**추론 노드** — `cnnlstm_inference_node.py`
노트북의 추론 루프를 그대로 ROS 로 옮긴 것입니다:
`x = model(img)[0]; steer = x*STEERING_GAIN + STEERING_BIAS; throttle = 0.15`.
기본값은 노트북에 충실하게 `steer_gain=1.5, steer_bias=0.0,
throttle_mode=0(고정), fixed_throttle=0.15` 입니다(조건 5와 동일).

**데이터 라벨링** — `interactive_label_node.py` *(신규)*
`interactive_regression.ipynb` 의 클릭형 위젯을 ROS/OpenCV 창으로 재현했습니다.
라이브 카메라 프레임에서 apex 를 **클릭**하면
`<root>/<category>/<x>_<y>_<uuid>.jpg` (JetCam `XYDataset` 와 동일 포맷)으로
저장됩니다. 같은 파일을 원본 노트북·`train_cnn_lstm.py` 양쪽이 그대로 읽습니다.
조작: 좌클릭=저장, `c`=카테고리, `u`=되돌리기, `g`=격자, `q`=종료.
실행: `roslaunch cnn_lstm_jetracer label.launch`
(모니터/VNC 필요. 완전 헤드리스면 기존 `collect_data.launch` 사용.)

> 자체 데이터로 학습하므로 학습·추론 양쪽에서 BGR→RGB 변환을 일관되게
> 적용합니다(파이프라인 내부 일관성 OK).

---

## 조건 4 — I2C (서보 · 구동모터 모두 0x40)

`jetracer/nvidia_racecar.py` 와 동일하게, **하나의 PCA9685(주소 0x40)** 에서
채널 0 = 스티어 서보, 채널 1 = 구동 ESC 를 함께 구동합니다. 두 패키지의
`jetracer_driver.py` 는 별도 I2C 핸들을 새로 열지 않고 `NvidiaRacecar` 를
그대로 통과시킵니다. 점검:

```bash
i2cdetect -y -r 1     # 0x40 이 보여야 함
```

---

## 조건 5 — 검증된 파라미터 (deadband 없음)

직접 검증하신 값(throttle 0.15 · steering gain 1.5 · steering bias 0 ·
throttle gain 0.8, 구동모터 deadband 없이 잘 굴렀음)을 **그대로** 반영했습니다.

가장 중요한 해석 정리 — 이 값들이 코드의 어디에 들어가는가:

| 사용자 값 | 의미 / 위치 |
|---|---|
| `throttle = 0.15` | 노트북과 동일한 **고정 순항값**. `car.throttle = 0.15`. CNN: `fixed_throttle=0.15`. MPC: 순항 ≈0.15 로 스케줄. |
| `steering gain = 1.5` | **모델 출력 배수**(노트북의 `STEERING_GAIN`). 제어 노드에서 `steer = x*1.5 + bias` 로 적용. NvidiaRacecar 의 `steering_gain` 트레잇과는 **다른** 값임. |
| `steering bias = 0` | 노트북의 `STEERING_BIAS`. 제어 노드에서 더해짐. |
| `throttle gain = 0.8` | **NvidiaRacecar 트레잇**(`car.throttle_gain=0.8`). ESC PWM = throttle × 0.8. |
| deadband 없음 | 드라이버는 **stock pass-through** 가 기본(`use_deadband=False`). throttle 0.15 × 0.8 = ESC PWM 0.12 가 보정 없이 그대로 나감. |

즉 `0.15 × 0.8 = 0.12` 의 ESC 명령이 잘 굴렀다는 사실과 정확히 일치합니다.
드라이버 기본값: `throttle_gain=0.8, steering_gain=-0.65(트레잇, stock),
steering_offset=0, max_throttle=0.30, use_deadband=False`.
(deadband/kick 로직은 코드에 남아 있지만 **기본 OFF** — 필요 시에만 켜세요.)

> 물리 방향: `steering_gain` 부호가 실제 좌/우 회전 방향을 정합니다. 받침대에
> 올려 teleop 으로 한 번 확인하고, 좌우가 반대면 `steer_invert` 또는
> `steer_scale=-1` 로 뒤집으세요(부호 규약 자체는 건드리지 말 것).

---

## 조건 6 — 주행 성능 지표 (공정한 CTE 비교)

**문제** — 이전에는 MPC 는 *자기* 차선검출기의 CTE 를 기록하고, CNN 은
*자기* 신경망 출력으로 CTE 를 추정했습니다. 서로 다른 자(尺)이라 직접
비교가 순환 논리였습니다.

**해결** — `metrics_observer_node.py` *(신규, 두 패키지 공통)*
**동일한 독립 자**로 두 제어기를 측정합니다. 그 자는 고전 CV 차선검출기의
`/lane/info` (cte_m, epsi_rad, detected, lane_curv) 입니다.

- **MPC 측정**: `lane_detection_node` 가 이미 MPC 의 인식부로 돌고 있으므로
  관찰자만 붙입니다 →
  `roslaunch mpc_jetracer metrics_mpc.launch`
- **CNN 측정**: CNN 파이프라인엔 차선검출기가 없으므로,
  `lane_detection_node` 를 **수동 관찰 모드**(`/lane/info` 만 발행, 주행은
  CNN 이 담당)로 함께 띄웁니다 →
  `roslaunch cnn_lstm_jetracer metrics_cnn.launch`
  → **MPC 때와 같은 HSV/BEV 튜닝 yaml 을 쓰는 것이 핵심**입니다(자가 동일해야 공정).

관찰자는 한 주행당 `~/jetracer_metrics/<controller>_<ts>.csv` 와
`.summary.txt` 를 남기고, 실시간 콘솔 요약도 출력합니다.

**기록 지표(KPI)** — 프로젝트 계획서 정렬:

- **CTE**: RMS · MAX · **±5 cm 이내 비율** · 위반 비율 (목표 ≤ 5 cm)
- **EPSI**(헤딩 오차): RMS · MAX
- **Latency**: mean · max · **p95** (목표 ≤ 30 ms)
- **Steering jerk**: d(steer)/dt 의 RMS (떨림/부드러움)
- **Throttle**: mean · **std**(속도 일관성)
- **FPS**: 명령 발행률
- **강건성**: 차선 손실 횟수 · 복구 횟수/복구율 · 최장 손실 · 총 손실 시간 ·
  주행 성공 여부
- **랩타임**: `/jetracer/lap` 마커를 발행하면 n·평균·min·max

**두 주행 나란히 비교** — `metrics_compare.py` (권장 경로):

```bash
rosrun cnn_lstm_jetracer metrics_compare.py \
    --mpc-csv ~/jetracer_metrics/mpc_<ts>.csv \
    --cnn-csv ~/jetracer_metrics/cnn_<ts>.csv \
    --out compare_lap.csv
```

두 CSV 모두 같은 `/lane/info` 자에서 나온 값이라 그대로 공정 비교됩니다.
(레거시 rosbag 경로 `--mpc/--cnn_lstm` 도 남아 있으나, CNN 의 cte 가
자체 추정값이므로 위 CSV 경로를 권장합니다.)

---

## 표준 측정 절차 (요약)

1. 받침대에서 teleop 으로 스티어 좌/우 방향 확인(`steer_invert` 보정).
2. `i2cdetect -y -r 1` 로 0x40 확인.
3. MPC 주행:
   `mpc_drive.launch` → 별 터미널 `jetracer_driver.py` →
   `metrics_mpc.launch`. 한 바퀴 후 관찰자 Ctrl-C → CSV/summary 생성.
4. CNN 주행:
   `cnnlstm_drive.launch` → 별 터미널 `jetracer_driver.py` →
   `metrics_cnn.launch`(MPC 때와 **동일 HSV yaml**). 한 바퀴 후 Ctrl-C.
5. `metrics_compare.py --mpc-csv ... --cnn-csv ...` 로 표 생성.

> 공정성을 위해 같은 트랙·같은 조명·같은 HSV/BEV 튜닝에서 두 주행을 찍으세요.
