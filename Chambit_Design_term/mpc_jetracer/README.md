# mpc_jetracer (v0.2.0 rebuild)

JetRacer Pro AI Kit (Jetson Nano · ROS Melodic) 위에서 도는
**HSV → BEV → Polynomial Fit → Lateral MPC** 자율주행 패키지.

> 참빛설계학기 (서정호 · 윤성민) — *MPC vs CNN-LSTM* 비교 연구의 MPC 측 구현.

---

## v0.2.0 리빌드 — 주요 변경점

| 영역 | v0.1 | v0.2 (rebuild) |
|---|---|---|
| **모터 매핑** | `min_throttle=0.22` × `throttle_gain=0.5` → PWM 0.11 (ESC deadband 이하, 안 굴러감) | **PWM 직접 매핑**: `deadband_pwm=0.18`, `max_pwm=0.36`, `kick_pwm=0.45 / 80 ms` |
| **MPC 속도** | `v_assumed = v_max(=0.26)` 을 그대로 m/s 로 사용 → 동역학 비현실적 | `v_mpc_ms` (m/s) 와 `v_max/v_min` (정규화 throttle intent, 0..1) 분리 |
| **차선 검출** | 좌·우 분리 추정, 단순 argmax | 차선폭 prior 가 들어간 dual peak 검색, 한쪽이 약하면 강한 쪽의 width 만큼 떨어진 위치를 시드로 사용 |
| **흰점선 제거** | s_min 만 의존 | HSV inRange 뒤에 **하드 white mask** (`S<70 AND V>170` 강제 0) |
| **CLAHE** | V 채널만 | LAB-L + HSV-V 의 두 단계 |
| **차선 끊김** | dilate vertical=0 | 기본 7 (close kernel) — 점선 주황도 한 차선으로 연결 |
| **MPC 솔버** | scipy 실패 시 PD 한 줄 | 분석적 warm-start (pure-pursuit-style) + L-BFGS-B + 실패 시 graceful fallback |
| **드라이버 적용** | 콜백 안에서 `rospy.sleep()` | 50 Hz **tick timer** 가 PWM/kick/timeout 을 일괄 관리 |

> `steer_invert` 기본값은 **false** 로 유지된다 (사용자 요청). 좌우가 바뀌었으면 `steer_scale=-1` 로 처리.

---

## 파일 구조

```
mpc_jetracer/
├── CMakeLists.txt
├── package.xml
├── setup.py
├── setup.sh                     # Jetson 자동 설치 스크립트
├── README.md
├── DEPLOY.md                    # SSH 포팅·실행 가이드  ⭐
│
├── cfg/
│   ├── HSVParams.cfg            # 차선 검출 dynamic_reconfigure
│   └── MPCParams.cfg            # MPC dynamic_reconfigure
│
├── config/
│   ├── default_hsv.yaml
│   └── default_mpc.yaml
│
├── launch/
│   ├── mpc_drive.launch         # 전체 시스템
│   ├── lane_only.launch         # 차선만 (튜닝)
│   └── teleop.launch            # 모터/서보 단독 점검
│
├── scripts/
│   ├── camera_node.py           # gscam fallback CSI publisher
│   ├── lane_detection_node.py
│   ├── mpc_control_node.py
│   ├── jetracer_driver.py       # PWM 직접 매핑, kick 타이밍
│   └── teleop_node.py
│
└── src/mpc_jetracer/
    ├── __init__.py
    ├── lane_utils.py            # HSV+BEV+sliding window
    └── mpc_solver.py            # LateralMPC + CurvatureThrottle
```

---

## 데이터 흐름

```
 [CSI 카메라]
        │ /csi_cam_0/image_raw  (sensor_msgs/Image, bgr8)
        ▼
 [lane_detection_node]
        │   LAB-CLAHE  +  HSV-CLAHE
        │   inRange (orange) → HARD white reject
        │   morphology + connected-component filter
        │   BEV warp → sliding window (lane-width prior) → polyfit
        │   EMA + lost-hold
        │   lookahead point 에서 CTE [m], EPSI [rad], lane_curv [1/m]
        │
        │ /lane/info       [cte_m, epsi_rad, detected, lane_curv]
        │ /lane/debug_img  bgr8
        ▼
 [mpc_control_node]
        │   Lateral MPC (analytic warm-start + L-BFGS-B, warm-shift)
        │   state = [cte, epsi]  ·  dyn: kinematic bicycle, v=v_mpc_ms
        │   CurvatureThrottle (open-loop, normalised intent ∈ [0,1])
        │   EMA + rate-limit smoothing
        │
        │ /jetracer/cmd  [steer_norm (-1..1), throttle_norm (0..1)]
        │ /mpc/debug     [steer, thr, cte, epsi, steer_rad,
        │                 latency_ms, iters, lane_curv]
        ▼
 [jetracer_driver]   (반드시 별도 터미널)
        │   PWM = deadband + cmd * (max - deadband)
        │   0→>0 전이 시 kick_pwm 을 kick_ms 동안 인가
        │   cmd_timeout 이상 무신호면 STOP
        ▼
   JetRacer 모터 / 서보
```

---

## 빠른 시작 (Jetson 콘솔)

```bash
# 0) PC 에서 폴더를 Jetson 으로 드래그앤드롭 (DEPLOY.md 1번 항목)
ssh jetson@<JETSON_IP>
cd ~/mpc_jetracer

# 1) 설치 (catkin build + 권한 + 의존성)
bash setup.sh

# 2) 환경 source
source ~/catkin_ws/devel/setup.bash

# 3-A) 차선 인식만 (모터 OFF — 차를 들거나 받침대 위에 놓고 튜닝)
roslaunch mpc_jetracer lane_only.launch

# 3-B) 모터 단독 점검 (k 로 ESC kick test)
roslaunch mpc_jetracer teleop.launch        # 터미널 ①
rosrun  mpc_jetracer  teleop_node.py        # 터미널 ②

# 3-C) 전체 자율주행
roslaunch mpc_jetracer mpc_drive.launch     # 터미널 ①
rosrun  mpc_jetracer  jetracer_driver.py    # 터미널 ②  ← I2C 안전상 분리
```

자세한 SSH 포팅 / 캘리브레이션 / 트러블슈팅은 [**DEPLOY.md**](DEPLOY.md) 를 참고.

---

## 파라미터 빠른 참조

### `lane_detection_node` (`HSVParams`)

| 그룹 | 키 | 기본값 | 설명 |
|---|---|---|---|
| HSV | h_min/h_max | 0/22 | 주황 hue 범위 |
| HSV | s_min/s_max | 90/255 | 채도 (90 ↑ 로 흰점선 자동 제거) |
| HSV | v_min/v_max | 80/255 | 명도 |
| HSV | white_s_max | 70 | "흰색" 판정 사용 S 상한 |
| HSV | white_v_min | 170 | "흰색" 판정 사용 V 하한 |
| BEV | bev_top_width | 5 | 상단 폭 비율 ×10 |
| BEV | bev_bottom_width | 10 | 하단 폭 비율 ×10 |
| BEV | bev_top_y | 5 | 상단 y 비율 ×10 (작을수록 멀리 봄) |
| BEV | bev_asym_top/bot | 0 | 좌우 비대칭 보정 (카메라 기울기) |
| Win | n_windows/win_margin/win_minpix | 10/70/25 | 슬라이딩 윈도우 |
| Geo | lookahead_m | 0.35 | 전방 lookahead 거리 |
| Geo | lane_width_m | 0.30 | 트랙 폭(실측) |
| Geo | view_depth_m | 0.90 | BEV 세로 깊이(실측) |
| Flt | poly_ema_alpha | 0.55 | poly EMA |
| Flt | lost_limit | 12 | 차선 hold 허용 프레임 |
| Flt | dilate_vertical | 7 | 점선 연결용 vertical close |

### `mpc_control_node` (`MPCParams`)

| 그룹 | 키 | 기본값 | 설명 |
|---|---|---|---|
| MPC | horizon | 8 | 예측 step |
| MPC | dt | 0.10 | step 시간 [s] |
| MPC | Q_cte / Q_epsi | 25 / 12 | 횡오차 / 헤딩오차 가중치 |
| MPC | R_steer / R_dsteer | 1.5 / 20 | 조향 / 조향변화율 |
| MPC | Qf_cte / Qf_epsi | 50 / 25 | terminal cost |
| MPC | max_iter / ftol | 25 / 1e-4 | L-BFGS-B |
| Veh | wheelbase / max_steer | 0.18 / 0.52 | 차량 제원 |
| Veh | v_mpc_ms | 1.20 | 동역학 가정 속도 [m/s] |
| Thr | v_max / v_min | 0.80 / 0.45 | **정규화 throttle intent (0..1)** |
| Thr | steer_pen / cte_pen / curv_pen | 0.55 / 0.40 / 0.40 | 감속 계수 |
| Thr | thr_alpha / thr_rate | 0.35 / 0.06 | EMA / rate-limit |
| Saf | lost_limit | 25 | 정지 임계 |
| Saf | steer_invert | **false** | (요청대로 변경 금지) |

### `jetracer_driver` (rosparam ~)

| 키 | 기본값 | 설명 |
|---|---|---|
| throttle_gain | 1.0 | 1.0 이면 우리가 쓰는 값이 곧 PWM |
| steering_gain | -0.65 | NvidiaRacecar stock 값 |
| steering_offset | 0.0 | 좌/우 트림 |
| deadband_pwm | 0.18 | 모터가 겨우 도는 PWM |
| max_pwm | 0.36 | 안전 상한 PWM |
| kick_pwm / kick_ms | 0.45 / 80 | 정지→가속 시 정적 마찰 깨기 |
| steer_scale | 1.0 | -1 이면 좌우 반전 (시험적으로 사용) |
| cmd_timeout_sec | 0.5 | 토픽 끊김 → STOP |
| reverse_lockout | true | 음의 throttle 무시 |

---

## 측정 토픽

```bash
# 실시간 cte / epsi / 제어값 / latency
rostopic echo /mpc/debug

# 차선 검출 상태
rostopic echo /lane/info

# 분석용 bag
rosbag record /lane/info /mpc/debug /jetracer/cmd /tf
```

`/mpc/debug` 의 필드 순서: `[steer_norm, throttle, cte, epsi, steer_rad,
latency_ms, iters, lane_curv]`

### 통합 성능 관찰자 (CNN 과 공정 비교) — v0.3

```bash
# mpc_drive.launch + jetracer_driver.py 가 도는 상태에서, 별 터미널:
roslaunch mpc_jetracer metrics_mpc.launch
# 한 바퀴 주행 후 Ctrl-C → ~/jetracer_metrics/mpc_<ts>.csv(.summary.txt)
```

`metrics_observer_node.py` 가 **고전 CV `/lane/info` 를 독립 자(尺)** 로 삼아
CTE(RMS/MAX/±5cm 이내%)·EPSI·latency(p95)·steering jerk·throttle std·FPS·
차선손실/복구·랩타임을 기록합니다. CNN 도 **같은 자**로 측정하므로
(`cnn_lstm_jetracer/launch/metrics_cnn.launch`) 두 CSV 를
`metrics_compare.py --mpc-csv … --cnn-csv …` 로 나란히 비교할 수 있습니다.
자세한 방법론은 최상위 `조건_구현_매핑.md` 참조.

> **Canny(조건 2)**: 차선 검출은 색상+엣지 융합이 기본(`feature_mode=2`).
> `rqt_reconfigure` 의 `CannyEdge` 그룹(`canny_low/high/roi_dilate`)으로 튜닝.

---

## 트러블슈팅 요약

| 증상 | 원인 / 조치 |
|---|---|
| 모터가 굉음만 나고 안 굴러감 | `deadband_pwm` 을 0.02 씩 올려보기 (teleop 의 `k` 로 ESC kick test) |
| 모터가 너무 빨리 도는 / 끊김 | `max_pwm` 을 0.30 까지 내리기, `thr_rate` 0.06→0.03 |
| 정지 후 다시 출발이 안 됨 | `kick_pwm` 을 0.50~0.55, `kick_ms` 100~150 |
| 우측 차선이 디버그에서 안 보임 | `bev_asym_top/bot` 으로 카메라 기울기 보정 |
| 흰점선이 잡힘 | `white_s_max` ↓ (70→50), `white_v_min` ↓ (170→150), `s_min` ↑ (90→110) |
| 점선 주황이 끊겨서 추종 실패 | `dilate_vertical` ↑ (7→11), `min_blob_area` ↓ (60→40) |
| 곡선에서 오버슛 | `Q_cte` ↑, `Qf_cte` ↑, `v_max` ↓ |
| 직선에서 떨림 | `R_dsteer` ↑ (20→35), `poly_ema_alpha` ↓ (0.55→0.4) |
| MPC latency > 30 ms | `horizon` 8→6, `max_iter` 25→12, `ftol` 1e-4→5e-4 |

---

## 라이선스 / 저자
MIT · 서정호(tjwjdgh46@gmail.com) · 윤성민(y0318sm@gmail.com)
