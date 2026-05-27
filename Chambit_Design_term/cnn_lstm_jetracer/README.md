# cnn_lstm_jetracer (v0.1.0)

JetRacer Pro AI Kit (Jetson Nano · ROS Melodic) 위에서 도는
**ResNet18(+LSTM) → end-to-end Lane Following** 자율주행 패키지.

> 참빛설계학기 (서정호 · 윤성민) — *MPC vs CNN-LSTM* 비교 연구의 **CNN-LSTM 측 구현**.
> Reference: https://github.com/aadil0405/Nvidia-JetRacer-Pro-AI-kit
> (Jupyter notebook 코드를 ROS 노드로 재구현 + LSTM head 추가 + ROS-rosbag 기반 비교 지표)

---

## 설계 요지

| 항목 | 내용 |
|---|---|
| **백본** | ResNet18 (GitHub의 `road_following_model.pth` 와 100% 호환). 그대로 warm-start 가능. |
| **모드** | `model_type:=cnn`(GitHub 그대로) / `model_type:=cnn_lstm`(ResNet18 features + LSTM head) |
| **인터페이스** | `/jetracer/cmd` (steer, throttle) 발행 — `mpc_jetracer`의 `jetracer_driver`와 100% 호환 |
| **비교 지표** | `/cnnlstm/debug` 의 필드 순서가 `/mpc/debug`와 동일 → 같은 분석 스크립트로 비교 |
| **추가 학습** | `--pretrained road_following_model.pth` 로 fine-tune. 데이터셋은 JetCam `XYDataset` 호환 |
| **TensorRT** | `export_tensorrt.py` 로 FP16 변환 (Jetson Nano 위에서 실행) |

`mpc_jetracer` 와 같은 catkin workspace에 두 패키지를 함께 두고 사용하는 것을
권장합니다. 두 패키지는 같은 `/jetracer/cmd` 인터페이스, 같은 `jetracer_driver`
파라미터(`deadband_pwm`, `max_pwm`, `kick_pwm` 등)를 공유하므로 모터/서보 캘리브레이션은
한 번만 하면 됩니다.

---

## 파일 구조

```
cnn_lstm_jetracer/
├── CMakeLists.txt
├── package.xml
├── setup.py
├── setup.sh                     # Jetson 자동 설치 스크립트
├── README.md
├── DEPLOY.md                    # SSH 포팅·실행 가이드  ⭐
│
├── cfg/
│   └── CNNLSTMParams.cfg        # dynamic_reconfigure
│
├── config/
│   └── default_cnnlstm.yaml
│
├── launch/
│   ├── cnnlstm_drive.launch     # 전체 자율주행
│   ├── infer_only.launch        # 카메라+추론만 (모터 OFF, 측정용)
│   ├── collect_data.launch      # 추가 학습 데이터 수집
│   └── teleop.launch            # 모터/서보 단독 점검
│
├── scripts/
│   ├── camera_node.py           # gscam fallback CSI publisher
│   ├── cnnlstm_inference_node.py   # 메인 추론 노드  ⭐
│   ├── jetracer_driver.py       # mpc_jetracer와 동일
│   ├── teleop_node.py           # mpc_jetracer와 동일
│   ├── data_collect_node.py     # XYDataset 형식으로 추가 데이터 수집
│   ├── train_cnn_lstm.py        # PyTorch 학습 / fine-tune 스크립트
│   ├── export_tensorrt.py       # ONNX → TensorRT FP16 변환
│   └── metrics_compare.py       # rosbag 기반 MPC vs CNN-LSTM 비교
│
├── src/cnn_lstm_jetracer/
│   ├── __init__.py
│   ├── model.py                 # CNNBackbone / CNNLSTM 정의
│   ├── dataset.py               # XYDatasetCompat / SequenceXYDataset
│   ├── utils.py                 # preprocess, apex→cte/epsi, smoothing
│   └── metrics.py               # RollingStats / DriveStats
│
├── models/                      # .pth 보관 (사용자 직접 채움)
│   └── road_following_model.pth (← GitHub 사전 학습)
└── data/                        # 학습 데이터 보관
```

---

## 데이터 흐름

```
 [CSI 카메라]
        │ /csi_cam_0/image_raw  (sensor_msgs/Image, bgr8)
        ▼
 [cnnlstm_inference_node]
        │   preprocess  (224x224, ImageNet 정규화)
        │   model.forward / model.step  (PyTorch or TensorRT)
        │   x_pred ∈ [-1, 1]  ─►  steer_norm
        │   apex→cte/epsi (lookahead, lane_width 기반)
        │   curvature throttle scheduler  (mpc_jetracer와 동일)
        │   EMA + rate-limit smoothing
        │
        │ /jetracer/cmd     [steer_norm (-1..1), throttle_norm (0..1)]
        │ /cnnlstm/debug    [steer, thr, cte_est, epsi_est,
        │                    raw_x, latency_ms, fps, conf]
        │ /cnnlstm/metrics  String, 1 Hz 요약
        ▼
 [jetracer_driver]   (반드시 별도 터미널)
        │   PWM = deadband + cmd * (max - deadband)
        │   0→>0 전이 시 kick_pwm 인가
        │   cmd_timeout 이상 무신호면 STOP
        ▼
   JetRacer 모터 / 서보
```

`/cnnlstm/debug` 의 필드 순서가 `mpc_jetracer` 의 `/mpc/debug` 와 정렬되어 있으므로
**같은 rosbag 파일 형식**으로 두 컨트롤러의 데이터를 수집할 수 있고,
`metrics_compare.py` 가 두 bag을 모두 파싱해 비교 표를 출력한다.

---

## 빠른 시작 (Jetson 콘솔)

```bash
# 0) PC에서 폴더를 Jetson으로 전송 (DEPLOY.md 1번 항목)
ssh jetson@<JETSON_IP>
cd ~/cnn_lstm_jetracer

# 1) 설치 (catkin build + 권한 + 의존성 체크)
bash setup.sh

# 2) 환경 source
source ~/catkin_ws/devel/setup.bash

# 3-A) 카메라 + 추론만 — 모터 OFF, 안전한 latency/출력 확인
roslaunch cnn_lstm_jetracer infer_only.launch \
    model_type:=cnn \
    model_path:=$HOME/cnn_lstm_jetracer/models/road_following_model.pth
rostopic echo /cnnlstm/debug          # 별도 터미널

# 3-B) 모터 단독 점검 (k 로 ESC kick test) — mpc_jetracer 와 같은 절차
roslaunch cnn_lstm_jetracer teleop.launch       # 터미널 ①
rosrun  cnn_lstm_jetracer  teleop_node.py       # 터미널 ②

# 3-C) 전체 자율주행 (CNN, GitHub 사전 학습 weight)
roslaunch cnn_lstm_jetracer cnnlstm_drive.launch \
    model_type:=cnn \
    model_path:=$HOME/cnn_lstm_jetracer/models/road_following_model.pth
rosrun  cnn_lstm_jetracer  jetracer_driver.py   # 별도 터미널

# 3-D) CNN-LSTM 변종 (추가 학습 후 사용 권장)
roslaunch cnn_lstm_jetracer cnnlstm_drive.launch \
    model_type:=cnn_lstm \
    model_path:=$HOME/cnn_lstm_jetracer/models/cnn_lstm.pth \
    seq_len:=5
```

자세한 SSH 포팅 / 캘리브레이션 / 추가 학습 / 비교 측정 절차는
[**DEPLOY.md**](DEPLOY.md) 를 참고.

---

## 파라미터 빠른 참조

### `cnnlstm_inference_node` (`CNNLSTMParams`)

| 그룹 | 키 | 기본값 | 설명 |
|---|---|---|---|
| Steering | steer_gain | 1.00 | `x_pred * gain + bias = steer_norm` (원본 노트북 default) |
| Steering | steer_bias | -0.05 | 좌/우 트림 (원본 노트북 default) |
| Steering | steer_invert | false | 좌우 반전 |
| Steering | steer_alpha | 0.55 | EMA. mpc_jetracer 와 같은 식 |
| Steering | steer_rate | 0.20 | `|d steer|/tick` 상한 |
| Throttle | throttle_mode | 1 | 0=고정, 1=곡률 스케줄 |
| Throttle | fixed_throttle | 0.50 | `throttle_mode=0` 일 때 사용 |
| Throttle | v_max / v_min | 0.80 / 0.45 | 직선 / 코너 정규화 throttle intent |
| Throttle | steer_pen / cte_pen | 0.55 / 0.40 | 감속 계수 |
| Throttle | thr_alpha / thr_rate | 0.35 / 0.06 | EMA / rate-limit (MPC와 동일) |
| Geometry | lookahead_m | 0.35 | 전방 lookahead — cte_m 환산용 |
| Geometry | lane_width_m | 0.30 | 트랙 폭 — cte_m 환산용 |
| Safety | conf_min | 0.0 | `|x_pred|` 이 이보다 작으면 coast |
| Safety | frame_timeout_s | 0.5 | 카메라 토픽 끊김 → STOP |
| Safety | control_rate | 20.0 | 목표 추론 주기 [Hz] |

### `cnnlstm_inference_node` (rosparam ~)

| 키 | 기본값 | 설명 |
|---|---|---|
| model_type | "cnn" | "cnn" 또는 "cnn_lstm" |
| model_path | (...)`models/road_following_model.pth` | PyTorch state_dict |
| model_trt_path | "" | 비어있지 않으면 TensorRT 우선 로드 |
| seq_len | 5 | CNN-LSTM 학습 시 시퀀스 길이 |
| use_fp16 | true | GPU 추론 FP16 |
| image_in | `/csi_cam_0/image_raw` | 입력 이미지 토픽 |

---

## 측정 토픽 — MPC와 비교 가능

```bash
# 실시간 비교 지표
rostopic echo /cnnlstm/debug
# 또는, MPC 와 같은 분석용 bag 녹화 (필드 순서 동일!)
rosbag record /lane/info /cnnlstm/debug /jetracer/cmd /tf
```

`/cnnlstm/debug` 의 필드 순서:
`[steer_norm, throttle, cte_est, epsi_est, raw_x, latency_ms, fps, conf]`

`mpc_jetracer/mpc/debug` 와 매핑:
- index 0..3 (steer_norm, throttle, cte, epsi) — **완전히 동일한 의미/단위**
- index 5 (latency_ms) — **완전히 동일한 의미/단위**
- index 4, 6, 7 — controller별 보조 채널 (`raw_x` vs `steer_rad`, 등)

따라서 `metrics_compare.py` 한 스크립트로 두 컨트롤러를 같은 표에서 비교한다.

### 통합 성능 관찰자 (권장 — 공정한 CTE 비교) · v0.3

`/cnnlstm/debug` 의 `cte_est` 는 신경망 출력으로 **추정**한 값이라, MPC 의
실제 검출 CTE 와 자(尺)가 다릅니다. 공정 비교를 위해
`metrics_observer_node.py` 를 도입했습니다 — 두 제어기 모두 **고전 CV
`/lane/info` 라는 동일한 독립 자**로 측정합니다.

```bash
# cnnlstm_drive.launch + jetracer_driver.py 가 도는 상태에서, 별 터미널:
roslaunch cnn_lstm_jetracer metrics_cnn.launch \
    hsv_config:=$(rospack find mpc_jetracer)/config/default_hsv.yaml
# → lane_detection_node 를 '수동 관찰 모드'로 함께 띄워 /lane/info 발행
#   (주행은 여전히 CNN 이 담당). 한 바퀴 후 Ctrl-C →
#   ~/jetracer_metrics/cnn_<ts>.csv(.summary.txt)
```

> **중요**: MPC 주행 때 쓴 것과 **동일한 HSV/BEV yaml** 을 넘겨야 자가
> 같아져 비교가 공정합니다.

두 CSV 비교(권장 경로):

```bash
rosrun cnn_lstm_jetracer metrics_compare.py \
    --mpc-csv ~/jetracer_metrics/mpc_<ts>.csv \
    --cnn-csv ~/jetracer_metrics/cnn_<ts>.csv \
    --out compare_lap.csv
```

기록 KPI: CTE(RMS/MAX/±5cm 이내%)·EPSI·latency(mean/max/p95)·steering jerk·
throttle std·FPS·차선손실/복구율·랩타임. 방법론 전체는 최상위
`조건_구현_매핑.md` 참조.

### 인터랙티브 라벨링 (interactive_regression 의 ROS 판) · v0.3

```bash
roslaunch cnn_lstm_jetracer label.launch \
    root:=$HOME/cnn_lstm_jetracer/data/road_following
```

라이브 창에서 apex 를 **클릭**하면 `<x>_<y>_<uuid>.jpg` (JetCam XYDataset
포맷)로 저장됩니다. 좌클릭=저장, `c`=카테고리, `u`=되돌리기, `g`=격자,
`q`=종료. 모니터/VNC 필요(완전 헤드리스면 기존 `collect_data.launch`).

---

## 트러블슈팅 요약

| 증상 | 원인 / 조치 |
|---|---|
| `import torch` 실패 | JetPack 4.6 용 PyTorch wheel 미설치. `setup.sh` 가 안내하는 URL 참고 |
| `from torch2trt import torch2trt` 실패 | `git clone https://github.com/NVIDIA-AI-IOT/torch2trt && cd torch2trt && sudo python3 setup.py install --plugins` |
| 모델 추론 latency > 30 ms | `export_tensorrt.py --fp16` 로 변환 후 `model_trt_path` 사용 |
| 카메라 영상이 안 나옴 | `sudo systemctl restart nvargus-daemon` → `roslaunch ... use_gscam:=false` |
| 모델이 항상 한쪽으로 치우침 | `steer_bias` 보정, 또는 새 데이터로 `train_cnn_lstm.py` 추가 학습 |
| 직선에서 떨림 | `steer_alpha` ↓ (0.55→0.40), `steer_rate` ↓ (0.20→0.10) |
| 카메라 컷 / 모델 freeze | `frame_timeout_s` 만료 시 자동 STOP. 콘솔 로그 확인 |
| 모터가 안 굴러감 / 너무 빠름 | `mpc_jetracer/DEPLOY.md` §3.2 동일 절차로 `deadband_pwm`/`max_pwm` 튜닝 |

---

## 라이선스 / 저자
MIT · 서정호(tjwjdgh46@gmail.com) · 윤성민(y0318sm@gmail.com)
참조: https://github.com/aadil0405/Nvidia-JetRacer-Pro-AI-kit
