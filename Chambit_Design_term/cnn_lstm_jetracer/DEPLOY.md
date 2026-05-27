# cnn_lstm_jetracer — SSH 포팅 & 실행 가이드 (v0.1.0)

PC ↔ Jetson Nano 간 파일 전송, 빌드, 추가 학습, TensorRT 변환,
**실차 자율주행 + MPC 비교 측정**까지 한 번에 따라할 수 있도록 정리한 문서.

이 문서는 `mpc_jetracer/DEPLOY.md` 와 동일한 절차를 공유합니다 — 모터/서보
캘리브레이션 부분은 한 번만 하면 두 컨트롤러 모두에 적용됩니다.

---

## 0. Jetson Nano 1회 세팅 (이미 되어 있으면 skip)

JetPack 4.6 (Ubuntu 18.04, ROS Melodic, Python 3.6, CUDA 10.2) 기준.

```bash
# 0-1) ROS Melodic
sudo sh -c 'echo "deb http://packages.ros.org/ros/ubuntu $(lsb_release -sc) main" \
  > /etc/apt/sources.list.d/ros-latest.list'
sudo apt-key adv --keyserver 'hkp://keyserver.ubuntu.com:80' \
  --recv-key C1CF6E31E6BADE8868B172B4F42ED6FBAB17C654
sudo apt update
sudo apt install -y \
  ros-melodic-ros-base \
  ros-melodic-cv-bridge \
  ros-melodic-image-transport \
  ros-melodic-rqt-image-view \
  ros-melodic-rqt-reconfigure \
  ros-melodic-dynamic-reconfigure \
  ros-melodic-gscam \
  ros-melodic-rosbag
echo "source /opt/ros/melodic/setup.bash" >> ~/.bashrc
source ~/.bashrc

# 0-2) Python3 + 의존 라이브러리
sudo apt install -y python3-pip python3-yaml python3-numpy \
                    libopenblas-base libopenmpi-dev libomp-dev \
                    libjpeg-dev zlib1g-dev libpython3-dev \
                    libavcodec-dev libavformat-dev libswscale-dev

# 0-3) PyTorch + torchvision  (JetPack-matched 휠 — 절대 plain pip 사용 금지!)
#      JetPack 4.6 / Python 3.6 / CUDA 10.2 기준 (다른 버전이면
#      https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048 확인)
cd ~
wget https://nvidia.box.com/shared/static/p57jwntv436lfrd78inwl7iml6p13fzh.whl \
     -O torch-1.8.0-cp36-cp36m-linux_aarch64.whl
sudo pip3 install Cython numpy
sudo pip3 install torch-1.8.0-cp36-cp36m-linux_aarch64.whl

git clone --branch v0.9.0 https://github.com/pytorch/vision torchvision
cd torchvision
export BUILD_VERSION=0.9.0
sudo python3 setup.py install
cd ~

# 0-4) torch2trt (TensorRT FP16 변환용)
git clone https://github.com/NVIDIA-AI-IOT/torch2trt
cd torch2trt && sudo python3 setup.py install --plugins
cd ~

# 0-5) catkin workspace
mkdir -p ~/catkin_ws/src
cd ~/catkin_ws && catkin_make
echo "source ~/catkin_ws/devel/setup.bash" >> ~/.bashrc

# 0-6) JetRacer / JetCam Python 라이브러리
cd ~
git clone https://github.com/NVIDIA-AI-IOT/jetracer
cd jetracer && sudo python3 setup.py install
cd ~
git clone https://github.com/NVIDIA-AI-IOT/jetcam
cd jetcam && sudo python3 setup.py install
cd ~

# 0-7) I2C 권한
sudo usermod -aG i2c $USER
# 로그아웃/재로그인 후
i2cdetect -r -y 1   # 0x40 (PCA9685) 가 보여야 함
```

---

## 1. PC → Jetson 파일 전송

폴더 이름은 **반드시 `cnn_lstm_jetracer`** 로 유지. Jetson 의 홈 디렉토리
(`/home/jetson/`) 에 통째로 떨군다.

### 1-A) VS Code Remote-SSH (가장 편함)

1. PC 에 `Remote - SSH` 확장 설치
2. `F1 → Remote-SSH: Connect to Host…` → `jetson@<JETSON_IP>`
3. 좌측 Explorer → `Open Folder` → `/home/jetson` 열기
4. 로컬 파일 탐색기에서 `cnn_lstm_jetracer` 폴더를 **VS Code 사이드바로 드래그**
5. 자동으로 SFTP 전송됨

### 1-B) FileZilla / WinSCP (GUI)

* `호스트: sftp://<JETSON_IP>` · `포트: 22` · `유저: jetson`
* 좌측(로컬)의 `cnn_lstm_jetracer` 폴더를 우측(원격) `/home/jetson/` 으로 드래그

### 1-C) scp / rsync (CLI)

```bash
# 깔끔 전송
scp -r ./cnn_lstm_jetracer jetson@<JETSON_IP>:~/

# 증분 동기화 (다음 번에 수정한 파일만)
rsync -avz --exclude __pycache__ --exclude '*.pyc' --exclude '__pycache__' \
      ./cnn_lstm_jetracer/ jetson@<JETSON_IP>:~/cnn_lstm_jetracer/
```

### 1-D) GitHub 사전 학습 weight 함께 전송 (필수)

GitHub 코드의 `road_following_model.pth` 파일은 GitHub 저장소에는 *포함되어 있지 않다*
(코드만 공개, weight는 사용자가 직접 학습). 따라서:

옵션 ① — **PC에서 GitHub 노트북으로 직접 학습 후** Jetson 으로 전송:

```bash
# PC 쪽에서 한 번 직접 학습
git clone https://github.com/aadil0405/Nvidia-JetRacer-Pro-AI-kit ~/jetracer_ref
# (jupyter 로 interactive_regression.ipynb 실행 → road_following_model.pth 저장)
scp ~/jetracer_ref/road_following_model.pth \
    jetson@<JETSON_IP>:~/cnn_lstm_jetracer/models/road_following_model.pth
```

옵션 ② — **이 패키지의 `train_cnn_lstm.py` 로 데이터부터 학습** (옵션 ①의 의존성 없음):

```bash
# Jetson 에서 (10번 §학습 절차 참고)
rosrun cnn_lstm_jetracer train_cnn_lstm.py \
    --data ~/cnn_lstm_jetracer/data/road_following_A \
    --epochs 30 --out ~/cnn_lstm_jetracer/models/road_following_model.pth
```

옵션 ③ — **이미 학습된 ResNet18 weight** 가 있다면 그대로 사용 가능 (torchvision
의 표준 ResNet18 state_dict 형식이면 됨).

---

## 2. Jetson 에서 빌드

```bash
ssh jetson@<JETSON_IP>          # 또는 모니터 직결
cd ~/cnn_lstm_jetracer
bash setup.sh
```

`setup.sh` 가 자동으로 수행:

1. ROS / Python 의존성 확인 (`torch`, `torch2trt`, `cv2`, `scipy` 등)
   – 없으면 빨강/노랑 메시지로 어떤 명령으로 설치해야 하는지 안내
2. `~/cnn_lstm_jetracer` → `~/catkin_ws/src/cnn_lstm_jetracer` 동기화
3. `chmod +x scripts/*.py cfg/*.cfg`
4. `catkin_make --pkg cnn_lstm_jetracer` + 전체 `catkin_make`
5. 사용법 카드 출력

> **빌드만 다시 하고 싶을 때**:
> ```
> cd ~/catkin_ws && catkin_make --pkg cnn_lstm_jetracer
> source ~/catkin_ws/devel/setup.bash
> ```

---

## 3. 실행 단계 (안전 순서)

> **반드시 3-1 → 3-2 → 3-3 순서로 검증**. 단계 3-1 에서 추론 출력이 의미 있게
> 나오지 않으면 모터는 절대 켜지 마세요.

### 3-1) 카메라 + 추론만 (모터 OFF — 안전 측정)

JetRacer 를 **들어올리거나 받침대 위에 두고** 시작.

```bash
# 터미널 ① — 카메라 + 추론
source ~/catkin_ws/devel/setup.bash
roslaunch cnn_lstm_jetracer infer_only.launch \
    model_type:=cnn \
    model_path:=$HOME/cnn_lstm_jetracer/models/road_following_model.pth

# 터미널 ② — 추론 출력 확인 (필드: steer, thr, cte_est, epsi_est, raw_x, latency_ms, fps, conf)
source ~/catkin_ws/devel/setup.bash
rostopic echo /cnnlstm/debug

# 터미널 ③ — 1Hz 요약 메트릭
rostopic echo /cnnlstm/metrics

# 터미널 ④ — 카메라 원본 영상
rosrun rqt_image_view rqt_image_view /csi_cam_0/image_raw

# 터미널 ⑤ — 슬라이더 튜닝 (Steering / Throttle / Geometry / Safety 그룹)
rosrun rqt_reconfigure rqt_reconfigure
```

**확인 체크리스트**

| 항목 | 정상 범위 |
|---|---|
| `/cnnlstm/debug` index 5 (latency_ms) | ≤ 30 ms (FP16 + TensorRT 라면 < 15 ms) |
| `raw_x` (index 4) | 차선 중앙: ≈ 0 / 좌측 치우침: < 0 / 우측 치우침: > 0 |
| `/cnnlstm/metrics` `fps` | ≥ 15 Hz |
| `conf` (index 7) | 0.05 ~ 0.95 사이 |

만약 latency 가 30ms 를 초과하면:

```bash
# TensorRT FP16 변환 후 다시 실행
rosrun cnn_lstm_jetracer export_tensorrt.py \
    --weights $HOME/cnn_lstm_jetracer/models/road_following_model.pth \
    --out     $HOME/cnn_lstm_jetracer/models/road_following_model_trt.pth

roslaunch cnn_lstm_jetracer infer_only.launch \
    model_type:=cnn \
    model_trt_path:=$HOME/cnn_lstm_jetracer/models/road_following_model_trt.pth
```

### 3-2) 모터/서보 단독 점검 (mpc_jetracer 와 동일)

```bash
# 터미널 ① — 드라이버
source ~/catkin_ws/devel/setup.bash
roslaunch cnn_lstm_jetracer teleop.launch

# 터미널 ② — 키보드 teleop
source ~/catkin_ws/devel/setup.bash
rosrun cnn_lstm_jetracer teleop_node.py
#   w/s  : throttle ± 0.05
#   a/d  : steer    ± 0.05  ('a'=LEFT, 'd'=RIGHT)
#   space: 중립
#   k    : ESC kick test
#   q    : 종료
```

이미 `mpc_jetracer` 로 `deadband_pwm` / `max_pwm` / `kick_pwm` 을 튜닝해 두었다면
이 단계는 건너뛰어도 된다 — 두 패키지의 `jetracer_driver` 는 같은 파라미터를 쓴다.

### 3-3) 전체 자율주행 (CNN 단독)

```bash
# 터미널 ①
source ~/catkin_ws/devel/setup.bash
roslaunch cnn_lstm_jetracer cnnlstm_drive.launch \
    model_type:=cnn \
    model_path:=$HOME/cnn_lstm_jetracer/models/road_following_model.pth

# 터미널 ②  (반드시 별도 터미널 — I2C 안정성)
source ~/catkin_ws/devel/setup.bash
rosrun cnn_lstm_jetracer jetracer_driver.py

# 터미널 ③  (모니터링)
source ~/catkin_ws/devel/setup.bash
rostopic echo /cnnlstm/debug
```

**비상 정지**: 어느 터미널이든 `Ctrl-C` → 모든 노드가 STOP 을 publish 한 뒤 종료.
또한 카메라가 끊기면 `frame_timeout_s` (0.5s) 에 걸려 자동 STOP.

### 3-4) CNN-LSTM 변종 (시계열 학습 후)

```bash
# 학습은 4번 절차 (Jetson 또는 워크스테이션) 참고
roslaunch cnn_lstm_jetracer cnnlstm_drive.launch \
    model_type:=cnn_lstm \
    model_path:=$HOME/cnn_lstm_jetracer/models/cnn_lstm.pth \
    seq_len:=5
```

LSTM은 stateful 단일 스텝 추론을 사용하므로 별도 시퀀스 버퍼링이 필요 없다 —
추론 노드가 hidden state를 콜백 사이에 유지한다.

---

## 4. 추가 학습 (사전 학습 weight 위에 fine-tune)

### 4-1) 데이터 수집

이 패키지가 제공하는 ROS 노드로 추가 학습 데이터를 모은다.

```bash
# 한 번에 한 카테고리 ('apex' = 라벨 클래스, 차선 중심 좌표를 점으로 클릭)
roslaunch cnn_lstm_jetracer collect_data.launch \
    root:=$HOME/cnn_lstm_jetracer/data/road_following_C \
    category:=apex \
    save_size:=224

# 별도 터미널에서 라벨 발행:
#  - x_px, y_px 를 직접 지정 (예: rosbag-replay 후 rqt_image_view + custom plugin)
rostopic pub /jetracer/labelled geometry_msgs/Point "x: 112  y: 156  z: 0"
#  - 또는 'snap' 으로 라벨 없이 저장 (나중에 오프라인에서 라벨링)
rostopic pub /jetracer/collect_cmd std_msgs/String "data: snap"
```

각 jpg는 `<ts>_<x>_<y>_<uuid>.jpg` 형식으로 저장되어 SequenceXYDataset 의 시간순
정렬이 자동으로 보장된다.

### 4-2) 학습 (Jetson 또는 워크스테이션)

워크스테이션(GPU 있는 PC) 에서 학습 → Jetson 으로 weight만 전송하는 것을 권장.

**CNN (GitHub 호환):**

```bash
rosrun cnn_lstm_jetracer train_cnn_lstm.py \
    --data ~/cnn_lstm_jetracer/data/road_following_A \
    --data ~/cnn_lstm_jetracer/data/road_following_B \
    --pretrained ~/cnn_lstm_jetracer/models/road_following_model.pth \
    --epochs 30 --batch-size 8 --lr 1e-4 \
    --out ~/cnn_lstm_jetracer/models/cnn_finetuned.pth \
    --model-type cnn
```

**CNN-LSTM:**

```bash
rosrun cnn_lstm_jetracer train_cnn_lstm.py \
    --data ~/cnn_lstm_jetracer/data/road_following_A \
    --data ~/cnn_lstm_jetracer/data/road_following_B \
    --pretrained ~/cnn_lstm_jetracer/models/road_following_model.pth \
    --model-type cnn_lstm --seq-len 5 \
    --epochs 40 --batch-size 4 --lr 5e-5 \
    --out ~/cnn_lstm_jetracer/models/cnn_lstm.pth
# 데이터가 매우 적으면 --freeze-backbone 으로 LSTM 만 학습
```

학습 결과는 `--out`에 저장되며 epoch별 백업도 `<out>_ep001.pth` … 형태로 남는다.

### 4-3) TensorRT FP16 변환 — *반드시 Jetson 위에서*

```bash
# CNN
rosrun cnn_lstm_jetracer export_tensorrt.py \
    --model-type cnn \
    --weights ~/cnn_lstm_jetracer/models/cnn_finetuned.pth \
    --out     ~/cnn_lstm_jetracer/models/cnn_finetuned_trt.pth

# CNN-LSTM (백본만 TRT 로, LSTM/head는 PyTorch 유지)
rosrun cnn_lstm_jetracer export_tensorrt.py \
    --model-type cnn_lstm \
    --weights ~/cnn_lstm_jetracer/models/cnn_lstm.pth \
    --out     ~/cnn_lstm_jetracer/models/cnn_lstm_trt.pth
```

추론 시 `model_trt_path:=...` 인자로 전달하면 자동으로 TRT 모듈이 로드된다.

---

## 5. MPC vs CNN-LSTM 정량 비교 측정

같은 트랙·같은 조명에서 두 컨트롤러를 번갈아 돌리며 rosbag을 녹화한다.

```bash
# (1) MPC 한 바퀴
roslaunch mpc_jetracer mpc_drive.launch       # 터미널 ①
rosrun  mpc_jetracer  jetracer_driver.py       # 터미널 ②
rosbag record -O lap_mpc.bag \
    /lane/info /mpc/debug /jetracer/cmd /tf    # 터미널 ③

# (2) CNN-LSTM 한 바퀴 (같은 트랙)
roslaunch cnn_lstm_jetracer cnnlstm_drive.launch \
    model_type:=cnn_lstm \
    model_trt_path:=$HOME/cnn_lstm_jetracer/models/cnn_lstm_trt.pth
rosrun  cnn_lstm_jetracer  jetracer_driver.py
rosbag record -O lap_cnnlstm.bag \
    /cnnlstm/debug /jetracer/cmd /tf

# (3) 분석 (PC에서도 가능)
scp jetson@<JETSON_IP>:~/lap_*.bag .
rosrun cnn_lstm_jetracer metrics_compare.py \
    --mpc lap_mpc.bag --cnn_lstm lap_cnnlstm.bag --out compare.csv
```

`metrics_compare.py` 출력 예:

```
========================================================================
  Comparison: MPC vs CNN-LSTM
========================================================================
MPC      (1842 samples)
  latency_ms     mean=18.42  max=29.10   (target ≤ 30)
  cte_m          rms=+0.027 max=+0.061 >5cm=8.2%   (target ≤ 5 cm)
  epsi_rad       rms=+0.094 max=+0.231
  throttle       mean=+0.612
  steer_jerk_rms  1.42 /s
  stop_events     0

CNN-LSTM (1804 samples)
  latency_ms     mean=11.78  max=22.40   (target ≤ 30)
  cte_m          rms=+0.041 max=+0.084 >5cm=18.7%
  epsi_rad       rms=+0.121 max=+0.298
  throttle       mean=+0.658
  steer_jerk_rms  2.05 /s
  stop_events     0
```

> ⚠️ CNN-LSTM 의 `cte_m`, `epsi_rad` 은 단일 카메라 프레임에서 `lookahead_m`,
> `lane_width_m` 기하학적 가정으로 *추정* 한 값이다. MPC 가 출력하는
> `cte_m`/`epsi_rad` 도 lane_detection_node 의 폴리피팅에서 산출된 추정값임을
> 감안하면, 두 추정치는 같은 단위·같은 스케일에서 비교 가능한 KPI로 사용한다.
> *진짜 ground-truth CTE 가 필요한 실험* (예: 외란 robustness 검증) 에는
> 별도의 위치 측정 시스템(예: ArUco 마커 + 천장 카메라) 이 필요하다.

---

## 6. 원격 모니터링 (PC ↔ Jetson)

```bash
# Jetson 쪽
export ROS_IP=$(hostname -I | awk '{print $1}')
export ROS_MASTER_URI=http://$ROS_IP:11311
# → roscore 는 cnnlstm_drive.launch 안에서 자동 시작

# PC 쪽
export ROS_MASTER_URI=http://<JETSON_IP>:11311
export ROS_IP=<PC_IP>
rostopic list
rosrun rqt_image_view rqt_image_view /csi_cam_0/image_raw
rosrun rqt_reconfigure rqt_reconfigure
rostopic echo /cnnlstm/debug
```

---

## 7. 트러블슈팅 체크리스트

| 증상 | 원인 / 조치 |
|---|---|
| `import torch` 실패 | JetPack 4.6 wheel 미설치. 0-3 절차 다시 |
| `from torch2trt import torch2trt` 실패 | torch2trt 미설치. 0-4 절차 |
| `model_path` 가 비어있다 / 파일 없다는 로그 | `~/cnn_lstm_jetracer/models/road_following_model.pth` 가 실제로 존재하는지 확인 |
| 추론 결과가 random 인 듯 (raw_x 가 큰 노이즈) | 사전 학습 weight 가 random ResNet18 (학습 안 됨) → 4-2 추가 학습 수행 |
| latency 가 30ms 초과 | TensorRT 변환 (4-3) 후 `model_trt_path` 사용 |
| FPS 가 10 Hz 미만 | 카메라 FPS 가 낮거나 USB 카메라 사용. CSI 카메라 + gscam 사용 권장 |
| 차가 한쪽으로 미끄러지듯 회전 | `steer_bias` 보정. 그래도 해결 안 되면 데이터 라벨 좌우 대칭 부족 → `--random-hflip` 가 켜져있는지 확인 |
| 코너에서 오버슛 | `v_max` ↓ / `v_min` ↓ / `steer_pen` ↑ |
| 직선에서 떨림 | `steer_alpha` ↓ (0.55→0.4), `steer_rate` ↓ |
| MPC와 비교했을 때 cte_m 이 너무 다르다 | 두 패키지의 `lookahead_m` / `lane_width_m` 가 동일한지 확인 |
| 모터/서보 동작 이슈 | `mpc_jetracer/DEPLOY.md` 의 §3-2 트러블슈팅과 동일 절차 |

---

## 8. 디렉토리/실행 요약 카드

```
세팅(1회):  bash setup.sh
빌드:       (setup.sh 가 catkin_make 까지 수행)
source:     source ~/catkin_ws/devel/setup.bash

데이터수집: roslaunch cnn_lstm_jetracer collect_data.launch
            + rostopic pub /jetracer/labelled geometry_msgs/Point ...

학습:       rosrun cnn_lstm_jetracer train_cnn_lstm.py
              --data ... --pretrained road_following_model.pth
              --out cnn_finetuned.pth --model-type cnn

TRT변환:    rosrun cnn_lstm_jetracer export_tensorrt.py
              --weights cnn_finetuned.pth --out cnn_finetuned_trt.pth

측정전용:   roslaunch cnn_lstm_jetracer infer_only.launch
            + rostopic echo /cnnlstm/debug

모터점검:   roslaunch cnn_lstm_jetracer teleop.launch
            (별도) rosrun cnn_lstm_jetracer teleop_node.py

자율주행:   roslaunch cnn_lstm_jetracer cnnlstm_drive.launch
              model_type:=cnn  model_path:=...road_following_model.pth
            (별도) rosrun cnn_lstm_jetracer jetracer_driver.py

비교분석:   rosrun cnn_lstm_jetracer metrics_compare.py
              --mpc lap_mpc.bag --cnn_lstm lap_cnnlstm.bag

원격:       export ROS_MASTER_URI=http://<JETSON_IP>:11311
            export ROS_IP=<PC_IP>
긴급정지:   Ctrl-C   (모든 노드가 종료 시 STOP 자동 발행)
```

문서 끝.
