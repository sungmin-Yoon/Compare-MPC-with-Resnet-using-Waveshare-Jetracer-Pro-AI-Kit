# mpc_jetracer — SSH 포팅 & 실행 가이드 (v0.2.0)

PC ↔ Jetson Nano 간 파일 전송, 빌드, 실차 자율주행을 띄우기까지
한 번에 따라할 수 있도록 정리한 문서. **순서를 그대로 따라하면**
모터가 ESC 데드밴드에 걸려서 안 굴러가던 v0.1 의 문제가 해결된다.

---

## 0. Jetson Nano 1회 세팅 (이미 되어 있으면 skip)

JetPack 4.6 (Ubuntu 18.04, ROS Melodic) 기준.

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
  ros-melodic-gscam
echo "source /opt/ros/melodic/setup.bash" >> ~/.bashrc
source ~/.bashrc

# 0-2) Python3 + 의존 라이브러리
sudo apt install -y python3-pip python3-yaml python3-numpy
pip3 install --user scipy

# 0-3) catkin workspace
mkdir -p ~/catkin_ws/src
cd ~/catkin_ws && catkin_make
echo "source ~/catkin_ws/devel/setup.bash" >> ~/.bashrc

# 0-4) JetRacer Python 라이브러리 (NvidiaRacecar)
cd ~
git clone https://github.com/NVIDIA-AI-IOT/jetracer
cd jetracer && sudo python3 setup.py install

# 0-5) I2C 권한
sudo usermod -aG i2c $USER
# 로그아웃/재로그인 후
i2cdetect -r -y 1   # 0x40 (PCA9685) 가 보여야 함
```

---

## 1. PC → Jetson 파일 전송 (드래그앤드롭 OK)

폴더 이름은 **반드시 `mpc_jetracer`** 로 유지. Jetson 의 홈 디렉토리
(`/home/jetson/`) 에 통째로 떨군다.

### 1-A) VS Code Remote-SSH (가장 편함)

1. PC 에 `Remote - SSH` 확장 설치
2. `F1 → Remote-SSH: Connect to Host…` → `jetson@<JETSON_IP>`
3. 좌측 Explorer → `Open Folder` → `/home/jetson` 열기
4. 로컬 파일 탐색기에서 `mpc_jetracer` 폴더를 **VS Code 사이드바로 드래그**
5. 자동으로 SFTP 전송됨

### 1-B) FileZilla / WinSCP (GUI)

* `호스트: sftp://<JETSON_IP>` · `포트: 22` · `유저: jetson`
* 좌측(로컬)의 `mpc_jetracer` 폴더를 우측(원격) `/home/jetson/` 으로 드래그

### 1-C) Ubuntu Nautilus (Files)

* 주소창에 `sftp://jetson@<JETSON_IP>/home/jetson/` 입력
* 파일 매니저 두 개 열어서 좌→우 드래그

### 1-D) scp / rsync (CLI)

```bash
# 깔끔 전송
scp -r ./mpc_jetracer jetson@<JETSON_IP>:~/

# 증분 동기화 (다음 번에 수정한 파일만)
rsync -avz --exclude __pycache__ --exclude '*.pyc' \
      ./mpc_jetracer/ jetson@<JETSON_IP>:~/mpc_jetracer/
```

### 1-E) Git (선택)

```bash
# PC 에서 push 후 Jetson 에서 pull
git clone git@github.com:<your-account>/mpc_jetracer.git ~/mpc_jetracer
```

---

## 2. Jetson 에서 빌드

```bash
ssh jetson@<JETSON_IP>          # 또는 모니터 직결
cd ~/mpc_jetracer
bash setup.sh
```

`setup.sh` 가 자동으로 수행:

1. ROS / Python 의존성 확인 (`scipy`, `opencv-python` 등)
2. `~/mpc_jetracer` → `~/catkin_ws/src/mpc_jetracer` 동기화
3. `chmod +x scripts/*.py cfg/*.cfg`
4. `catkin_make --pkg mpc_jetracer` + 전체 `catkin_make`
5. 사용법 카드 출력

실패 시 빨강/노랑 로그가 표시되니 그 메시지대로 조치.

> **빌드만 다시 하고 싶을 때**:
> ```
> cd ~/catkin_ws && catkin_make --pkg mpc_jetracer
> source ~/catkin_ws/devel/setup.bash
> ```

---

## 3. 실행 단계 (안전 순서)

> **반드시 3-1 → 3-2 → 3-3 순서로 검증**. 단계 3-1 에서 차선 검출이 안정되지
> 않으면 모터는 절대 켜지 마세요.

### 3-1) 차선 인식만 (모터 OFF — 안전 튜닝)

JetRacer 를 **들어올리거나 받침대 위에 두고** 시작.

```bash
# 터미널 ① (Jetson)
source ~/catkin_ws/devel/setup.bash
roslaunch mpc_jetracer lane_only.launch

# 터미널 ② (Jetson 또는 PC, 원격 모니터링)
source ~/catkin_ws/devel/setup.bash
rosrun rqt_image_view rqt_image_view /lane/debug_img
rosrun rqt_image_view rqt_image_view /lane/binary

# 터미널 ③ (HSV/BEV 슬라이더)
rosrun rqt_reconfigure rqt_reconfigure
```

**튜닝 순서**

1. **`BEV` 그룹** → `bev_top_y`, `bev_top_width` 조절해 두 차선이 BEV 전체에 가득 차도록.
   - 카메라가 좌/우로 기울었으면 `bev_asym_top`, `bev_asym_bot` 으로 보정.
2. **`HSV_Filter` 그룹** → 트랙 조명에 맞춰 조절. 주황 차선이 다른 색까지
   포함하지 않도록 `s_min` 을 90~110, `h_max` 를 18~25 사이에서 미세조정.
3. **흰점선** 이 잡히면 → `white_s_max` 를 60~70, `white_v_min` 을 150~180
   사이로 조정. (`/lane/binary` 에서 흰점선 완전히 사라질 때까지)
4. **`Geometry`** → 차량을 트랙 중앙에 놓고:
   - `CTE` 값이 ±2 cm 이내인지 확인.
   - 자로 측정한 트랙 폭을 `lane_width_m` 에 입력.
   - 카메라 시야 끝의 실제 거리를 `view_depth_m` 에 입력.
5. **`Filter`** → `dilate_vertical` 을 5~11 로 조절해 **점선 주황이 한 차선처럼**
   연결되어 보일 때까지.
6. 좌·우 차선 base 점 (debug 의 초록·빨강 dot) 이 **양쪽 모두** 안정적으로
   잡힐 때까지 반복. 우측 차선이 약하면 `bev_asym_top` 양수 방향 (오른쪽 더 보기)
   으로 1~3 px 씩 이동.

### 3-2) 모터/서보 단독 점검 (차선 OFF)

```bash
# 터미널 ① — 드라이버
source ~/catkin_ws/devel/setup.bash
roslaunch mpc_jetracer teleop.launch

# 터미널 ② — 키보드 teleop
source ~/catkin_ws/devel/setup.bash
rosrun mpc_jetracer teleop_node.py
#   w/s  : throttle ± 0.05
#   a/d  : steer    ± 0.05  ('a'=LEFT, 'd'=RIGHT)
#   space: 중립
#   k    : ESC kick test (1초 동안 throttle=0.10)
#   q    : 종료
```

**점검 체크리스트**

| 동작 | 확인 |
|---|---|
| `w` 를 0.1, 0.2, 0.3 까지 천천히 올림 | 부드러운 가속, 떨림/돌발 회전 없음 |
| 같은 throttle 에서 정지 → 다시 출발 | `kick_pwm` 으로 한 번에 출발 |
| `a` / `d` | 서보가 LEFT / RIGHT 로 정확히 회전 |
| `space` | 즉시 정지 |
| `k` (kick test) | 모터가 정확히 1초 동안 도는지 |

**문제 대처**

- 0.0~0.1 throttle 에서 안 굴러가면 → `deadband_pwm` 을 0.02 씩 ↑
  (rosparam 으로 즉시 변경: `rosparam set /jetracer_driver/deadband_pwm 0.20`,
  드라이버 재실행 필요)
- 0.5 throttle 에서 너무 빠르면 → `max_pwm` 을 0.30 까지 ↓
- 첫 출발이 안 되면 → `kick_pwm` 0.50, `kick_ms` 120 까지 ↑
- 좌우가 반대로 회전하면 → `~steer_scale := -1.0` (teleop.launch 의 주석 해제)
  ※ `steer_invert` 는 건드리지 않음.

### 3-3) 전체 자율주행

```bash
# 터미널 ①
source ~/catkin_ws/devel/setup.bash
roslaunch mpc_jetracer mpc_drive.launch

# 터미널 ②  (반드시 별도 터미널 — I2C 안정성)
source ~/catkin_ws/devel/setup.bash
rosrun mpc_jetracer jetracer_driver.py

# 터미널 ③  (모니터링)
source ~/catkin_ws/devel/setup.bash
rosrun rqt_image_view rqt_image_view /lane/debug_img
rostopic echo /mpc/debug
```

**비상 정지**: 어느 터미널이든 `Ctrl-C` → 모든 노드가 STOP 을 publish 한 뒤 종료.

차량이 코스를 벗어나면 자동으로 `cmd_timeout` (0.5 s) 또는 `lost_limit`
(25 프레임) 에 걸려 STOP.

---

## 4. 원격 모니터링 (PC ↔ Jetson)

같은 LAN 에 있어야 함. Jetson IP 는 `hostname -I` 로 확인.

```bash
# Jetson 쪽 (Master)
export ROS_IP=$(hostname -I | awk '{print $1}')
export ROS_MASTER_URI=http://$ROS_IP:11311
# → roscore 는 mpc_drive.launch 안에서 자동 시작됨

# PC 쪽
export ROS_MASTER_URI=http://<JETSON_IP>:11311
export ROS_IP=<PC_IP>                 # PC 가 같은 LAN 안에서 받은 IP
rostopic list                          # 토픽이 보이면 OK
rosrun rqt_image_view rqt_image_view /lane/debug_img
rosrun rqt_reconfigure rqt_reconfigure
```

매번 입력하기 귀찮으면 `~/.bashrc` 끝에 두 줄을 추가하면 됨.

---

## 5. CNN-LSTM 비교 실험을 위한 로그 수집

```bash
# 트랙 한 바퀴 도는 동안 기록 (Jetson 에서)
rosbag record -O lap_mpc.bag /lane/info /mpc/debug /jetracer/cmd

# 종료 후 PC 로 가져와 분석
scp jetson@<JETSON_IP>:~/lap_mpc.bag .
rqt_bag lap_mpc.bag
rostopic echo -b lap_mpc.bag /mpc/debug -p > lap_mpc.csv
```

분석 지표 (계획서 §6 / 7 항)

- **latency_ms** (`/mpc/debug[5]`) — MPC solve 시간. 목표 ≤ 30 ms.
- **cte** (`/mpc/debug[2]`) — RMS · MAX · |cte| > 5 cm 비율.
- **steer_norm** (`/mpc/debug[0]`) — 변화율 (떨림 정량화).

---

## 6. 트러블슈팅 체크리스트

| 증상 | 원인 / 조치 |
|---|---|
| `roslaunch` 시 *cannot launch [csi_camera.launch]* | jetracer 패키지 미설치 → `use_gscam:=false` 로 자체 camera_node 사용 |
| `/lane/info` 가 안 나옴 | `rostopic hz /csi_cam_0/image_raw` 로 카메라부터 확인. nvargus 죽었으면 `sudo systemctl restart nvargus-daemon` |
| `rqt_reconfigure` 에 노드 안 보임 | `rosnode list` 로 `lane_detection_node` 살아있는지 |
| 모터 굉음만 / 안 굴러감 | `deadband_pwm` 부족. teleop 에서 `w` 를 0.05 씩 올려 임계 PWM 찾고, `~deadband_pwm` 그 값으로 설정 |
| 모터가 멈췄다가 갑자기 튐 | `kick_pwm` 너무 크거나 `kick_ms` 너무 김. 0.40 / 60 부터 시작 |
| 같은 trottle 인데 들쭉날쭉 | `thr_rate` 0.06→0.03 으로 더 부드럽게 |
| 직선에서 떨림 | `R_dsteer` ↑ (20→35), `poly_ema_alpha` ↓ (0.55→0.40) |
| 곡선에서 오버슛 | `Q_cte` ↑, `Qf_cte` ↑, `v_max` ↓ |
| **우측 차선이 디버그에 안 보임** | (1) `bev_asym_top` +2~+6 px (2) `bev_top_width` ↑ (3) `dilate_vertical` 7→11 (4) `min_blob_area` 60→40 |
| 흰 점선이 잡힘 | `s_min` ↑, `white_s_max` ↓, `white_v_min` ↓ |
| MPC latency > 30 ms | `horizon` 8→6, `max_iter` 25→12, `ftol` 1e-4→5e-4 |
| 차선 잠깐 끊기면 정지 | `Filter` 그룹 `lost_limit` ↑ (12→25) |
| 차가 한쪽으로 미끄러짐 (서보 트림) | `~steering_offset` 을 `-0.05~+0.05` 사이에서 미세조정 |

---

## 7. 디렉토리/실행 요약 카드

```
세팅(1회):  bash setup.sh
빌드:       (setup.sh 가 catkin_make 까지 수행)
source:     source ~/catkin_ws/devel/setup.bash

튜닝:       roslaunch mpc_jetracer lane_only.launch
            + rosrun rqt_reconfigure rqt_reconfigure

모터점검:   roslaunch mpc_jetracer teleop.launch
            (별도) rosrun mpc_jetracer teleop_node.py

자율주행:   roslaunch mpc_jetracer mpc_drive.launch
            (별도) rosrun mpc_jetracer jetracer_driver.py

로그 녹화:  rosbag record /lane/info /mpc/debug /jetracer/cmd
원격:       export ROS_MASTER_URI=http://<JETSON_IP>:11311
            export ROS_IP=<PC_IP>
긴급정지:   Ctrl-C   (모든 노드가 종료 시 STOP 자동 발행)
```

문서 끝.
