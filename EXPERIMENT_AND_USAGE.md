# DeskMate 实验完整记录与离线 / 热点操作指南

## 一、系统当前已定型配置（2026-12-10）

- **固件与硬件**：
  - Romi 固件签名 `0xD8`（支持连续 50 Hz 舵机/轮速指令 `steer`，且支持 `lift up` 后发送 `gripper = 0` 停发夹爪 PWM 被动保持）。
  - Pi 电源隔离已完成（Romi `5V -> RPISHDN` 跳线，Pi 由 USB-C 充电宝独立供电），运行中 `vcgencmd get_throttled` 稳定为 `0x0`。
  - 相机为 Intel RealSense D435（彩色 `424x240@15fps`，对齐深度 `480x270@15fps`），默认针对 **20 mm 深蓝杯** 标定。
- **Pi 端关键标定参数（`/home/edison/deskmate-demo/calibration.json`）**：
  - 臂/腕/爪位姿：`lift_down_us = 1680`、`lift_up_us = 1850`、`pitch_pickup_us = 1700`、`pitch_up_us = 2000`、`gripper_open_us = 550`（`102 ADC`）、`gripper_close_limit_us = 1300`、`contact_gap_adc = 80`。
  - 视觉与接近：`hsv_lower = [58, 80, 18]`、`hsv_upper = [125, 255, 255]`、`roi = [0, 0.25, 1, 1]`、`min_fill = 0.30`、`single_target = True`。
  - 运动参数：`search_pwm = 62`、`pwm = 100`、`fast_pwm = 140`、`check_z_m = 0.29`、`handoff_z_m = 0.255`、`handoff_cam_x_m = 0.041`、`lateral_tolerance_m = 0.011`、`final_approach_s = 0.7`、`final_pwm = 80`。
- **开机自启服务**：
  - systemd 服务 `deskmate-pickup.service`（开机自启）：
    `ExecStart=/usr/bin/python3 -Bu /home/edison/deskmate-demo/vision_pickup.py --config calibration.json --wait-button`
  - 服务启动后默认监听 `0.0.0.0:8080`，并轮询 Romi Button A。

---

## 二、完整实验与调试记录

### 1. 运动顺畅度与 50 Hz 连续闭环重构
- **问题现象**：早期分段 `visual_approach` 每走一段就刹车停稳再阻塞采 5 帧，整车一顿一顿；停稳后到闭爪之间静止等待过久。
- **解决方案**：
  - 在 `timed_pickup.py` 为 `count_drive` 增加 `on_tick`、`brake_s` 与 `tail_s` / `tail_pwm` 参数。
  - 在 `vision_pickup.py` 实现单段连续 50 Hz `continuous_approach`：全程以陀螺仪维持直行航向，同时在后台用 D435 平滑微调航向角与剩余距离。
  - 远距自动加速到 `fast_pwm = 140`，接近目标时平滑减速至 `pwm = 100`。

### 2. 近距交接、`target_clipped` 与 `0.7 s` 慢速盲走抓取
- **问题现象**：接近杯子后出现 `Starting pose drifted before pickup: (426, 409, 108) to (433, 423, 107)` 意外停机，且近距杯子下沿碰框会在界面显示 `target_clipped`。
- **原因与修复**：
  - 开局下垂归位（`Startup_reset`）原只等待 `0.40 s` 就采样初值，机械臂尚未升稳即被锁定，行进中回升或晃动超过 `12 ADC` 容差触发保护停机。现改为归位后先稳定 `0.45 s` 再采样 `0.25 s`，并将行进姿态容差放宽至 `25 ADC`。
  - `deskvision.py` 在 `single_target=True` 模式下放行仅触及图像底边的目标，不再误报 `target_clipped`。
  - 当距离进入 `check_z_m = 0.29 m` 进行一次横向偏置检查后，不再依赖摄像头；到达 `handoff_z_m = 0.255 m` 后**不停车直接转入 `final_pwm = 80` 的 `0.7 s` 慢速陀螺仪盲走**，随后立即闭爪。

### 3. 夹持策略优化（接触不空抓、回退不挤压）
- **问题现象**：
  - 当 `contact_gap_adc` 未配置（默认 35）时，电位器在 `720–788 us` 小幅抖动导致半空误触发“接触”，空爪返航；
  - 将 `ease_grip` 改为小回退 `(12, 22) us` 后夹持过紧，且某次深夹（`266 -> 247 ADC`）差 1 ADC 触及 `-18 ADC` 稳定下限报错。
- **解决方案**：
  - Pi `calibration.json` 设置 `contact_gap_adc = 80`（必须明显超过张开位 + 80 ADC 且复核不回落才判接触）。
  - `ease_grip` 恢复 `(38, 50, 62) us` 回退并放宽判定为 `relaxed <= observed - 2`（先撤掉最后一步未移动的 `+34 us` 挤压脉宽，刚检测到 `>= 2 ADC` 泄压即停，既不继续挤压也不退后张开），同时 `lower` 下限容差放宽到 `-35 ADC`（且始终保持 `>= open_adc + 30`）。
  - `Lift_up` 到位后通过 D8 固件发送 `gripper = 0` 停发夹爪 PWM，依靠齿轮被动锁紧完成返航。

### 4. 腕部后仰角（`pitch_up_us`）标定
- 在 Pi 上安全步进实测：`1700 us -> 421 ADC`、`1900 us -> 464 ADC`、`2000 us -> 492 ADC`、`2200 us -> 546 ADC`、`2300 us -> 582 ADC`（`2350 us` 接近机械限位）。
- 先设为 `2250 us` 验证后发现仰角偏大，最终按用户要求减半定型为 **`pitch_up_us = 2000`**（约 `492 ADC`），既清晰抬起杯底防刮地，又不过度后仰。

### 5. 实机与回归测试结果
- **离线实机**：按 Button A 已跑通完整视觉搜寻 → 居中 → 50 Hz 连续逼近 → 0.7 s 慢速抓取 → 抬腕升臂 → 断爪 PWM → 掉头返航 → 降臂开爪放杯 → 倒退收尾（`button_attempts.log` 记录 `DONE: vision pickup stopped`）。
- **单元测试**：`test_deskauto.py` 全部 **34 项**自动化回归测试覆盖视觉分割、`single_target`、连续加速/减速与无停顿 `0.7 s` 慢速尾段、`ease_grip` 防挤压回退、开机自归位与 Button A 调度。

---

## 三、日常操作方式（完全离线 & 热点实时监控）

### 1. 完全离线运行（不需要任何电脑或 Wi-Fi）
1. **开机上电**：
   - 先确认充电宝已接好 Pi 的 USB-C，开启充电宝和 Romi 电池电源。
   - 等待约 **20–30 秒** 让 Pi 启动完成并自动运行 `deskmate-pickup.service`（首次启动时 D435 与 Nano 会自动就绪）。
2. **摆放与触发**：
   - 把机械臂和车放到平整开阔桌面，周围留出掉头空间，将深蓝杯放在任意方向约 `30–90 cm` 处。
   - **按一次 Romi 主板上的 Button A**，小车即自动完成：
     `开爪归位 -> 360° 平滑搜寻居中 -> 50 Hz 连续逼近 -> 0.7 s 慢速直进 -> 轻柔抓取 -> 抬腕升臂 -> 停爪 PWM -> 掉头返航回原点 -> 放下杯子并倒退 1 s`。
3. **连续测试**：
   - 每轮结束后服务会自动回到 `Ready` 状态，无需重启；重新放好杯子再按一次 **Button A** 即可开始下一轮。
4. **关机顺序**：
   - 确认小车停稳后，如有必要先通过 SSH 执行 `sudo poweroff` 再断充电宝，最后关闭 Romi 电池电源。

### 2. Pi 连上电脑热点时：直接浏览器看摄像头与状态
**是的，不需要 SSH 隧道、也不用敲任何命令行！**

因为 `deskmate-pickup.service` 已经开机自启并默认绑定在 `0.0.0.0:8080`：
1. 打开电脑的移动热点（让树莓派自动连上该热点）。
2. 在电脑浏览器直接访问树莓派在热点下的 IP 端口 `8080`，例如当前热点 IP 为：
   - **`http://192.168.137.192:8080/`**
3. 页面上可以直接实时看到：
   - **左侧**：D435 实时彩色画面 + 目标识别框与中心十字准星；
   - **右侧**：当前阶段（`Ready` / `Searching` / `Aligning` / `Final approach` / `Contact` / `Returning` / `Complete` / `Stopped`）、目标深度 `Depth Z` 与横向偏移、机器人估计里程与航向角，以及最近 8 条事件记录。
4. **提示**：
   - 如果某次电脑重启热点后 Windows 给 Pi 分配了新 IP（不再是 `.192`），打开 Windows「移动热点」设置页查看已连接设备中 Pi 的新 IP，把地址栏换成 `http://<新IP>:8080/` 即可；或在 `arp -a` 中查找 MAC `d8-3a-dd-7e-3c-9a` 对应的 IP。
   - 若需要修改程序或查看底层日志，可通过 SSH 连接：
     - 查看运行日志：`tail -n 30 ~/deskmate-demo/button_attempts.log`
     - 查看服务状态：`systemctl status deskmate-pickup.service`
     - 重启服务：`sudo systemctl restart deskmate-pickup.service`
