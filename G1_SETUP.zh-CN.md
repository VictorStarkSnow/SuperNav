# 宇树 G1-29DOF 接入

## 网页

- http://localhost:8765/g1.html
- 局域网：http://192.168.110.221:8765/g1.html
- 完整走廊：[G1 完整路线](http://localhost:8765/g1.html?run=26c73a17175c497eb704a550f8aba1c3)
- 箱体绕行：[G1 绕障](http://localhost:8765/g1.html?run=3813f7603b7e46f883a8f9fbcc191204)

首页和 Go2/G1 页面可互相切换。G1 有独立的运行状态、录像和数据目录；Go2 功能保留。

在地图选择目标，或输入 Habitat X/Z 坐标，预览路径后运行。可添加最多 4 个 40×40×60 cm 的已知静态箱体；可停止执行/渲染。完成后提供高斯合成回放、拖动/倍速、29 个关节的同步状态和历史录像。

## 已验证结果

| 测试 | 实际路程 | 仿真时间 | 终点误差 | 最大机身倾斜 |
|---|---:|---:|---:|---:|
| 完整走廊、多次转弯 | 46.367 m | 147.394 s | 0.200 m | 3.635° |
| 实体箱体绕行 | 7.671 m | 25.740 s | 0.200 m | 3.189° |

绕障记录无箱体接触，机身中心到箱体表面的最小水平距离约 0.537 m。两条路线的左右脚均经历接触/离地；29 路力矩均在模型限制内，完整路线最大采样力矩 44.973 N·m。平地策略检查 30 s 内移动约 9.06 m，最大倾斜 2.162°。

报告：`data/g1/navigation-validation.json`、`flat-validation.json`、`browser-validation.json`。完整/绕障高斯录像分别 1474 / 258 帧，每帧对应一条实际关节状态。浏览器验证了播放、跳转 70 s、状态同步和路径预览，零 JavaScript 错误。Go2/G1/原 Habitat 导航互斥，另一个仿真运行时启动请求返回 409。

这些是实测路径验证，不能据此保证每个任意绿色点均能成功到达。规划不连通会拒绝，执行中跌倒/受阻/超时会保留失败状态和日志。

## 官方模型与策略

与 Go2 使用的社区权重不同，G1 使用宇树官方仓库自带资产：

- 模型：`third_party/unitree_mujoco/unitree_robots/g1/g1_29dof.xml`。
- 策略：`third_party/unitree_rl_lab/deploy/robots/g1_29dof/config/policy/velocity/v0/exported/policy.onnx`。
- 导出配置：同目录 `params/deploy.yaml`。

29 自由度，保留官方模型的自身碰撞、关节限位和力矩上限。没有新增支撑、固定机身或逐帧设置机身位置来完成行走。官方模型的碰撞几何仅重新分组/命名以用于前景渲染与接触统计，模型惯量和关节定义保留。

策略由 ONNX Runtime CPU 执行，输入 `[1,480]`，输出 `[1,29]`。输入依次为角速度、投影重力、速度指令、相对关节位置、关节速度、上次动作；每项保留 5 帧，按“先拼该项的历史，再拼下一项”组织，与官方 C++ ObservationManager 一致。严格使用 `joint_ids_map` 映射策略顺序和 SDK/执行器顺序，PD 刚度/阻尼来自导出 YAML。

MuJoCo 500 Hz，策略 50 Hz；动作比例 0.25。G1 导出策略的 yaw 命令范围只有 ±0.2 rad/s。导航采用机身坐标下的前进/侧向速度共同跟踪路线，同时缓慢调整朝向；所有速度指令保持在官方导出范围内。到 20 cm 目标范围即结束本次仿真。

## 场景与画面

复用现有走廊导航候选图及已经构建的扫描碰撞棱柱，加载独立的 G1 全场景模型。扫描源、网格简化误差和缺测边界见 `GO2_SETUP.zh-CN.md`。该 NavMesh 不是针对 G1 全身包络重新烘焙的专用模型；当前场景中的整条路线与绕障已由 G1 实际动力学验证，未验证其他场景的低矮通道。

机器人轨迹由 MuJoCo 计算。使用 G1 实际机身位置/朝向生成第三人称跟随相机，机器人前景 RGB/深度来自 MuJoCo，背景 RGB 来自 Habitat-GS，扫描 Mesh 深度用于遮挡合成。相机距离按 G1 身高调整，前景不会复用 Go2 网格。此相机不是实机传感器标定；目前是执行结束后的合成回放，未合成地面投影阴影。

当前为已知地图/已知静态箱体导航，未包含未知移动物体在线感知、VLM 决策、手部操作或 SDK2/DDS 真机接入。

## 独立环境与复现

环境 `/home/xle/miniconda3/envs/supernav-g1` 从已有 `supernav-go2` clone，复用依赖和包缓存，未重装 PyTorch/CUDA。G1 使用 ONNX Runtime；高斯渲染继续复用 `habitat-gs`。包清单在 `data/g1/requirements.lock.txt` 和 `environment.yml`，仓库 commit 与模型/权重哈希在 `provenance.json`。

在 `/home/xle/project/SuperNav` 中：

```bash
# 平地验证官方行走策略
OPENBLAS_NUM_THREADS=1 /home/xle/miniconda3/envs/supernav-g1/bin/python scripts/local/smoke_g1.py

# 仅在模型需要重建时运行，复用 data/go2/full.xml 的场景碰撞资产
/home/xle/miniconda3/envs/supernav-g1/bin/python scripts/local/prepare_g1.py

# 完整走廊动力学检查
OPENBLAS_NUM_THREADS=1 /home/xle/miniconda3/envs/supernav-g1/bin/python scripts/local/navigate_g1.py --route data/go2/full-route.json --out data/g1/manual-test

# 独立渲染步骤
MUJOCO_GL=egl /home/xle/miniconda3/envs/supernav-g1/bin/python scripts/local/render_go2_foreground.py --robot g1 --out data/g1/manual-test
/home/xle/miniconda3/envs/habitat-gs/bin/python scripts/local/render_go2_gaussians.py --out data/g1/manual-test
```

`render_go2_*` 是沿用名称的共享渲染器，`--robot g1` 选择 G1 模型。网页使用 `scripts/local/g1_worker.py` 串联规划、物理、渲染和发布，并清理可重建的临时前景图像。

API：`GET /api/g1/layout|status|recordings`；`POST /api/g1/plan|run|cancel`。POST 示例 `{"goal":[1,-20],"obstacles":[{"center":[-2,-19.7]}]}`。

服务：`systemctl --user status supernav-web`。停止/启动仍由用户级 systemd 管理。相关规划、媒体、机器人路由和网页回归测试共 32 项通过。

## 仿真过程中的机载高斯画面（2026-11-03）

打开 `/g1.html` 并运行目标后，页面的“实时胸部相机”在导航期间持续更新。
每次导航运行启动一个常驻 Habitat-GS 子进程，场景只加载一次；运行结束、取消或异常后释放。
这不是跨任务永久占用 GPU 的服务。原有完成后生成的第三人称 MP4 与历史记录继续保留。

- 物理 500 Hz、步态策略 50 Hz；每 0.1 秒仿真时间同步生成一次相机观测。
- 虚拟胸部相机绑定 `torso_link`，局部偏移 `[0.16, 0, 0.25]` 米，向躯干 +X 观察；
  640×360，垂直视场 55°。保留躯干俯仰、横滚、偏航，不做第三人称稳像；未模拟真实相机标定与噪声。
- MuJoCo 渲染机器人/箱体 RGB、深度和掩码；Habitat-GS 渲染背景 RGB，扫描 Mesh 提供遮挡深度。
- 每帧完成后才继续物理推进，保证姿态与图像对应。10 Hz 是仿真时间采样率，不承诺墙钟实时速度。
- 网页约每 150 ms 拉取最新观测，可能跳过中间帧，不积压历史帧。
- `/g1-data/<run_id>/live.json` 是原子发布的观测：同一帧的 JPEG data URL、序号、仿真时间、
  qpos、相机位置/旋转及渲染耗时。`live.jpg` 提供方便查看的最新图像，跨两次 HTTP 请求不保证同一帧。
- `live-timing.jsonl` 在运行目录保存各帧位姿与耗时，`live-renderer.log` 保存高斯进程日志。
- 当前依然由已知地图规划导航，**相机图像尚未输入 SuperNav/VLM 控制策略**；新增观测接口为下一步闭环提供数据。

实现：`scripts/local/g1_live.py`（相机与同步客户端）、`g1_live_renderer.py`（常驻高斯渲染）、
`navigate_g1.py`（采样）、`g1_worker.py`（运行编排）。复用现有独立环境，无新增 CUDA/Torch 安装。
