# Go2 / G1 走廊仿真与实时高斯画面

本分支在 SuperNav 上增加 Habitat-GS 场景接入、MuJoCo 关节机器人导航、网页交互与回放，以及 G1 运行过程中的机载高斯相机。更新日期：2026-11-04。

这是源代码工作区扩展。模型、场景、Conda 环境和录制结果不随 Git 提交；新克隆的仓库需要先准备这些依赖。现有主机已经完成配置。

跨楼层导航（Go2 经楼梯从 1 楼到 3 楼，仿真与真机接入）见 [docs/GO2_MULTIFLOOR_NAV.zh-CN.md](docs/GO2_MULTIFLOOR_NAV.zh-CN.md)。

## 功能与范围

| 功能 | 当前实现 |
|---|---|
| Habitat-GS | 扫描 Mesh / 3DGS 坐标对齐，Mesh 深度与高斯 RGB 混合渲染，Blackwell 构建辅助 |
| Go2 | 官方 MuJoCo 模型，社区行走策略，12 关节动力学导航 |
| G1 | 官方 G1-29DOF 模型与 unitree_rl_lab ONNX 策略，29 关节 PD 力矩控制 |
| 导航 | 已知 NavMesh 上的 A*、净空代价、目标有效性检查、已知静态箱体绕行 |
| 网页 | 选点、路径预览、最多 4 个箱体、启动/停止、独立状态与历史录像 |
| 实时相机 | G1 胸部相机，仿真时常驻 Habitat-GS 进程，网页持续显示高斯合成图 |
| 回放 | 仿真后生成第三人称 MP4，轨迹、关节状态、时间轴同步与倍速 |

**目前不是视觉闭环导航。** 机器人使用已知地图和仿真位姿导航，机载图像尚未输入 SuperNav/VLM。没有实机 DDS 控制；未知动态障碍、任意新场景与所有绿色目标点的成功率未验证。

## 数据流

```text
目标 + 已知地图/箱体 → A* 路径 → 速度指令 → 行走策略 → PD 力矩 → MuJoCo
                                                                       │
                         实际 qpos + 躯干相机位姿（每 0.1 秒仿真时间） ←───┘
                                      │
            MuJoCo 机器人/箱体 RGB、深度、掩码 + Habitat-GS RGB、Mesh 深度
                                      │
                            深度遮挡合成 → 网页最新帧
```

MuJoCo 是物理状态来源；只在初始化设置机身位置，行走时不沿路径瞬移。3DGS 提供外观，碰撞 Mesh 提供接触，NavMesh 提供规划约束。

物理为 500 Hz，步态策略为 50 Hz。实时相机每 0.1 秒仿真时间采样一次，绑定 `torso_link`，局部偏移 `[0.16, 0, 0.25]` 米，朝 +X，分辨率 640×360，垂直视场 55°。保留躯干俯仰/横滚/偏航，未模拟实机标定与传感器噪声。

每次运行启动一个高斯渲染进程，场景只加载一次；每帧完成后继续物理推进，结束/取消时释放资源。10 Hz 是仿真采样率，不保证墙钟实时。网页约 150 ms 拉取最新帧，允许跳过显示中间帧。

Habitat 坐标转 MuJoCo：`(x,y,z) → (x,-z,y)`；相机使用同一变换。遮挡深度来自注册 Mesh，不代表高斯表面的精确几何；尚未合成机器人投射到高斯地面的阴影。

## 代码索引

| 目录 / 文件 | 用途 |
|---|---|
| `src/supernav/web/` | 网页服务、控制器、任务互斥、录像与最新帧接口 |
| `src/supernav/backends/habitat/simulator/hybrid.py` | Habitat Mesh 深度与 GS RGB |
| `src/supernav/local_runtime.py` | 独立环境解释器定位 |
| `scripts/local/runtime_env.sh` | Shell 启动脚本共享环境配置 |
| `scripts/local/prepare_go2_full.py`, `prepare_g1.py` | 碰撞场景与机器人模型准备 |
| `scripts/local/go2_planner.py`, `navigate_go2.py`, `navigate_g1.py` | 规划与动力学执行 |
| `scripts/local/g1_policy.py` | 官方 ONNX 观测历史、关节映射、PD 控制 |
| `scripts/local/g1_live.py`, `g1_live_renderer.py` | 机载相机、进程通信与高斯帧发布 |
| `scripts/local/render_go2_foreground.py`, `render_go2_gaussians.py` | Go2/G1 共用的第三人称回放合成 |
| `tests/test_*navigation*.py`, `test_*go2*.py`, `test_g1_web.py` | 接口、规划、输入校验、录像、运行互斥测试 |

## 环境与资产准备

1. 在独立 `supernav` 环境安装本仓库的网页依赖，并按 [复现记录](REPRODUCTION.zh-CN.md) 配置。
2. 按 [Habitat-GS 环境说明](HABITAT_SETUP.zh-CN.md) 构建 `habitat-gs`。该说明中的绝对路径、GPU 编号和代理是原验证主机记录，需要按机器调整；Blackwell 构建脚本针对 SM120，不能直接套用于所有 GPU。
3. 复用已有包克隆独立机器人环境（示例）：

   ```bash
   conda create -n supernav-go2 --clone supernav
   conda run -n supernav-go2 python -m pip install mujoco==3.3.7 numpy scipy trimesh fast-simplification onnxruntime pyyaml imageio imageio-ffmpeg
   conda create -n supernav-g1 --clone supernav-go2
   ```

   在 `supernav`、`supernav-go2`、`supernav-g1` 和 `habitat-gs` 各环境中使用 `python -m pip install -e . --no-deps` 注册源码；各环境的实际依赖分别按对应环境说明准备。Go2 权重导出可复用已有 Torch 环境，G1 推理用 ONNX Runtime CPU，不需额外安装 Torch/CUDA。
4. 按 [第三方版本清单](docs/local/third-party-revisions.json) 克隆仓库到 `third_party/<name>` 并 checkout 指定 revision。G1 权重在官方 `unitree_rl_lab/deploy/robots/g1_29dof/config/policy/velocity/v0/`；Go2 实际使用社区 `isaac-go2-ros2/ckpts/unitree_go2/flat_model_6800.pt`。遵守各上游许可证。
5. 准备 `data/scanner/zoulang/`：配准后的 `scene_render.glb`、`scene_collision.glb`、`scene.gs.ply`、stage/dataset 配置、NavMesh 与布局文件。走廊来自本机 Scanner 重建，**本仓库没有附带该数据，也没有提供其公开下载链接**。场景准备过程见 [资产记录](docs/local/SCENE_ASSETS.zh-CN.md)；其中 Scanner job 与历史 run ID 是原主机记录，不是通用示例输入。
6. 按 [Go2 说明](GO2_SETUP.zh-CN.md)、[G1 说明](G1_SETUP.zh-CN.md) 构建地图、策略与 MuJoCo 模型。G1 复用 Go2 构建的走廊碰撞资产，因此先准备 Go2 场景。

实时高斯渲染目前使用 GPU 1，需要该编号的可用 GPU；改变部署机器时需调整渲染脚本中的 `gpu_device_id`。该功能尚未封装为完全自动化、任意场景的一键安装器。

## 启动与使用

启动脚本按自身位置定位仓库，默认环境位于 `$HOME/miniconda3/envs`。支持如下覆盖：

```bash
export SUPERNAV_CONDA_ROOT="$HOME/miniconda3"
# 可选：单独覆盖解释器，比 CONDA_ROOT 优先
# export SUPERNAV_HABITAT_PYTHON=/path/to/habitat-gs/bin/python
# export SUPERNAV_G1_PYTHON=/path/to/supernav-g1/bin/python
# 同样支持 SUPERNAV_GO2_PYTHON 和 SUPERNAV_WEB_PYTHON
bash scripts/local/start_web.sh
```

访问 `http://localhost:8765/g1.html` 或 `/go2.html`。G1 页面选择目标 → 预览路径 → 运行，实时相机将在场景加载后开始更新；完成后可播放第三人称录像。Go2 当前保留完成后合成回放，不启用 G1 机载相机路径。

原部署主机使用用户级 `supernav-web.service`，可用 `systemctl --user status supernav-web` 检查。该 unit 不随源码自动安装。网页启动脚本监听所有网卡，适用于可信开发网络，未提供用户认证。

## API 与运行数据

- `GET /api/g1/{layout,status,recordings}`；`POST /api/g1/{plan,run,cancel}`。Go2 对应 `/api/go2/`。
- `plan/run` 请求：`{"goal":[x,z],"obstacles":[{"center":[x,z],"size":[0.4,0.4]}]}`；服务将箱体大小固定为 0.4×0.4×0.6 m。
- `GET /g1-data/<run_id>/live.json`：原子发布的同一帧 JPEG data URL、序号、仿真时间、qpos、相机位姿及渲染耗时。
- `GET /g1-data/<run_id>/live.jpg`：便于直接查看的最新图；两次独立请求不保证相同帧，严格对应时使用 `live.json`。
- `data/g1/runs/<run_id>/`：状态、轨迹、汇总、相机帧、`live-timing.jsonl`、渲染日志与完成后的 MP4。
- `data/g1/latest/`：最近成功发布的第三人称回放；取消/失败不覆盖上次成功回放。

同一时刻只运行一个 Go2/G1/Habitat 导航任务。实时渲染超时会使任务失败并记录原因，取消会终止任务进程组。仅保留最新机载图像，当前不保存完整机载视频。

## 验证记录

| 验证 | 结果 |
|---|---|
| G1 完整走廊（此前动力学与离线合成验证） | 46.37 m / 147.39 s；目标误差约 0.20 m |
| G1 已知箱体绕行（此前验证） | 7.67 m / 25.74 s；未采样到箱体接触 |
| 实时相机短程端到端 | 2.89 m / 10.51 s 仿真，含加载与同步渲染耗时 11.58 s；106 帧，成功生成回放 |
| 浏览器实时更新 | 仿真时刻 73.40 → 75.80 s，图像 640×360，无 JavaScript 异常 |
| 取消与清理 | 停止后无残留 G1 工作/高斯渲染进程，历史录像可读取 |

这些是原部署主机的样本结果，不是普遍性能保证。绿色区域是规划候选范围，不能保证 G1 全身净空和动力学始终成功；NavMesh 没有按 G1 全身包络重新烘焙。

无需 GPU 的接口与规划测试（规划测试需要本地地图，缺失时可能跳过）：

```bash
python -m pytest tests/test_local_runtime.py tests/test_g1_web.py \
  tests/test_go2_navigation.py tests/test_go2_web.py tests/test_go2_planner.py \
  tests/test_web_navigation.py tests/test_web_viewer.py tests/test_navigation_registry.py -q
```

原测试记录、构建细节及限制分别保留在 [Habitat](HABITAT_SETUP.zh-CN.md)、[Go2](GO2_SETUP.zh-CN.md)、[G1](G1_SETUP.zh-CN.md) 文档。后续视觉闭环可消费 `live.json`，但仍需实现策略输入、指令执行和闭环评估。

整理提交前验证（2026-11-04）：完整测试 `585 passed, 1 skipped`；独立 G1 + Habitat-GS 短时检查生成 3 帧同步图像及耗时记录，验证解释器路径重构与进程清理。该短时检查按预设时长结束，不是新的目标到达测试。
