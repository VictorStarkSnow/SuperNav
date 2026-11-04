# Habitat-GS 本机安装

项目：`/home/xle/project/SuperNav`。
模拟器独立 Conda 环境：`/home/xle/miniconda3/envs/habitat-gs`。
源码：`.cache/habitat-gs`，版本 `cb01b2fdf850ce3cab28ad00461a68ac7719f23f`，含固定版本的递归子模块。

## 环境与构建

从 `supernav` 环境克隆 Python 3.12 和基础依赖，再安装模拟器专用依赖，保留原 Agent 环境。

- Python 3.12；PyTorch 2.9.1+cu128；torchvision 0.24.1+cu128。
- CUDA nvcc 12.8.93；系统 GCC/G++ 13.3。
- NumPy 2.3.5、Pillow 10.4.0，符合 Habitat-GS 上游约束。
- CMake 3.30.9、Ninja、scikit-build-core、pybind11。
- Conda 原生依赖：cuda-nvcc=12.8、cuda-cudart-dev=12.8、libgl-devel、libegl-devel、glm=0.9.9.8、libcurand-dev=10.3.9。
- `chumpy` 使用 `pip install --no-build-isolation chumpy` 安装，避免隔离构建找不到 pip。
- CUDA 开启，Bullet 关闭，GUI viewer 关闭，EGL 无窗口渲染保留。
- 专门编译 RTX 5090 的 SM120 内核。`scripts/local/habitat-blackwell.cmake` 覆盖上游硬编码的旧 GPU 架构并补充 GLM include；上游源码不作修改。
- 本机 GLM 1.0.3 编译可通过但高斯前处理输出空图；固定 GLM 0.9.9.8 并清理/重编译 CUDA 内核后，合成高斯 RGB/深度验证通过。
- 扩展模块的 INSTALL_RPATH 包含 `$ORIGIN/../../../..`，直接调用环境 Python 即可找到 Conda libcudart，无需全局 LD_LIBRARY_PATH。
- CMake 3.27.9 的 PyPI wheel 存在 WHEEL metadata 空行问题，导致新 pip check 错报平台不兼容，改用 3.30.9。

依赖装好后重建：

```bash
cd /home/xle/project/SuperNav
https_proxy=http://127.0.0.1:17890 ./scripts/local/build_habitat.sh
```

代理用于 GitHub 构建依赖下载；本机代理地址为 127.0.0.1:17890。

## 在 SuperNav 中使用

```bash
source /home/xle/miniconda3/etc/profile.d/conda.sh
conda activate supernav
cd /home/xle/project/SuperNav
source scripts/local/habitat_env.sh
```

`supernav` 的 Conda 环境变量已保存 `SUPERNAV_HABITAT_PYTHON`；新激活环境后自动生效。
本机脚本选择 GPU 1。显式配置位于 `configs/local/habitat-simulator.json`；真实任务另行传入匹配的 instructions 和 scene dataset config。

手工启动 bridge：

```bash
./scripts/local/start_habitat_bridge.sh
# 另一个终端
curl http://127.0.0.1:18911/healthz
```

正式实验会自行启动/停止 bridge，通常不需要常驻手工 bridge。

## 验证脚本

```bash
conda activate habitat-gs
python scripts/local/smoke_habitat.py
python scripts/local/smoke_gaussian.py
python scripts/local/smoke_habitat_bridge.py
```

- `smoke_habitat.py`：公开 van-gogh-room mesh 场景的 RGB、深度、NavMesh 寻路和原子动作。
- `smoke_gaussian.py`：生成 625 个合成高斯并通过原生 CUDA 渲染器输出 RGB/深度，验证 GS 内核；不是论文数据。
- `smoke_habitat_bridge.py`：启动真实 SuperNav bridge，加载场景、转向拍照、导航、关闭会话和进程。向现有网页的 live 目录发布观测。

测试资产来自 `https://huggingface.co/datasets/ai-habitat/habitat_test_scenes`，保存在 `data/habitat-smoke`。结果与截图在 `data/reproduction/habitat/`，日志在 `logs/habitat-*.log`。

模拟器安装与验证不需要模型 API。这些检验也不等于模型驱动导航或论文基准成绩；正式 GS 基准仍需要匹配官方哈希的 PLY/NavMesh 和模型访问配置。

## 已完成的实际验证

- PyTorch 在 GPU 1（RTX 5090，compute capability 12.0）执行矩阵乘法成功。
- Habitat-GS 0.3.3 SDK 可直接导入，`cuda_enabled=True`、`built_with_bullet=False`。
- 梵高房间：640×480 RGB/深度、NavMesh 可达路径，6 次前进后距目标约 0.159 米。
- 高斯渲染：625 个合成高斯，RGB 标准差约 51.75，有效深度像素 9580。
- SuperNav bridge：初始化、拍照、导航、关闭全部完成，导航返回 `reached`，12 个原子动作（转向与移动），无碰撞。
- 网页 <http://localhost:8765> 的 Session 选择 `van-gogh-room.glb`，可查看真实仿真最终画面与轨迹。`closed` 表示验证已完成并关闭会话；不是运行错误。没有调用语言模型。
- 小场景未含语义标注，日志中的语义文件缺失提示不影响本次 RGB/深度/导航检查；本次未验证语义传感器。

最终环境 `pip check` 通过；SuperNav 后端相关回归测试 23 passed（`logs/habitat-tests.log`）。

## 网页回放

启动脚本已通过 `--visuals-root` 加载 `data/reproduction/habitat/bridge-visuals`。
刷新网页，在 Session 中选择录像条目（Recording），点击 `Play recording` 或拖动图像下方进度条。
两次验证各保存 12 帧 RGB；按网页默认 8 fps 播放，不是原始实时速度。
`prepare_replay.py` 从已有 live 元数据生成录像索引，保留来源说明，未重新运行或生成仿真帧。
轨迹图显示运行时采样的整体路径，未重建逐帧位姿。

## 网页常驻服务（2026-10-18）

网页已交由用户级 systemd 管理：`supernav-web.service`，启用用户服务启动和故障自动重启。
检查：`systemctl --user status supernav-web`；重启：`systemctl --user restart supernav-web`；日志：`journalctl --user -u supernav-web`。
服务运行时不要重复执行 start_web.sh 占用同一端口。当前用户 Linger 未开启，不保证完全注销后的运行或开机未登录时启动。

## 2026-10-29：走廊 Mesh 与 Bullet

原先的 Bullet OFF 安装已用同一源码重建为 Bullet ON，CUDA 保持开启。构建脚本现在默认启用 Bullet（HABITAT_WITH_BULLET=OFF 可覆盖）。
扫描场景资产和实际验证结果见 [走廊 Mesh](docs/local/SCENE_ASSETS.zh-CN.md)。原始坐标按 IMU 重力旋转约 24.04°，静态凹网格碰撞与 12 次落体测试通过，真实 SuperNav bridge 完成 232 步导航并写入网页回放；这不是关节机器人步态验证。

## 2026-10-29：网页布局选点

start_web.sh 已为走廊启用 --navigation-assets data/scanner/zoulang。浏览器可点击 SLAM 估计布局的可行走区域，预览路径、启动/停止真实仿真，RGB/轨迹自动跟随并保存回放。固定起点及 NavMesh 使用已验证资产；接口不接受客户端文件路径或命令。每次执行采集起点、过程中及终点的四方向图像。仅运行几何导航，不调用语言模型。
