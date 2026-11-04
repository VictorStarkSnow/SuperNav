# Go2：整条走廊导航与 Habitat-GS 合成

## 使用

打开 http://localhost:8765/go2.html（局域网 http://192.168.110.221:8765/go2.html）。首页保留 Go2 入口。

1. 在绿色区域点击终点，或输入 Habitat X/Z 米制坐标。起点固定为走廊已验证的起点。
2. 可勾选“添加障碍物”，在地图放置最多 4 个 40×40×60 cm 的实体箱体，或选择“绕障示例”。
3. 预览路径，点击“运行 Go2”。先计算真实关节动力学，再生成高斯合成回放；网页显示阶段、实际位置与进度，可停止。
4. 完成后自动加载录像。可暂停、拖动、倍速播放、查看同步关节状态，或通过“历史高斯回放”切换结果。

已保存：
- [完整走廊](http://localhost:8765/go2.html?run=1fdad424a36e491f9f40d04ade961a65)：实际路程 **45.831 m**，仿真 **121.372 s**，终点误差 **0.200 m**，最大倾斜 **7.276°**。1214 帧高斯合成。
- [实体箱体绕行](http://localhost:8765/go2.html?run=142310b2e28c4b6fa5f1191e4d1aa8c6)：**7.639 m / 23.454 s**，无箱体接触，机器人中心到箱体表面最小水平距离约 **0.623 m**。235 帧高斯合成。
- 另一个用户可选中途目标 `[6.7,-15]`：实际 **17.270 m / 48.058 s**，已完成动力学验证。

完整结果在 `data/go2/navigation-validation.json`；上述结果代表这些路径的实测验证，不表示穷举验证所有绿色点。超出范围、离可行区域过远、不连通或被箱体封堵的目标会被拒绝。运行后跌倒、长时间不移动或超时会报告失败，保留轨迹和日志。

## 运行链路

`Go2 网页 /api/go2 → 固定资产 worker → A* 路线 → 目标速度与角速度 → 48 维策略 → 12 关节 PD/力矩 → MuJoCo → 实际轨迹 → MuJoCo 前景与深度 → Habitat-GS 背景 / 扫描 Mesh 深度 → 合成视频`

- 在现有 Recast NavMesh 上以 10 cm 栅格采样，保留地面高度与连通性。源 NavMesh 半径 0.20 m；离边界更远的路径成本更低。箱体按机器人空间余量膨胀，禁止斜向穿过障碍角点。不会把全场景凸化为一个堵住走廊的碰撞体。
- 路径跟随使用约 40 cm 前视距离，遇拐角缩短前视并减速、转向。避障基于**已知扫描地图和运行前放置的已知箱体**，尚不是对未知移动物体的在线视觉/LiDAR 感知避障。
- MuJoCo 500 Hz、策略 50 Hz。只有初始化写入自由机身位姿，随后由关节力矩和环境接触推进。录像重放阶段设置记录的关节位置仅用于离线渲染，不影响动力学结果。
- 12 关节 PD 为 25 / 0.5，动作缩放 0.25，扭矩/速度包络为 23.5 N·m / 30 rad/s；已校正 Isaac Lab、MuJoCo qpos 和 Unitree actuator 的不同排列。
- 与该策略的 Isaac Lab 训练配置一致，关闭机器人自身碰撞；机器人与场景/箱体的碰撞保持开启。该平地策略在部分低速命令下会进入站立状态，因此到目标容差前保持有效行走命令，进入 20 cm 目标区域后结束本次仿真。

## 场景与高斯画面

坐标转换：Habitat `[x,y,z]` → MuJoCo `[x,-z,y]`。相机和机器人共用米制刚体变换。

全场景碰撞来自 `data/scanner/zoulang/scene_collision.glb`（200k 面），经保守 quadric edge-collapse 简化到 68,300 面，取覆盖机器人高度范围的三角面，构建 39,316 个厚 4 mm 的独立凸棱柱。没有添加无限地板。简化会改变部分局部表面/边界；3000 个原网格顶点的近似表面距离中位数 2.2 mm、95 分位 13.0 mm、最大 150 mm，详见 `collision-approximation.json`。不是精确 CAD 接触真值。

高斯 RGB 来自现有 `scene.gs.ply`。第三人称跟随相机由实际机器人位置与朝向计算，逐帧保存相机矩阵；这不是 Go2 实机前置相机的标定模型。MuJoCo 相机和 Habitat 相机使用匹配内参（640×360、垂直 FOV 55°），按同一个位姿渲染。

MuJoCo 输出机器人/新增箱体 RGB、分割掩码和米制深度；Habitat-GS 输出 RGB，原始扫描 Mesh 提供注册深度。逐像素深度比较处理遮挡，扫描深度缺测时保留前景。每个录像帧对应一条实际关节状态（10 FPS），不是把一条轨迹大致贴到视频上。完整路线 381 帧发生深度遮挡，共屏蔽 23,625 个前景像素。尚未把机器人投影阴影合成到高斯地面。

## 环境与来源

独立环境 `/home/xle/miniconda3/envs/supernav-go2` 从 `supernav` clone，复用包缓存；MuJoCo 3.3.7。已有 `habitat-gs` 环境负责 Gaussian/CUDA 渲染。完整 Isaac Sim/Isaac Lab 训练栈未安装，本次也未重新训练。

- `third_party/unitree_mujoco`：官方 Go2 MJCF/网格，直接使用 MuJoCo Python API，未接 SDK2/DDS。
- `third_party/unitree_rl_lab`：已下载官方配置与部署源码；当前 Go2 配置未随附预训练权重。
- 实际行走权重：社区 `isaac-go2-ros2/ckpts/unitree_go2/flat_model_6800.pt`。48 维观测与 unitree_rl_lab Go2 的 45 维配置不同，不能直接互换。
- 使用已有 Habitat 环境的 PyTorch 导出 NumPy actor；运行时不复制一份 PyTorch/CUDA。随机输入数值对照最大误差 2.87e-6。
- 精确仓库 commit、模型/场景哈希：`data/go2/provenance.json`；环境包清单 `requirements.lock.txt`、`environment.yml`。各上游许可证留在各仓库。

## 重建与重跑

在 `/home/xle/project/SuperNav` 执行：

```bash
# 导出策略和全场景导航地图
/home/xle/miniconda3/envs/habitat-gs/bin/python scripts/local/export_go2_policy.py
/home/xle/miniconda3/envs/habitat-gs/bin/python scripts/local/build_go2_map.py

# 构建全场景 MuJoCo XML / 二进制缓存及机器人渲染模型，约数分钟
OPENBLAS_NUM_THREADS=1 /home/xle/miniconda3/envs/supernav-go2/bin/python scripts/local/prepare_go2_full.py

# 启动网页（用户级 systemd 服务）
systemctl --user restart supernav-web
```

命令行全流程同网页 worker，输入只能来自本地自行准备的请求 JSON：

```bash
# request.json 示例：{"goal":[-5.936079,0.077629],"obstacles":[]}
# 网页会自动创建 UUID 运行目录；这里用同样的 32 位十六进制目录名。
OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl /home/xle/miniconda3/envs/supernav-go2/bin/python scripts/local/go2_worker.py run --request /绝对路径/request.json --out /home/xle/project/SuperNav/data/go2/runs/0123456789abcdef0123456789abcdef
```

独立步骤：`navigate_go2.py --route <plan.json> --out <目录>`；`render_go2_foreground.py --out <目录>`；在 Habitat 环境运行 `render_go2_gaussians.py --out <目录>`。完整 worker 会清理可重建的临时前景帧，并保留视频、逐帧关节轨迹、相机内参、深度合成统计及日志。

旧 `run_go2.py` / `prepare_go2.py` 是首段直走 smoke test；新的网页使用 `navigate_go2.py` / `prepare_go2_full.py`。

## 验证与服务

验证了三条物理路线、四脚接触/离地、关节与力矩有限性、力矩上限、帧间位移、目标到达；检查了高斯录像播放/跳转、同步关节状态和历史切换。规划/网页测试共 31 项通过。取消运行成功；Go2 执行或合成时启动 Habitat 导航返回 409，避免共享 GPU/场景运行相互干扰。

接口：`GET /api/go2/layout|status|recordings`，`POST /api/go2/plan|run|cancel`。服务只允许固定资产和有限数值坐标，录像路径采用文件白名单及 UUID 校验。网页其他场景导航继续使用原 Habitat 控制器。
