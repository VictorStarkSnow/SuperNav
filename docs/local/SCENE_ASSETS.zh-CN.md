# 走廊实测 Mesh：SuperNav / Habitat 仿真资产

来源：Scanner 任务 d639295c595a，由实测 LiDAR 重建的彩色表面；不是高斯/SDF 提取。原始资产保留在 Scanner，不覆盖原有高斯与 mesh 坐标。

## 坐标与重力

FAST-LIVO2 的 calibrated-lidar.yaml 关闭了 gravity_align_en。extract.log 的初始化重力为 [3.9956, -0.0608, -8.9592] m/s²，原世界倾斜约 24.0383°。
采用 IMU 重力对齐，而不是把视觉上看起来像地面的任意平面强制拉平。用实测低处点云拟合地面复核，最终拟合平面法线与 IMU 垂直方向相差 0.3499°；拟合地面在水平原点的截距移至 0，局部起伏与漂移保留。
alignment.json 保存原始→Z-up、原始→Habitat 的 4×4 变换及逆变换。对列向量使用 p_new = T @ [p_original,1]。单位始终为米。

- scene_z_up.ply：重力对齐的完整彩色网格，适合普通 Z-up 查看器。
- scene_render.glb：Habitat +Y-up，原始 2,276,233 三角面，顶点颜色，无 UV 纹理。
- scene_collision.glb：同坐标静态凹三角网格，200,000 面；不使用会封闭房间的全局凸包。
- zoulang.stage_config.json：关联显示和碰撞网格；摩擦系数 0.8、恢复系数 0。
- physics_config.json：Bullet，重力 [0,-9.81,0]，SDK 验证步长 1/120 秒。
- zoulang.navmesh：Recast 导航约束；半径 0.20 m、高度 1.20 m、最大坡度 15°、台阶 0.15 m，栅格 4×2 cm。
- zoulang.scene_dataset_config.json：向 SuperNav 显式注册该 NavMesh。
- supernav-init.json：可直接作为 init_scene 的 payload，enable_physics=true。
- body_trajectory_habitat.txt：同一变换作用于测量轨迹，仅位置，不包含变换后的姿态。

## 验证结果

validation.json 是真实 Habitat / Bullet 验证：12 个 20 cm 立方体从地面上方下落，全部稳定接触；墙面穿透接触检测通过；NavMesh 禁止测试移动穿墙。可导航面积约 134.63 m²，5 个连通区域，主区域约 102.61 m²。

supernav-bridge-validation.json 是实际 SuperNav bridge：约 42.18 m 寻路，232 次原子动作后 reached，目标距离约 0.032 m。RGB/深度和录像位于 ../../reproduction/habitat/bridge-visuals/，网页 http://localhost:8765 的录像场景名 zoulang.stage_config.json。

当前 SuperNav Agent 是运动学导航圆柱，其默认半径 0.10 m，受这里更保守的 0.20 m NavMesh 约束；高度随 sensor_height=1.20 m。Bullet 刚体落体/墙面接触单独验证，不应把 NavMesh Agent 行走称为动态关节机器人仿真。

## 重跑

在 /home/xle/project/SuperNav 执行：

```bash
OMP_NUM_THREADS=8 /home/xle/miniconda3/envs/scanner/bin/python scripts/local/prepare_scanner_mesh.py --job /home/xle/project/scanner/data/jobs/d639295c595a --output /home/xle/project/SuperNav/data/scanner/zoulang
/home/xle/miniconda3/envs/habitat-gs/bin/python scripts/local/validate_scanner_mesh.py --assets /home/xle/project/SuperNav/data/scanner/zoulang
/home/xle/miniconda3/envs/habitat-gs/bin/python scripts/local/run_scanner_mesh_bridge.py
```

Habitat-GS 已启用 Bullet；scripts/local/build_habitat.sh 默认启用，可用 HABITAT_WITH_BULLET=OFF 显式关闭。

## 范围与限制

没有填平未观测区域或用无限地板掩盖扫描缺失；网格仍有孔洞、未连通区域和局部地面漂移，不是完整水密 CAD 模型。12 个落体测试不代表每一点都无孔洞。导航默认选测量轨迹覆盖最多的地面连通区，不自动跨越缺口。尚未加载具体机器人 URDF/关节/驱动器，也没有进行语言模型任务评测。

## 网页交互选点（2026-10-29）

网页顶部增加“场景布局 · 点击终点运行仿真”：
1. 点击绿色区域，或填写 X/Z 米制坐标并预览。
2. 后端将终点吸附到 NavMesh（水平最多 20 cm），检查与固定蓝色起点连通且距离至少 25 cm，显示路线。
3. 点击“运行仿真”，启动真实 SuperNav/Habitat 会话，自动跟随 RGB、轨迹和四方向画面。
4. 可随时“停止”；完成后保存录像。禁止并发启动同一控制器的第二个仿真。

layout.json 来自 LiDAR 点云经同一坐标变换后的 0.35–1.6 m 高度障碍切片（10 cm 栅格、每格至少 3 点）、SLAM 测量轨迹与碰撞网格的 NavMesh。不是语义房间分割或建筑 CAD，不把未观测灰色区域视为可通行。绿色区域可能不互相连通，服务器仍会验证实际路径。

生成布局：用 scanner 环境运行 scripts/local/build_scanner_layout.py。
启动网页时通过 --navigation-assets 指定此资产目录，--navigation-python 指向 habitat-gs 环境。不开启该选项时网页仍为只读查看器。交互执行不调用语言模型，不生成 Agent 图像选点标注或思考记录；这些区域现在会解释缺失原因。

## 高斯 RGB + Mesh 深度/碰撞 + NavMesh（2026-10-29）

当前 `supernav-init.json` 的 `gaussian_rgb_asset` 启用混合模式：
- 主 Habitat 模拟器保留测量 Mesh、深度传感器、Bullet 和 NavMesh。
- 第二个仅含高斯的模拟器提供 RGB。每次采样同步 agent 与所有 RGB sensor 的绝对位姿，因此抬头和四方向全景也保持同步。Mesh 不参与高斯 RGB 的遮挡。
- 高斯为该场景 60k 模型，共 404,741 个。`scene.gs.ply` 与 Mesh 共用 `alignment.json` 的刚体变换，Y 向上、主地面归零；中心、旋转与全部 SH 系数一起变换。PlayCanvas CLI 的内置 PLY 坐标转换已通过共轭变换补偿。
- 此处使用 Habitat-GS 的高斯光栅器，不是训练端 3DGUT 的 UT 渲染器；外观不保证逐像素等同于训练渲染。深度来自测量 Mesh，不是高斯深度，缺测区域仍有孔洞。
- 动态物体可参与 Mesh/Bullet 物理，但尚未同步到高斯 RGB。当前是静态扫描场景、NavMesh agent 导航，没有具体机器人关节动力学。

复验：
```bash
/home/xle/miniconda3/envs/scanner/bin/python scripts/local/prepare_hybrid_gaussians.py
/home/xle/miniconda3/envs/habitat-gs/bin/python scripts/local/validate_hybrid.py
```

`hybrid.json` 保存输入哈希和对齐误差；`hybrid-validation.json` 保存四方向（含抬头）传感器同步/深度逐像素一致性、真实路线、落体接触、墙体接触、NavMesh 阻挡验证。网页端完成 42.17 m 路线、232 步、终点误差约 3.6 cm，四方向图像加载成功且无 JS 错误。运行记录位于 `web_runs/b6d2cfa5ee614393bb74872f01695b13`，会话 `af949183-17ce-4f03-88d7-86a73ac07964`。30 个相关 Web/SDK 回归测试通过。

网页顶部显示传感器模式。删除初始化配置中的 `gaussian_rgb_asset` 可恢复 Mesh RGB；修改后新建仿真会话生效，重启网页服务可刷新模式标签。
