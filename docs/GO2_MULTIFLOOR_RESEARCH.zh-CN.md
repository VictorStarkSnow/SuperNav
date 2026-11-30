# Go2 跨楼层导航：开源方案调研与选型

调研日期：2026-11-25。目标：四足机器人（宇树 Go2）经楼梯跨楼层导航（例如 1 楼到 3 楼），仿真和真机共用一套代码，优先复用开源实现。

仓库的许可证、star 数和最后提交时间由调研用的子 agent 通过 GitHub API 查询；HOV-SG、PCT Planner、FAST_LIO_LOCALIZATION 的关键代码直接读了源码。标“未核实”的条目没有找到一手依据。**没有 LICENSE 文件的仓库默认保留全部权利，只能参考思路；GPL 代码不能拷进本仓库。**

实现和使用见 [GO2_MULTIFLOOR_NAV.zh-CN.md](GO2_MULTIFLOOR_NAV.zh-CN.md)，真机部署见 [GO2_MULTIFLOOR_DEPLOY.zh-CN.md](GO2_MULTIFLOOR_DEPLOY.zh-CN.md)。

## 结论

| 问题 | 选型 | 复用了什么 | 没选什么、为什么 |
|---|---|---|---|
| 多楼层地图与跨层规划 | 两级结构：每层一张 2D 栅格，楼层之间用“楼梯口图”连接，图上跑 Dijkstra | 本仓库已有的带净空代价 A*（`go2_planner.Planner`，原样复用）；两级图的结构来自 Nav2 Route Server 和 HOV-SG | PCT Planner 表达力最强，但 GPL-2.0，且依赖 CUDA/CuPy 和 GTSAM；3D 体素 A* 没有“可站立面”的概念，不适合腿式机器人 |
| 仿真里上下楼梯 | RoboGauge / go2_rl_lab 的盲走策略 `go2_moe_cts_137k_0.6739.pt`（MIT），默认；Isaac Lab 粗糙地形策略 `rough_model_7850.pt` 保留作对比 | 两份权重；MoE-CTS 的网络用 numpy 重写，Isaac 策略的高度扫描用 MuJoCo 射线复现 | Isaac 策略只能爬 15 cm 以内的台阶，且来源仓库没有 LICENSE，所以不再作默认 |
| 真机上下楼梯 | Go2 内置运控：`SportClient.Move()`，上楼梯前关闭避障 | `unitree_sdk2_python`（本机已有） | 自训练策略走 `rt/lowcmd` 低层控制：没有内置保护，放到后续阶段 |
| 楼层判定与定位 | 楼层由路线决定，高度只做校验；每到一层用标高消除 z 漂移，并用激光扫描与该层墙体栅格做 2D 匹配校正 x、y、朝向 | 思路来自 HOV-SG 的楼层高度区间和 FAST_LIO_LOCALIZATION 的“先验地图 + ICP + 质量门限”；匹配用 scipy 的 KD 树自己写（约 60 行） | 气压计：没找到 Go2 带气压计的依据。small_gicp（MIT）做的是 3D 配准，而地图是每层一张 2D 栅格，没有 3D 目标可配，所以没引入；以后地图换成 3D 点云时再用 |
| 从扫描生成楼栋地图 | 体素切片找可站立面、按高度直方图分层、层间连通片提取楼梯 | 思路来自 PCT Planner 和 HOV-SG，独立实现 | PCT 的代码是 GPL-2.0，不能拷 |
| 楼梯检测 | 本次不做在线检测：楼梯作为地图里标注的连接 | — | StairNet 等没有 LICENSE；其余多为 GPL 或 ROS/C++ |

## 多楼层地图与规划

| 项目 | 许可证 | 语言 / 依赖 | 四足验证 | 取舍 |
|---|---|---|---|---|
| [PCT Planner](https://github.com/byangw/PCT_planner)（港科大，点云断层） | **GPL-2.0** | Python + CuPy(CUDA)，C++ 规划器 + GTSAM，ROS Noetic 可视化 | README 只写“地面机器人”；有第三方 Lite3 MuJoCo 集成；Go1/Go2 实机未核实 | 把点云按高度切成多层 2.5D 栅格，层间在地面连续处连通。能处理立交、夹层。GPL，只能按论文复现 |
| [HOV-SG](https://github.com/hovsg/HOV-SG)（RSS 2024） | MIT（README 另写“商用请联系作者”） | 纯 Python：numpy / scipy / sklearn / open3d | 否 | `segment_floors`（约 60 行，竖直方向直方图找峰 + DBSCAN）可以直接用来从点云切楼层；楼梯作为连接两层的子图 |
| [Nav2 Route Server](https://github.com/ros-navigation/navigation2/tree/main/nav2_route) | 仓库为多许可证，本包 SPDX 未核实 | C++ / ROS 2 | 未提及 | 楼层内栅格规划 + 楼层间稀疏路由图，楼梯/电梯是带属性的边。本实现采用这个结构 |
| [Recast/Detour](https://github.com/recastnavigation/recastnavigation) | Zlib | C++，habitat-sim 已封装 | 否 | NavMesh 本身可以多层，台阶不超过 `agent_max_climb` 时楼梯就是可走面。需要先有完整网格；habitat-sim 的 Python 接口是否暴露 off-mesh 连接未核实 |
| [dddmr_navigation](https://github.com/dfl-rlab/dddmr_navigation) | BSD-3-Clause | C++ / ROS 2 | Lite3 爬楼梯演示 | 许可友好的完整 3D 导航栈，可作算法参考；整套 ROS 2，不适合嵌入 |
| [Hydra](https://github.com/MIT-SPARK/Hydra) | BSD-2-Clause | C++，Spark-DSG 体系 | 论文有 Spot | 工程过重 |
| [autonomy_stack_go2](https://github.com/jizhang-cmu/autonomy_stack_go2)（CMU） | 无 LICENSE | C++ / ROS 2，Point-LIO + FAR | Go2 实机 | 不支持多楼层 |
| [elevation_mapping_cupy](https://github.com/leggedrobotics/elevation_mapping_cupy) | MIT | Python + CuPy | ANYmal | 机器人周围的 2.5D 高程，不能表示重叠楼层；以后可给楼梯段做局部代价 |
| [OctoMap](https://github.com/OctoMap/octomap) | BSD-3（库） | C++ | 广泛 | 体素搜索不区分站立面，不推荐 |

没有找到成熟的 Go2 多楼层开源仓库。

**为什么是两级结构**：仓库里每层的 2D 栅格和 A* 已经验证过，楼梯在建筑里数量少、位置固定。把楼梯当成两层之间的一条带属性的边（踏步高、宽度、方向、代价），跨层规划就是一张十几个节点的小图，代码量小、可测试，也不引入 GPL 或 ROS。它的限制是：同一层内不能有上下重叠的可走面（夹层、立交）；遇到这类建筑再按 PCT 的论文思路实现切片地图。

## Go2 上下楼梯

### 真机：内置运控（`unitree_sdk2_python`，本机版本 814556d，接口与上游一致）

- `SportClient.Move(vx, vy, vyaw)` 不等回复，需要持续重发；`StopMove()` 停止并保持站立；`Damp()` 会让机器人趴下，**楼梯上不能用**。
- 旧固件的 `SwitchGait(3)`“爬楼步态”、`BodyHeight`、`FootRaiseHeight` 等接口已从 SDK2 删除（`unitree_ros2` v0.2.0 发行说明）。按经销商论坛的说法，新固件把爬楼能力并入了默认步态，不需要单独切模式（二手信息）。
- 避障开启时机器人会把台阶当障碍停在楼梯前（二手信息），所以上楼梯前调用 `ObstaclesAvoidClient.SwitchSet(False)`。
- 可选步态：`ClassicWalk(bool)`、`FreeWalk()`。哪一个爬楼更好没有官方说法，需要实测；代码里留了 `--stairs-gait` 选项，默认不切换。
- 状态：`rt/sportmodestate`（`SportModeState_`）给出里程计位置 `position[3]`、`imu_state.rpy`、`error_code`。z 来自腿式里程计，上下楼会漂。
- 官网标称最大越障高度：AIR 约 15 cm，PRO/EDU 约 16 cm；最大爬坡 30° / 40°。官网没有单独的楼梯指标。地图里的 `RobotLimits` 按 16 cm / 40° 设默认上限，超过的楼梯规划时直接拒绝。
- SDK2 二次开发一般认为只有 EDU 版开放（社区说法，未核实）。

未核实：`SpeedLevel` 取值含义；`SportModeState.velocity` 的坐标系；`rt/utlidar/robot_odom` 等雷达里程计话题在具体机器上是否发布；Go2 固件是否有 `mcf` 模式。

### 仿真：策略候选

| 候选 | 许可证 | 有 Go2 权重 | 需要的感知 | 在纯 MuJoCo 里跑的难度 | 结论 |
|---|---|---|---|---|---|
| `isaac-go2-ros2` 的 `rough_model_7850.pt`（本机已有） | 仓库无 LICENSE | 有 | 187 维高度扫描 | 中：要用射线复现高度扫描 | **本次采用**。实测能上下 15 cm 踏步 |
| 同仓库 `flat_model_6800.pt`（仓库已在用） | 同上 | 有 | 无 | 已接好 | 只能走平地 |
| [wty-yy/go2_rl_lab](https://github.com/wty-yy/go2_rl_lab) + HF `go2_rl_gym_data` | MIT | 有（.pt / .onnx，需 `git lfs pull`） | 盲走，45 维 × 10 帧历史 | 低：自带 `deploy_mujoco/deploy_go2.py` 和楼梯场景 | 许可最干净的备选，未在本机运行过 |
| `unitree_rl_lab` / `unitree_rl_gym` / `unitree_rl_mjlab`（本机已有） | 见各仓库 | Go2 没有随附可用的楼梯权重 | — | — | 需要自己训练 |

`rough_model_7850.pt` 的规格（从 `go2_env.py` 和权重形状反推，并在 MuJoCo 里验证能走）：

- 网络 235 → 512 → 256 → 128 → 12，ELU，无观测归一化。
- 观测顺序：机体线速度 3、角速度 3、重力投影 3、速度指令 3、关节角相对默认值 12、关节速度 12、上一步动作 12、高度扫描 187。
- 高度扫描：机体偏航对齐坐标系下 1.6 m × 1.0 m、间距 0.1 m 的网格（17 × 11，x 变化最快），值为 `机体高度 − 命中点高度 − 0.5`，裁剪到 [−1, 1]。
- 动作：目标关节角 = 默认角 + 0.25 × 动作；PD 25 / 0.5；力矩上限 23.5 N·m；50 Hz。

这份权重所在仓库没有 LICENSE，权重不随本仓库分发（`third_party/` 和 `data/` 都不入库），使用前请自行确认授权；要对外发布时建议换成 MIT 的 `go2_rl_lab`。

## 楼层判定与定位

| 项目 | 许可证 | 说明 |
|---|---|---|
| [small_gicp](https://github.com/koide3/small_gicp) | MIT | pip 可装，有 Python 绑定；适合做“到达新楼层后对该层子图配准” |
| [KISS-ICP](https://github.com/PRBonn/kiss-icp) | MIT | 纯 Python 可用的激光里程计 |
| [Open3D](https://github.com/isl-org/Open3D) | MIT | 全局配准 + ICP |
| [FAST_LIO_LOCALIZATION](https://github.com/HViktorTsoi/FAST_LIO_LOCALIZATION) | **GPL-2.0** | 先验地图里裁剪子图 + 粗到细 ICP；只能借思路 |
| [FAST-LIO](https://github.com/hku-mars/FAST_LIO) | **GPL-2.0** | 激光惯性里程计 |
| [hdl_localization](https://github.com/koide3/hdl_localization) | BSD-2-Clause | ROS1 |

本次实现：起点位姿由操作员给定，之后用 Go2 自带里程计；楼层由路线状态机给出；每到一层用该层标高重新锚定高度，并用激光扫描匹配校正水平位姿。仿真里验证有效，真机未验证（见部署文档）。

## 楼梯检测

| 项目 | 许可证 | 说明 |
|---|---|---|
| [stair-perception](https://github.com/Shiaoming/stair-perception) | BSD-3-Clause | C++/PCL，平面分割后按踏步面聚类；算法可用 Open3D 重写 |
| StairNet-DepthIn / DepthOut | 无 LICENSE | 深度学习，需要训练数据 |
| stairs_detection、stair-step-detector | GPL-3.0 | — |
| StairwayDetection、Real_Time_Stair_Detector | 无 LICENSE | — |

没有既许可友好又是纯 Python 的成熟库。本次楼梯是地图里的标注；需要自动发现楼梯时，建议用 Open3D 提取水平面、按“高度等差、水平依次平移”的规则判定。

## 测试数据

目标是找“至少两层、层间有可走楼梯”的楼栋几何，免登录、免签协议、许可允许研究使用。

| 数据 | 许可 | 是否下载 | 说明 |
|---|---|---|---|
| PCT Planner 示例点云 `building2_9.pcd` | 仓库 GPL-2.0，数据无单独条款（未核实） | 是 | 合成四层楼，楼梯踏步 0.15 m，另有陡坡道 |
| Gazebo Fuel “Urban 2 Story”（SubT） | CC-BY 4.0（已核实） | 是 | 两层加屋顶，室外金属楼梯；原文件单位厘米，已换算 |
| CMU 导航环境车库网格 | 网格许可未核实（代码 BSD） | 是 | 多层车库，层间是坡道，没有楼梯 |
| HM3D 示例场景（3 个） | Matterport 学术许可，仅限学术非商用；你已于 2026-11-25 接受 | 是 | 真实住宅扫描：一个 4 层、一个 2 层、一个单层。楼梯踏步 17–18 cm，超过 Go2 的 16 cm |
| Replica、Matterport3D、Gibson、3D-FRONT、ScanNet++ | 需签协议 | 否 | — |
| habitat 测试场景 apartment_1 | — | 否 | 实测只有一层 |
| Newer College 先验地图 | — | 否 | 510 MB，没找到楼梯井内部 |
| Duplex_A（IFC） | 未核实 | 否 | 本机没有 IFC 转换器 |

各用例导入和运行的结果见方案文档“下载的测试用例”。结论：公开且免协议的多层带楼梯数据很少，三个里只有 PCT 那个能用来测跨层导航（已在仿真里从 1 层走到 4 层）；真实扫描用了 HM3D 示例，验证了导入和规划，但那两栋住宅的楼梯太高，Go2 上不去。要在真实扫描上测完整的跨层行走，需要踏步不超过 16 cm 的楼（公共建筑的楼梯通常 15–16 cm），最现实的是自己扫一栋带楼梯间的办公楼。
