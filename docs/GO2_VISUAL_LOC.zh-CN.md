# Go2 相机 + 激光联合定位

激光仍然决定位姿，前置相机只做两件事：

1. **开机找起点**：激光整层搜索时，可能有几处位置和激光一样吻合，例如“日”字形走廊里朝向相反的两段。这时由相机从中选出一处。
2. **定位之后核对**：每隔几秒用相机核对一次激光位姿，防止激光滑到另一段长得一样的走廊上。

做法照搬 R1 真机：

- 视觉地图是在机器人会站的位置上，按机器人相机的高度和视角渲染现场 3DGS 得到的。
- 机上只跑 XFeat 网络。用先验位姿挑出最近的几张库图，先做互为最近邻匹配，再做引导匹配，最后 PnP。
- 只依赖 numpy、OpenCV 和 onnxruntime。

## IMU 的作用（2026-11-27 加入）

IMU 数据全部取自 `rt/sportmodestate` 的 `imu_state`（300 Hz）。

| 用法 | 规则 | 依据 |
|---|---|---|
| 约束激光的航向修正 | 一次激光匹配最多只能改 4° + 0.03 ×（上次修正以来转过的弧度）+ 1°/m ×（走过的距离）的航向，超过就拒绝。拒绝原因写“航向修正 x° 超过 IMU 航向可能的漂移 y°” | 静止 30 s，IMU 航向只漂了 0.04°。原来单次匹配最多可改 20°，足以被拉到转了一个角度的相似走廊上 |
| 转得快时不匹配、不拍照 | 陀螺仪任一轴超过 45°/s 时，不做激光匹配，也不做起点搜索；超过 30°/s 时不拍照给相机定位 | 1 秒内的几帧点云在快速转动时会拖影，画面也会模糊 |
| 相机先验用实际俯仰 | 相机俯仰 = 安装俯仰 − 机身俯仰（IMU） | 用加速度计核对过：Unitree 的俯仰为正时机头朝下 |
| 相机结果的重力检验 | PnP 解出的相机俯仰或横滚和 IMU 相差超过 8° 时，不采用这次结果，并说明原因 | 走廊里的错误解常常是把相机“掰歪”了 |

`RobotState` 新增了 `gyro` 字段（陀螺仪角速度，rad/s），录制文件也会记录它。仿真和旧录制没有这个字段，相关检查在那里不生效。

还没做的：没有把原始的加速度和角速度与激光做紧耦合（例如 EKF 或 LIO）。腿式里程计偏短约 19% 的问题 IMU 帮不上，因为加速度积分出的距离漂移更大。

## 流程

```
服务器（建库，一次）
  现场 3DGS (*_epoch_40.ply) ──go2_gs_render──► 在 F1 可行走区每 0.75 m、8 个朝向渲染
  （相机离地高度、俯仰、内参取自 data/go2/camera/go2_camera.json）
  ──XFeat (data/go2/models/xfeat_384x288.onnx)──► 特征点 + 渲染深度抬成 3D
  ──► data/go2/<现场>/visual/db.npz（r1_loc_lite 的库格式）+ db.json

Go2 扩展坞（go2_multifloor_service.py 里的独立进程）
  VideoClient JPEG 1920×1080 ──去畸变，中央 4:3──► 384×288 ──XFeat（onnxruntime CPU）──► 特征点
  起点：激光给出的每个候选位姿 → localize_lite（以候选为先验）→ 相机解出的位姿落在候选 2 m / 25° 以内
        才算该候选被确认 → 只有一个被确认，或被确认的候选里第一名的内点数 ≥ 第二名的 1.5 倍，才采用它
  行进中：每 5 s 以激光位姿为先验做一次 → 和提问时的激光位姿比较 → 连续两次超过 1 m / 25°：记事件
        （加 --visual-stop 时同时暂停导航）
```

控制循环每 50 ms 一步，从不等相机。请求进入工作进程以后，结果在之后的某一步取回。工作进程用 spawn 方式启动：服务里有 DDS 线程，不能 fork。

## 文件

| 文件 | 在哪运行 | 作用 |
|---|---|---|
| `scripts/local/go2_gs_render.py` | 服务器（gsplat + CUDA） | 读扫描仪的 3DGS PLY，按任意针孔相机渲染颜色、深度和不透明度 |
| `scripts/local/go2_visual_map.py` | 服务器 | 建视觉地图 |
| `scripts/local/go2_camera.py` | 两边 | 相机内参和畸变、虚拟相机、相机在机身上的位置，以及相机位姿和机身位姿的互换 |
| `scripts/local/go2_visual_loc.py` | 扩展坞 | `VisualLocalizer`（单张图定位、核对候选）；`VisualAssist`（工作进程和非阻塞问答）；命令行离线测试 |
| `scripts/local/go2_visual_gpu.py` | 扩展坞（torch CUDA） | 去畸变、XFeat 后处理和匹配的 GPU 版，结果和 CPU 参考一致，见“GPU” |
| `scripts/local/go2_visual_bench.py` | 两边 | 分步计时，比较 GPU 和 CPU 两条路径 |
| `scripts/local/r1_xfeat.py`、`r1_loc_lite.py` | 两边 | 从 `r1-site-deployment` 分支原样复制，文件名不变，以免两个分支合并时冲突。不要在这里改 |
| `data/go2/models/xfeat_384x288.onnx` | 两边 | 和 R1 用的是同一个导出模型 |
| `data/go2/camera/go2_camera.json` | 两边 | 相机参数。**目前是临时值，见下文“标定”** |

`multifloor_localize.ScanMatcher.search` 出现歧义时，会把所有同样吻合的位置放进 `Match.rivals`。之后 `Localizer.rival_poses()` 给出每个候选当前的位姿，`Localizer.accept()` 采用其中一个。`Navigator` 新增的参数有 `vision`、`vision_period`、`vision_agree_m`、`vision_agree_deg` 和 `vision_stop`。

## 建库（服务器）

```bash
# gsplat 借用 /scratch/users/jingyu/builds/gsplat-1.6.0-sm120（只读）；scanner 环境没有 onnxruntime，
# 和 R1 一样用 PYTHONPATH 补上
PYTHONPATH=<含 onnxruntime 的目录> conda run -n scanner python scripts/local/go2_visual_map.py \
    --site data/go2/site_1027 \
    --ply /scratch/datasets/rosbag/share_results/2026-10-27_15-36-46_3DGS/3DGS/ply/2026-10-27_15-36-46_3DGS_epoch_40.ply \
    --spacing 0.75 --headings 8
```

`site_1027` 的建库结果：1880 张图（235 个位置 × 8 个朝向），平均每张 768 个特征点，其中 748 个有 3D，用时 26 s，`db.npz` 285 MB。

## GPU（2026-11-27）

XFeat 网络默认在 Orin 的 GPU 上跑（`--visual-device auto`）。用的是 JetPack 自带的 torch 2.1（`/usr/local/lib/python3.8/dist-packages`），代码在 `scripts/local/go2_xfeat_torch.py` 和 `scripts/local/go2_visual_gpu.py`。网络和 R1 的导出模型相同。从 2026-11-27 起，去畸变、后处理和匹配也都在 GPU 上，只有 PnP 留在 CPU，详见下文“整条流程上 GPU”。没有 CUDA、torch 或 XFeat 源码时，自动回退到 onnxruntime + numpy（CPU），特征和匹配和以前完全一样（PnP 两条路径共用，见下文“PnP”）。`--visual-device onnx` 强制走 CPU。

**接入系统 torch**：在 venv 的 `site-packages/zz_jetpack_torch.pth` 里只写一行 `/usr/local/lib/python3.8/dist-packages`。这个目录排在 venv 自己的包之后，所以 numpy 1.24.4、OpenCV 4.10、cyclonedds 仍用 venv 里的版本。没有接入 `/usr/lib/python3/dist-packages`，那里是旧的 numpy 1.17 和 ROS 的包。已核对：相机抓帧（DDS RPC 写入）正常，状态延迟 1–3 ms，机器人上的测试全部通过。

**XFeat 源码**：`third_party/accelerated_features` 的 `modules/` 和 `weights/xfeat.pt`（Apache-2.0）要拷到扩展坞同一路径下。

**踩过的两个坑**：
- JetPack 版 torch 在 **CPU** 上跑这个网络，输出全是 NaN，所以自动模式不会选 torch 的 CPU 路径。
- Orin 默认用 TF32 做卷积，logits 最多会偏 0.2，导致只有 30% 的特征点和 ONNX 一致。关掉 TF32 后输出差别在 1e-4 以内，99.4% 的特征点一致。

单帧耗时（扩展坞，`now2.jpg`）：

| | CPU（onnxruntime，2 线程） | GPU（torch CUDA，float32） |
|---|---|---|
| 特征提取，每帧 | 51 ms | 34 ms |
| 其中：网络本身 | — | 9.6 ms |
| 其中：去畸变和裁剪（CPU） | 5.4 ms | 5.4 ms |
| 其中：取特征点和描述子（numpy，CPU） | 14 ms | 14 ms |
| 有先验时匹配 + PnP | 155 ms | 163 ms |
| 工作进程启动 | 0.8 s | 6.4 s |

上表是只把网络放到 GPU 时的数字。剩下的大头是 numpy 后处理和 PnP，于是后来把除 PnP 以外的部分也挪到了 GPU：

### 整条流程上 GPU（2026-11-27）

| 步骤 | GPU 版（`go2_visual_gpu.py`） | CPU 参考（不改，作为回退） |
|---|---|---|
| 去畸变 | `GpuUndistort`：原图经 pinned 内存上传，按 `go2_camera` 的 CV_16SC2 映射（整数像素 + 1/32 小数）做 4 点 gather。权重是 k/32 的乘积，float32 下精确，舍入方式和 cv2 相同 | `Go2Camera.virtual`（cv2.remap） |
| 网络 | `XFeatCuda`，float32，TF32 关闭 | onnxruntime |
| 后处理 | `xfeat_post`：softmax、8×8 还原成热图、`max_pool2d` 5×5 NMS、阈值 0.05、最近邻 × 双线性打分、稳定排序取前 n 个、双三次采样描述子、L2 归一化 | `r1_xfeat.keypoints_from_outputs` |
| 匹配 | `GpuViews`：启动时把全部 1880 张图的描述子以 fp16 一次性放上 GPU（约 240 MB）；`mutual_nn` 和 `guided` 对 k 张候选图批量计算，只把下标拷回。投影仍用 numpy 算，所以“哪些点在窗口内”和 CPU 完全一致。`vote_views` 分批计算 | `r1_loc_lite.mutual_nn / guided / vote_views` |
| PnP | CPU：`go2_pnp.pnp`（P3P LO-RANSAC，见下文“PnP”）；`pnp="r1"` 换回 `r1_loc_lite.pnp` | `go2_pnp.localize_lite`（CPU 匹配 + 同一个 PnP） |

`VisualLocalizer` 在网络是 `torch-cuda` 时自动启用这套 GPU 流程（`features`、`near`、`check`、`around`）。`r1_xfeat.py` 和 `r1_loc_lite.py` 没有改动（和 r1-site-deployment 分支逐字节相同）。代码只用到 torch 2.1 已有的接口。

**和 CPU 的一致性**（服务器，RTX 5090，`data/go2/site_1027/visual_bench` 的 10 张图）：
- 去畸变：和 cv2.remap 逐像素相等，最大差 0。
- 特征点：100% 在 1 px 以内，描述子余弦相似度的中位数是 1.000000。分数恰好相等的点有时会交换先后顺序。
- 定位：5 张能定上的图（now2、f0、f5、f6、f7），位姿差 0 m / 0°，内点数相同；定不上的 f1–f4 两边都定不上。用同一组特征时，GPU 匹配给出的下标和顺序都和 numpy 一致，所以 PnP 的结果也逐位相同（两种 PnP 都如此：`go2_pnp` 的随机数有固定种子）。
- 扩展坞上网络本身和 ONNX 的一致率是 99.4%（Orin 的卷积结果和 x86 上的 onnxruntime 有 1e-4 量级的差别），所以那里的位姿会有很小的差异。

**基准测试**（两条路径都跑，并比较结果）：

```bash
python scripts/local/go2_visual_bench.py --device cuda onnx            # 默认用 visual_bench 里的图和 priors.json
python scripts/local/go2_visual_bench.py --device cuda --repeat 50 --json /tmp/bench.json
python scripts/local/go2_visual_bench.py --pictures data/go2/site_1027/visual_bench/cam.jpg --around 0 0 1000   # 整图投票
```

`data/go2/site_1027/visual_bench/`（不进 git，需要和现场数据一起拷到扩展坞）里有 now2.jpg、f0–f7.jpg、cam.jpg，以及 `priors.json`（每张图的机身先验位姿和 IMU 姿态）。脚本输出每一步的中位数耗时：decode、undistort、network、post、match、pnp、total，以及 GPU 显存（加载后占用和 `max_memory_allocated`）。

服务器上的中位数（ms，10 张图，各重复 20 次；CPU 版 onnxruntime 2 线程）：

| | decode | undistort | network | post | match | pnp | total |
|---|---|---|---|---|---|---|---|
| GPU | 4.5 | 0.9 | 2.1 | 3.6 | 1.6 | 41.5 | 54.9 |
| CPU | 4.3 | 0.7 | 8.2 | 3.8 | 9.6 | 42.0 | 70.7 |

- GPU 显存：加载后 251 MB（地图描述子），峰值 403 MB。工作进程加载 0.6 s（torch 初始化不计）。
- 整图投票（`around`，半径 1000 m，1880 张图）：GPU 101 ms，CPU 3.07 s。
- 扩展坞上的数字：**待测**。

以上是换 PnP 之前的数字（`--pnp r1`）。

### PnP（2026-11-27）

原来的 PnP（`r1_loc_lite.pnp`）是 cv2 EPnP RANSAC：每个假设取 5 个点，置信度 0.9999。实测第一轮（描述子直接匹配）在最终阈值 1.6 px（`reproj 4 × 384/960`）下的内点率只有 6–21%，第二轮（引导匹配）10–17%，所以每次都跑满 500 次，两轮合计约 42–54 ms；定不上的图也要跑满 500 次（约 19 ms）。

现在 Go2 用 `scripts/local/go2_pnp.py`，参数和返回值与 `r1_loc_lite.pnp` 相同：

| 改动 | 默认值 | 作用 |
|---|---|---|
| 最小解换成 P3P（3 点），numpy 批量求解（Grunert 四次方程用伴随矩阵求根，三角形标架求旋转） | `solver="grunert"`，每批 `batch=64` 个样本 | 内点率为 e 时样本全对的概率从 e⁵ 变成 e³；`"ap3p"`/`"p3p"` 用 cv2.solveP3P 逐个求，结果相同但慢 |
| 假设打分用 float32 批量投影，阈值放宽 | `ransac_mul=2.0`（3.2 px） | 3 点解比最终解噪声大，2 倍阈值下内点率约翻倍；最终计数仍用 1.6 px |
| 自适应迭代次数 | `conf=0.999`，`min_iters=50`，上限仍是 `iters`（500） | 好的图 80–230 个样本就停 |
| 每找到更好的假设就做局部优化（LO-RANSAC：内点上 LM → 重新计数，最多 `lo_rounds=3` 轮） | | 内点计数更接近真实内点率，迭代提前结束 |
| 预筛 | `preempt=128`，`preempt_top=4` | 每批假设先在 128 个固定匹配上打分，只把前 4 个在全部匹配上打分 |
| 第二轮从第一轮的位姿出发 | `pnp_guess=True`；`guess_iters=None`（仍做完整的自适应 RANSAC） | 第一轮位姿先作为一个假设做局部优化；`guess_iters=0` 是“跟踪模式”，不再采样 |
| 第一轮至少 13 个内点才做引导匹配 | `go2_pnp.FIRST_MIN=13`（`first_min=`） | 见下面的“误定位” |
| 保留原来的收尾 | | 在“附近库图”坐标系里解；最后在内点上从 RANSAC 位姿和“没有移动”两处各做一次 LM，取解释匹配更多的那个 |

随机数种子固定（`seed=0`），同样的匹配总是给出同样的位姿。`VisualLocalizer(pnp="r1")`、服务的 `--visual-pnp r1`、`go2_visual_loc.py --pnp r1`、`go2_visual_bench.py --pnp r1 go2` 都可以换回原来的 PnP 做对比。CPU 回退路径（`--visual-device onnx`）也用同一个 PnP（`go2_pnp.localize_lite`，匹配仍是 `r1_loc_lite` 的函数）。

**耗时**（服务器，`go2_visual_bench.py --device cuda --pnp r1 go2 --repeat 10`，中位数，ms）：

| | match | pnp | total |
|---|---|---|---|
| 原 PnP（`--pnp r1`） | 4.2 | 42.1 | 63.0 |
| `go2_pnp` | 4.7 | 9.3 | 29.6 |

单张图的 pnp（两轮合计，ms）：now2 49.5 → 9.7，f0 49.0 → 9.2，f5 54.0 → 9.4，f6 45.2 → 15.0，f7 43.3 → 12.2，f3 40.9 → 12.7；定不上的 f1/f2/f4 约 19 → 6–7。

各项改动的贡献（9 张有先验的图，pnp 阶段耗时之和，ms）：

| 配置 | pnp 合计 | 说明 |
|---|---|---|
| 原 PnP | 343 | |
| AP3P（cv2）+ 自适应，打分阈值 1 倍 | 171 | 内点率低，大多还是跑满 500；f7 只有 38 个内点，没定上 |
| + 打分阈值 2 倍 | 134 | 好的图提前停止；f7 恢复 |
| + 预筛 128/4 | 126 | |
| + numpy 批量 Grunert P3P，每批 64 | 88 | Python 循环里的 cv2.solveP3P 和逐批开销是大头 |
| + 第二轮从第一轮位姿出发（默认） | 88 | 时间不变，内点数更稳 |
| 跟踪模式 `guess_iters=0`（选项） | 68 | f7 的内点从 74 降到 65 |

float32 批量打分本身：100 个假设 × 1000 个点，float64 einsum 10 ms，float32 矩阵乘 0.9 ms。

**结果对比**（同一组 GPU 特征）：

| 图 | 原 PnP 内点 | 新 PnP 内点 | 位姿差 |
|---|---|---|---|
| now2 | 98 | 96 | 0.032 m / 0.12° |
| f0 | 96 | 100 | 0.061 m / 0.09° |
| f5 | 158 | 161 | 0.099 m / 0.26° |
| f6 | 58 | 59 | 0.014 m / 0.07° |
| f7 | 72 | 74 | 0.074 m / 2.34° |
| f1、f2、f4 | 定不上 | 定不上 | |
| f3 | 27（< 40，不算） | 26（< 40，不算） | |

位姿差达不到“2 cm / 0.5°”，因为原 PnP 自己就做不到：同一组匹配只打乱顺序，它的位姿就会变 0.1–0.2 m、约 1°（f7 最多 10°），内点数变 ±10%。把每张图的特征点顺序随机打乱 20 次，两种 PnP 的表现：

| 图 | 原 PnP：定上次数，内点中位数，离它自己默认结果的中位距离 | 新 PnP：同左（离原 PnP 默认结果） |
|---|---|---|
| now2 | 20/20，96，0.04 m / 0.4° | 20/20，91，0.07 m / 0.4° |
| f0 | 20/20，102，0.09 m / 0.5° | 20/20，107，0.04 m / 0.2° |
| f5 | 20/20，165，0.03 m / 0.2° | 20/20，169，0.05 m / 0.1° |
| f6 | 18/20，62，0.03 m / 0.5° | 20/20，64，0.03 m / 0.3° |
| f7 | 16/20，64，0.07 m / 1.8° | 16/20，68，0.06 m / 1.5° |
| f1–f4 | 0/20 | 0/20 |

**误定位和第一轮门槛**：P3P LO-RANSAC 搜得比原来的 EPnP RANSAC 更彻底。在定不上的图上，它的第一轮能在杂乱匹配里凑出 8–12 个“内点”（f1、f4，30 个种子），原来的大多凑不到 8 个就放弃了。引导匹配再在这个位姿附近收集到 25–45 个内点。只用 8 个内点的门槛时，f4 在默认种子下以 45 个内点“定上”了（20 个种子里 1 次；位姿离激光先验 4 cm / 2.3°，用原 PnP 在同一组引导匹配上也能得到 38–49 个内点，所以原来定不上 f4 主要是第一轮运气不好）。为了不放过这种边缘情况，第一轮要求至少 13 个内点：f1–f4 在 20 个种子和 20 种匹配顺序下都定不上；f7（最弱的真图，第一轮 8–18 个内点）在打乱顺序时 16/20 定上，和原 PnP 一样。

**候选核对**：对 9 张有先验的图，用先验加 11 个对手候选（沿朝向 ±1/2/3 m、横移 ±0.8 m 并转 25°、掉头 180°、转 ±40°）调用 `VisualLocalizer.check`，`agree` 取 0.75 m / 20° 和 2 m / 25° 两组。两种 PnP 都没有确认任何错误候选：要么确认先验（f0、f5、f6、f7），要么不确认（now2：+1 m 的候选内点更多，margin < 1.5；f1–f4）。

**测试**：`tests/test_go2_pnp.py`（合成数据：已知位姿，外点 50–80%，位置 < 3 cm、角度 < 0.3°；纯外点没有结果；Grunert P3P 和真值一致；`solve(impl="r1")` 和原函数逐位相同；CPU `localize_lite` 两种 PnP 都能定上）。`tests/test_go2_visual_gpu.py` 里加了 GPU 和 CPU 用新 PnP 给出相同答案，以及 10 张现场图上新旧 PnP 定上的图相同、位姿差 < 0.15 m / 3°。

**扩展坞上要测**：`go2_visual_bench.py --device cuda --pnp r1 go2 --repeat 20`，看 pnp 阶段的中位数和 p90（服务器上 Python 开销占比大，Orin 上的比例可能不同；如果 Grunert 不比 `--pnp-opts '{"solver": "ap3p"}'` 快，就换 ap3p）；看 f1–f4 仍然定不上，f7 仍能定上；实际导航时记录 `check` 的 margin。

## 扩展坞上的依赖

venv 里离线安装了 `onnxruntime==1.16.3`（CPU 版）和 `opencv-python-headless==4.10.0.84`，两者都是 aarch64 / cp38 的 wheel，放在 `~/supernav-go2/wheels/`，没有改动系统 Python。

```bash
source ~/supernav-go2/env.sh && cd ~/supernav-go2/wheels
pip install --no-index --find-links . onnxruntime==1.16.3 opencv-python-headless==4.10.0.84
```

服务启动时，如果找到 `<现场>/visual/db.npz` 并且相机可用，就会自动启用相机定位。`--no-visual` 只用激光；`--visual-period` 设置核对间隔；`--visual-stop` 让相机和激光不一致时暂停导航；`--visual-threads` 设置工作进程的线程数（默认 2）。

## 实测（2026-11-27）

**扩展坞**（Orin NX，4 核 CPU，onnxruntime CPU）：

| 步骤 | 耗时 |
|---|---|
| XFeat | 60–100 ms |
| 有先验时匹配 + PnP | 230–350 ms |
| 起点时核对 5 个候选 | 约 1.5 s |
| 整图投票（`around`） | 22 s，太慢，导航里不用 |

**离线检验**：用早先拍到的走廊画面 `cam.jpg` 测试：

- 整图投票得到 (1.45, 0.0)、朝东。在 Go2 高度渲染的 3DGS 画面和这张照片几乎一样，所以位置和朝向都对。
- 以激光的 5 个候选为先验时，只有底边走廊那个候选落在附近，其余 4 个都不成立。
- 但相机解出的位置和激光候选沿走廊方向差约 1.5 m，所以按 2 m 的阈值才算确认。这个偏差来自临时内参，见下文。

**失败的帧**：贴着办公室玻璃门拍的几帧（门内的 3DGS 渲染很差），以及机器人趴下时拍的帧（相机离地太低，库里没有这种视角），都定不上。

**还没做的**：在真机服务里实际跑通“起点由相机选定”和“行进中核对”这两条流程。逻辑只在测试里用替身相机验证过（`tests/test_go2_visual.py`）。

## 标定（2026-11-27 完成）

方法是 3DGS 自标定：

1. 机器人在 `site_1027` F1 (−1.6, 0.0) 处原地分 8 步转了约 245°，每步停稳后拍一帧，同时记下激光/里程计位姿和 IMU 姿态。
2. 每帧在记录的位姿上渲染广角 3DGS，用 DISK + LightGlue 和实拍匹配，3D 点取渲染深度。
3. 用鲁棒最小二乘（soft-L1）一起解：
   - 内参：焦距、主点、k1、k2；
   - 相机在机身上的安装位置：前移、离地高度、俯仰、偏航；
   - 整体的位置和朝向偏移。
4. 在解出的位姿上重新渲染、匹配，共迭代 4 轮，结果稳定。

| 量 | 结果 | 原来的临时值 |
|---|---|---|
| 焦距（1920×1080） | 1160.1 px | 926.5 |
| 主点 | (992.5, 525.2) | (960, 540) |
| 畸变 k1、k2 | −0.312、0.067 | 0、0 |
| 相机前移（离机身中心） | 0.396 m | 0.30 |
| 相机离地高度 | 0.407 m | 0.33 |
| 俯仰 / 偏航 | 0.2° / 3.5° | 0° / 0° |

**残差**：中位 15 px，只有约 8% 在 4 px 以内。主要来自场景变化：有一扇玻璃门扫描时关着、现在开着。去畸变后的实拍和渲染图逐帧对比，基本重合。另外，整体朝向偏移解出来是 −2.7°，说明当时的激光朝向偏了约 2.7°。

**标定之后的检验**：

| 测试 | 标定前 | 标定后 |
|---|---|---|
| 标定帧，有先验时 | — | 8 帧中 4 帧定上，与激光差 0.08–0.20 m、朝向差 −2.5° 到 −6°。另外 4 帧是透过开着的门看进办公室，或只有白墙，定不上 |
| 独立的一帧（`now2.jpg`），整图投票 | 与激光差 1.6 m | (−1.76, −0.12)、178°，与“激光 + 相机”选出的起点差 0.2 m |
| 真机整层搜索 | 相机对所有候选都是 0 内点 | 第一轮激光有 9 个候选，相机没分辨出来；第二轮 4 个候选，相机选定起点 (−1.57, −0.02)、20° |
| 定位后每 5 s 的核对 | 一直报不一致 | 7 次全部一致：相差 0.08–0.18 m，内点 58–84；激光重定位 42/42 被采用 |

配置文件是 `data/go2/camera/go2_camera.json`（不进 git），视觉地图已经按新参数重建。以后重新标定的步骤相同：原地转一圈拍照，再按上面的方法求解。求解脚本这次放在临时目录，还没整理进仓库。

### 后处理和匹配放哪里（2026-11-27，Orin NX 实测）

`--visual-post` 和 `--visual-match` 默认都是 `gpu`。“混合”方案（两者都设为 `cpu`，只把网络留在 GPU）在 Orin 上并不更快。用 `go2_visual_bench.py --device cuda --mode hybrid gpu --pnp go2` 测 10 张图，取中位数：

| 模式 | 解码 | 去畸变 | 网络 | 后处理 | 匹配 | PnP | 总计 | 显存峰值 |
|---|---|---|---|---|---|---|---|---|
| 全 GPU（默认） | 15.0 | 4.4 | 10.7 | 28.5 | 35.9 | 27.1 | 122.6 ms | 339 MB |
| 混合 | 15.7 | 5.9 | 15.5 | 14.4 | 24.9 | 29.8 | 125.9 ms | 12 MB |

单看后处理和匹配，CPU 确实更快。但混合方案的网络这一步要把整张输出图拷回 CPU，耗时多了约 5 ms；表里漏了解码这一列：1080p JPEG 的 `cv2.imdecode` 在 Orin 上约 15–18 ms（换成硬件 `nvjpegdec` 约 12 ms，收益小，没换）。两种模式的定位结果逐张完全相同。显存紧张时可以改用混合方案。

### 后处理和匹配提速（2026-11-30，Orin NX 实测）

在 Orin 上逐段计时后发现，GPU 后处理和匹配慢的原因不是计算量：

- **后处理：** 每发一个 GPU 小操作，CPU 端要花约 30–40 µs。双三次采样原来做 16 次 `_gather`，每次约 10 个操作，单这一步就要 19 ms；双线性打分另要 6 ms。现在改成一次取齐 4×4（或 2×2）个邻点，再按原来的顺序累加。x、y 两个方向的三次插值权重也合并成一次计算。
- **匹配：** `topk(2)` 在 (3, 1024, 1024) 上每次要 8.6 ms，每次定位要调用两次。现在改成两次取最大值：先取最大，把它屏蔽掉，再取一次。这和 `r1_loc_lite._best_two` 的做法相同，出现并列时也取第一个。`masked_fill` 改成了原地操作。

用基准脚本跑 10 张图、每张 20 次，取中位数（单位 ms）：

| | 解码 | 去畸变 | 网络 | 后处理 | 匹配 | PnP | 总计 | 显存峰值 |
|---|---|---|---|---|---|---|---|---|
| 改之前 | 14.9 | 4.4 | 10.5 | 28.4 | 36.2 | 27.3 | 123.8 | 333 MB |
| 改之后 | 15.0 | 4.4 | 10.6 | **12.6** | **17.3** | 27.2 | **89.6** | 333 MB |

新旧两版在 10 张图上的输出逐位相同：关键点和描述子、相互最近邻匹配、引导匹配、最终位姿都一样，服务器 5090 和 Orin 上都核对过。剩下的时间主要花在 Orin 的显存带宽和零碎操作的调度上。再压就要改用 FP16 或者把运算融合起来，那样结果就不能保证逐位相同了。
