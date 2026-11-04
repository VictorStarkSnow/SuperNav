# 本机复现记录

目录：`/home/xle/project/SuperNav`
源码版本：`6a6d1ef5b7e637942117aed66eccce2bbc741966`

## 当前结果

- 独立 Conda 环境 `supernav`，Python 3.12.15。
- 后续已安装独立 `habitat-gs` 环境（CUDA 12.8 / RTX 5090），公开房间渲染/寻路、合成高斯渲染和 SuperNav bridge 验证通过，详见 `HABITAT_SETUP.zh-CN.md`。
- 网页 Session 可选 `van-gogh-room.glb` 查看真实仿真记录，或选 Demo 查看程序化演示。
- 安装项目及 agents、evaluation、test 依赖；`pip check` 通过。
- 全部仓库测试：575 passed（25.69 秒），日志 `logs/pytest.log`。
- 官方网页 demo 已启动：<http://localhost:8765>；局域网 <http://192.168.110.221:8765>。
- 官方 demo 是程序化绘制房间和示例轨迹，不调用模型或真实模拟器，不代表导航成功率。
- Geometry Executor 的配置 dry-run 通过，产物在 `data/runs/config-smoke-*`，只验证配置和提示词生成。
- 公开 HabitatGS-Benchmark 下载到 `/home/xle/datasets/habitatgs-benchmark`，固定版本 `4a8fe5cf654c1d19f0c3c992720d3c4f57844f12`。21 个文件校验通过，ObjectNav 和 Multi-ObjectNav 各 150 个任务通过 schema 校验。

## 启动与使用

```bash
source /home/xle/miniconda3/etc/profile.d/conda.sh
conda activate supernav
cd /home/xle/project/SuperNav
./scripts/local/start_web.sh
```

当前服务已运行，不要重复占用 8765 端口。日志 `logs/web.log`，PID `logs/web.pid`。
可以用 `SUPERNAV_WEB_PORT=8766 ./scripts/local/start_web.sh` 在另一端口启动。

配置验证：`./scripts/local/dry_run.sh`。测试：`python -m pytest -q`。

## 依赖复用

已有项目环境使用 Python 3.10，不能将其 PyTorch/NumPy 等二进制扩展复制进 Python 3.12 环境。安装优先使用 pip/Conda 缓存，安装日志包含 51 条 `Using cached` 记录；未改动已有项目环境。浏览器验证复用了 gae 环境的 Playwright 和已有 Chromium。当前 demo 不需要 PyTorch，不额外下载大型 GPU 依赖。

完整依赖版本：`data/reproduction/requirements-lock.txt`、`data/reproduction/environment.yml`。

## 真实导航尚未完成的原因

官方公开基准只有标注和资产清单；70 个场景的 140 个匹配运行文件（约 12.9 GB）并未随标注发布。官方说明源压缩 PLY 不等于运行用 PLY，且尚未提供完整转换和匹配 NavMesh 获取流程。不能重命名源文件或任意重建 NavMesh 冒充基准资产。

实际执行 `supernav prepare habitatgs`，因缺少 `interior_0010_840154/0010_840154.gs.ply` 停止，详见 `logs/prepare-habitatgs.log`。初次部署时未安装 Habitat-GS；后续已完成独立环境安装和真实小场景验证，见 `HABITAT_SETUP.zh-CN.md`。仍没有生成论文 SR/SPL。AI2-THOR demand-driven 数据集同样尚未公开。

Habitat-GS 已安装；继续正式基准仍需要匹配官方哈希的场景 PLY/NavMesh，以及可用的多模态模型客户端/认证。随后按 `docs/release/zh/habitatgs-benchmark.md` 转换任务、运行并独立评分。模型凭据不要写入本记录或版本库。

证据：`logs/benchmark-verify.log`、`logs/dry-run.log`、`logs/pytest.log`、`data/reproduction/web-demo.png`。
