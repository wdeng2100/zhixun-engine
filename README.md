# 智训引擎：工业模型的两层自进化系统

北京市大学生“人工智能+”创新大赛第 9 题“智训引擎”参赛代码。系统接手官方父模型（赛题给定的起点模型），在评测平台上按阶段连续续训：程序先给数据做体检，大模型（Qwen/Qwen3.8-27B，由平台网关调用）读体检单和策略笔记后挑选实验，多个候选从同一父模型出发同场比较，九步决策表决定上线哪一个，经验写回策略笔记。

## 提交版本

| 项 | 值 |
|---|---|
| 镜像 | `zhixun:rsi-12` |
| 阈值 | K27m（`configs/rsi/thresholds.json`） |
| 评测平台版本 | v15 |
| 团队开发仓库提交号 | `b9099703` |

提交镜像里来自本仓库的 36 个运行文件（`rsi/__init__.py`、`rsi/core/`、`rsi/harness/`、`rsi/strategy/`、`rsi/tools/` 与 `configs/rsi/thresholds.json`），以及 `docker/Dockerfile.rsi`、`docker/requirements.rsi.txt`，与开发仓库提交 `b9099703` 的内容一致；镜像中的 `harness.py` 取自官方 SDK 模板。发布镜像在 Windows 工作区构建，36 个运行文件中有 20 个为 CRLF 换行，逐字比较时先统一换行符。

## 目录

| 路径 | 内容 |
|---|---|
| `rsi/core` | 训练、预测、检查点读写 |
| `rsi/tools` | 工具箱 |
| `rsi/strategy` | 体检、大模型调用、同场比较、决策表、策略笔记、新工具编写 |
| `rsi/harness/submission.py` | 平台入口 |
| `rsi/validation` | 本机平台模拟器与评分 |
| `configs/rsi` | 正式阈值、本机数据流定义、封存数据边界、测试与复现用的阈值覆盖 |
| `docker` | 提交镜像定义与锁定依赖 |
| `scripts` | 镜像构建、数据预处理、本机模拟、联调与训练记录上传 |
| `tests/rsi` | 系统测试 |
| `docs` | 作品文档、构建与运行说明 |

## 环境与数据

- Python 3.10。依赖：`pip install -r requirements.txt`，另装 `torch==2.14.1`（CPU 版）与官方 contest-harness SDK 1.0.4。
- 官方数据包与 SDK 从比赛平台下载，放在 `data/raw/official_1_0_4/`（SDK 压缩包放在其中的 `archives/`）。
- 泛化检验用的公开数据：UCI Twin Gas Sensor Arrays（#361）解压到 `data/raw/twin_gas/extracted/` 后运行 `python -I scripts/prep_twin_gas.py`；UCI Gas Turbine CO and NOx Emission（#551）解压到 `data/raw/gas_turbine/extracted/`。

## 构建提交镜像

```bash
python scripts/build_rsi_image.py all --tag zhixun:rsi-12 --out <存档目录>/harness-rsi12.tar --report <报告路径>.json
```

步骤与核对值见 [构建与运行说明](docs/构建与运行说明.md)。

## 测试与本机模拟

```bash
python -m pytest tests/rsi -q
python scripts/rsi_validate.py trial official_B --harness rsi.harness.submission --strategy-mock --config K27msim
```

本机模拟用规则程序代替大模型。

## 文档与记录

- [作品文档](docs/作品文档_企业赛终稿.md)：设计说明、技术报告与来源声明（第 10 节）。
- [构建与运行说明](docs/构建与运行说明.md)
- 云端实验记录（SwanLab 公开项目）：https://swanlab.cn/@wdeng/zhixun-rsi-rehearsal
