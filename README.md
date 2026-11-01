# 03_vehicle_prediction — v5.1

## Python + CarSim 操纵稳定性控制（服务器训练）

新入口为 `stability_control`：驾驶员给定期望转向和车速，独立纵向 PI 产生基准转矩，SAC 学习零和四轮转矩修正与附加转向。当前车辆反馈与未来 0.1/0.3/0.5 秒 beta/横摆响应共同进入策略，预测器冻结，实际方向盘限制 ±81°。原始 CarSim 输入输出持续记录。本流程不使用 MATLAB/Simulink。

**正式训练在 Windows 服务器执行。** 本次本机只完成代码审查、离线测试和无参数更新的 CarSim 短程验证；未训练新策略。完整环境、配置、训练/续训/评估命令见 [服务器交付说明](docs/STABILITY_SERVER.md)，验证见 [本次审查与基线记录](reports/stability_validation_20261030.json)。

```powershell
conda env create -f environment.yml
conda activate vehicle-response-rl
python scripts/prepare_pretrained.py
python scripts/check_stability.py --config configs/stability_server.yaml
```

设置 YAML 中服务器的 CarSim 数据库路径后再做原生检查。`train_stability.py` 默认也是检查；只有显式 `--mode train` 才会更新 SAC。反馈 SAC 和预测 SAC 使用独立配置、独立训练，不能复用旧圆轨迹策略。所需 `rl_yuran` 源码和冻结预测器压缩包已随仓库提供，不依赖本机 E 盘目录。

历史圆轨迹原型保留在 `control_integration` / `train_joint.py`，说明见 [旧集成记录](docs/RL_YURAN_JOINT_TRAINING.md)。它曾完成 1000 回合但未实现稳定跟踪，见 [历史结果](reports/sac_results_20261030/results.json)。该原型的目标与本次操稳任务不同，新入口拒绝载入其 checkpoint。

以下是独立预测器工程的说明：deepSI 原生 MLP-SUBNET，10 状态、5 最终输入、20 ms、20 步历史，冻结包无需原训练数据即可推理。

## 拉取到本地使用

GitHub 私有仓库：<https://github.com/reingorcement/vehicle-response-prediction>。
仓库包含已验证的第 166 epoch best 预测包，普通推理不需要原始数据或再次训练。
本地 SAC/DSAC、CarSim 环境及训练入口继续由现有控制工程提供；接入说明见 [LOCAL_CONTROL_INTEGRATION.md](docs/LOCAL_CONTROL_INTEGRATION.md)，其中包括 Windows PowerShell 与 Linux 的环境命令。

```bash
git clone https://github.com/reingorcement/vehicle-response-prediction.git
cd vehicle-response-prediction
# 在 Python 3.11 环境中执行：
python scripts/prepare_pretrained.py
python -m pip install -r exports/subnet_v51_20261027_seed42_release/requirements-lock.txt
python -I scripts/verify_export.py exports/subnet_v51_20261027_seed42_release --device cpu
python scripts/offline_example.py exports/subnet_v51_20261027_seed42_release
```

`artifacts/` 中的 ZIP 和校验文件会随普通 `git clone` 下载，无需 Git LFS；解压脚本校验内容且不会覆盖不同版本。权重维持原 best，续训未改善验证指标。预测器输出 `[B,25,10]` SI 状态和可选六维 beta/AVz 特征；不能将新特征直接拼到旧 actor 输入而仍假定旧策略权重兼容。

## CarSim 2024.1 SAC 服务器实验结果

2026 年 11 月 2 日已完成冻结策略的 16 回合通道干预诊断：高速低频退化主要出现在附加转向通道，转矩及交互抵消部分损失。原实现、预测计划和 μ=0.9 保持不变，新增网络更新为零。详见 [通道诊断报告](reports/channel_diagnosis_20261102_020850/README.md) 与 [原始记录 Release](https://github.com/reingorcement/vehicle-response-prediction/releases/tag/channel-diagnosis-20261102)。

已完成 2026 年 10 月 30 至 31 日的 1000 回合 predictive SAC 训练、20 回合确定性评估和固定 μ=0.9 的压力验证。30 km/h 原工况横摆跟踪 RMS 降低 57.46%，但同波形下 55 至 80 km/h 存在局部退化。详细结果、幅值与相位分析、预测输入假设诊断及复算命令见 [实验报告](reports/stability_server_20261031/README.md)。完整原始回合、原生输出和最终 SAC 检查点见 [实验 Release](https://github.com/reingorcement/vehicle-response-prediction/releases/tag/stability-server-20261031)。

## 服务器工程与监督训练记录

以下保留上游服务器的历史记录与 `.venv/bin/python` 命令。本机 CarSim/SAC 工程统一使用上方的 `vehicle-response-rl` conda 环境。

数据根目录：`/mnt/sdb2/Workspace/zhangyu/dataset/carsim_data`。唯一候选来源为 `manifests/prediction_stage1_joint.jsonl`；不递归混入诊断、归档或历史 RL 数据。原始数据和旧工程只读。所有实验使用唯一 run id，目录存在即失败。

- `predictor/data.py`：按名称映射、真实连续有效片段、训练集归一化与原生容器适配。
- `predictor/model.py`：原生 SUBNET 薄封装；只注册归一化 buffer、适配张量连续布局。
- `predictor/api.py`：SI 推理与真实历史预热缓冲。
- `vendor/deepSI/`：从固定 commit 取回的原样源码和许可证，`SOURCE.json` 的 Git blob SHA 已逐文件核对。
- `vendor/legacy_reader/`：从旧工程复制的只读读取器，经字段、单位、哈希和时序复核；导出包不依赖它。
- `configs/data_selection.json`：在训练前冻结的 float32 信号去重及跨集合重复窗口排除规则。原分组划分保留。
- `reports/audit_final/`：全部 1,238 个候选回合的审计；`reports/selected_data.json` 为筛选后的实际集合。
- `runs/`：隔离保存 smoke、正式训练、best/last、曲线和测试。
- `exports/`：可移植源码与权重包。调用见 [DEPLOYMENT.md](DEPLOYMENT.md)。

现有 `.venv` 以 Python 3.11 创建，复用原环境已安装的 PyTorch 2.10.0+cu128 等包；新增依赖只安装在本工程 `.venv`。运行时不导入旧控制工程。可用以下命令复现（`RUN_ID` 必须使用新的目录名）：

```bash
PYTHONPATH=. .venv/bin/python -m pytest -q tests
CUBLAS_WORKSPACE_CONFIG=:4096:8 .venv/bin/python scripts/train.py \
  --index ../dataset/carsim_data/manifests/prediction_stage1_joint.jsonl \
  --run RUN_ID --device cuda:0
.venv/bin/python scripts/evaluate.py \
  --index ../dataset/carsim_data/manifests/prediction_stage1_joint.jsonl --run RUN_ID
.venv/bin/python scripts/report.py RUN_ID
.venv/bin/python scripts/export.py RUN_ID
```

正式配置：seed=42，Adam 1e-3，batch=1024；实测吞吐约为 batch=256 的四倍，因此扩大 batch。训练窗口 stride=5（100 ms），每 epoch 为一次无放回打乱后的全窗口遍历，原生 batcher 丢弃不足整 batch 的尾项。最多 200 epoch；固定验证集未来 25 步 NMSE 连续 20 epoch 不改善早停。验证 stride=25；测试 stride=10 并补终端合法窗口。batch/stride/实际更新数及数据源哈希均在 run 配置中保存。10 个状态／26 个标签权重均为 1。

数据原有 test 已参与旧研究，只能称固定基准。未确定控制容差，不给 Gate A 控制准入结论；Gate B/C 仍由另一主机验证。`reports/audit*` 与早期失败 smoke 保留用于溯源，最终采用的版本在交付报告说明。

仓库内审计报告记录的是训练服务器历史路径，推理不会访问这些绝对路径。原始数据、`.venv`、完整 `runs/` 和优化器状态不随仓库上传。重新监督训练需另行准备相同契约的数据及 manifest；从原第 166 轮精确续训还需服务器保留的父 run（含对应 Adam 状态），可移植预测 ZIP 仅包含推理所需权重。

已完成首版 P0–P4：正式运行 `subnet_v51_20261027_seed42`，186 epoch 早停，best 为第 166 epoch。完整结果和已知不足见 [交付报告](DELIVERY_REPORT.md)。最终包为 `exports/subnet_v51_20261027_seed42_release.zip`，同目录有 SHA-256 校验文件。CPU/GPU golden 和独立 CPU 全测试复算已通过，最终 ZIP 解压后也已独立加载校验。该工件尚不具备已验证的闭环控制准入结论。

随后完成受控续训 `subnet_v51_20261027_seed42_lr1e4`：从第 166 轮 best 和对应 Adam 动量恢复，学习率 1e-4，最多追加 50 epoch、patience=10。实际追加 10 epoch 后无改善早停；新增轮次最低验证 NMSE 为 0.003390868，原 best 为 0.003324740。因此保留原模型与原 ZIP，本次没有使用测试集重选模型。配置、逐轮记录、曲线及校验结果见 [续训报告](reports/subnet_v51_20261027_seed42_lr1e4/REPORT.md)。复现命令为 `.venv/bin/python scripts/continue_training.py --parent subnet_v51_20261027_seed42 --run NEW_RUN_ID --device cuda:0`；加 `--smoke` 可做独立的 5 batch 试运行。
