# 03_vehicle_prediction — v5.1

独立车辆响应预测工程，固定 deepSI commit `3851ebda19144c658e0efc9beed25d3c916ed8d5` 的原生离散 MLP-SUBNET。10 状态、5 最终动作、20 ms、20 步历史、16 维隐状态、26 标签（当前＋25 步未来）、feedthrough=False。不运行 CarSim，不实现或训练强化学习控制器。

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

## 服务器工程与监督训练记录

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
