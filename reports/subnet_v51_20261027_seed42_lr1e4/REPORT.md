# v5.1 受控续训报告：subnet_v51_20261027_seed42_lr1e4

结论：本次降学习率续训未改善验证指标，保留原第 166 epoch best 和原交付包。现有数据上继续增加相同训练轮数没有得到本次实验证据支持。

从原 best 第 166 epoch、Adam 第 17762 步恢复。追加 10 epoch / 1070 次更新后触发连续 10 epoch 无改善早停；训练阶段耗时 40.06 秒，不含数据哈希复核。新增轮次中最好的为第 8 轮（累计第 174 轮），仍劣于原 best。

固定 deepSI commit `3851ebda19144c658e0efc9beed25d3c916ed8d5` 的原生 SUBNET：10 状态、5 最终 SI 动作、20 ms、20 步历史、16 维隐状态、feedthrough=False。原生训练损失仍是 26 个等权标签，包含当前重构和未来 25 步；验证选模只计算未来 25 步。

Adam 学习率从 1e-3 降为 1e-4，恢复原 best 对应动量；batch=1024，seed=42，训练 stride=5，共 110254 个窗口，每 epoch 107 次更新，原生 drop-last 每轮舍弃 686 项。恢复原批次排列流；最多追加 50 epoch，patience=10。数据划分、排除掩码、训练归一化和固定验证窗口均复核一致。

训练前冻结选择规则：按验证集未来 25 步平均 NMSE 选 best；只有平均 NMSE 严格下降，且 beta、AVz 的未来 25 步 NMSE 都不高于原 best，才更新候选交付。本次不满足规则，未对新增轮次做测试集评估，也没有根据测试集调参或追加训练。

| 验证指标 | 原第 166 轮 | 新增轮次中最好（+8 轮） | 相对原模型变化 |
|---|---:|---:|---:|
| 未来 25 步平均 NMSE | 0.003324740 | 0.003390868 | +1.99% |
| beta NMSE | 0.003521031 | 0.003986289 | +13.21% |
| AVz NMSE | 0.008017218 | 0.008045700 | +0.36% |

最终选择仍为续训起点，保存的 best.pt 与原 best.pt SHA-256 完全一致。last.pt 保留本次最后一轮，仅供实验溯源，不作为部署权重。

以下是保留模型的既有固定测试基准结果，并非本次重新评测结果：

| 时域 | 原保留模型 NMSE | persistence NMSE |
|---|---:|---:|
| 0.5 s | 0.004759236 | 0.109534411 |
| 1.0 s | 0.008913275 | 0.240888299 |

原包已有 CPU/GPU golden、独立 CPU 全部 0.5 s 测试窗口复算和 ZIP 解压加载检查。本次重新核对了原 best、已发布目录每个记录文件及 ZIP 的 SHA-256，均未变更。没有创建重复导出包，也没有将续训最后一轮替换进旧包。

6 项契约/续训测试、5 batch 试运行通过；起始验证误差与父 best 完全一致。首个 smoke 因原训练后已增加的 API 输入契约检查导致全源码哈希限制过严，在训练前退出；复核该差异后只对训练使用的 model.py/data.py 强制要求与父训练完全一致。相关失败日志与空 run 保留，成功试运行使用独立目录。

模型局限：0.1 s 的 beta 等状态仍不如 persistence；原失败回合分层误差明显高于总体；仅单 seed；1.0 s 超出 0.5 s 训练时域；测试集是已多次使用的固定基准；方向盘覆盖约 ±81°，普通入口允许约 ±539°；限变化率脚本激励未覆盖普通 SAC/DSAC 快速动作分布；目标车辆、求解时序、控制容差及闭环收益仍须另一主机验证。继续相同数据训练不能补齐这些覆盖缺口。

保留导出包：`/mnt/sdb2/Workspace/zhangyu/03_vehicle_prediction/exports/subnet_v51_20261027_seed42_release.zip`。

ZIP SHA-256：`87a75657ff7ec2a083bab978b6e0eefecd1f58b3a9fa09f4b3901d3037e3027f`。

权重 SHA-256：`b0bfd6cc7aab3f76fbc479a4ee78016540de2cddba94411f8f453004f972714c`。

另一台主机解压后按包内 README.md 安装依赖，先运行：

```bash
python -I examples/verify_export.py . --device cpu
```

正常推理加载 `Predictor.load(package, device="cpu")`，调用 `predict(history_y_si, history_u_si, future_u_si)`；输入分别为 `[B,20,10]`、`[B,20,5]`、`[B,25,5]`，输出 `[B,25,10]`，从 t+1 开始且全部为 SI。历史截止 t-1，AVz 使用原生字段语义，方向盘为最终总转角。完整单位与时序见 DEPLOYMENT.md。

复现本次续训（RUN_ID 必须为未存在的新目录）：

```bash
.venv/bin/python scripts/continue_training.py --parent subnet_v51_20261027_seed42 --run RUN_ID --device cuda:0
```
