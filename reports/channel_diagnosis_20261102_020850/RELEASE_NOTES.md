完成原 last.pt 的 4 工况 × 4 模式通道干预诊断，共 16 个独立 20 秒 CarSim 2024.1 回合。

- 8 个 zero/full 复现的横摆 RMS、时钟、驾驶员波形、参考和初始状态与原记录完全一致。
- 无原生失败、无重跑、无约束违规；μ=0.9；所有网络冻结，新增更新为零。
- 70 km/h 的幅值损失主要出现在含附加转向的模式；转矩及交互抵消部分退化。
- 30 km/h 的主要相位收益来自转向；60 km/h、0.7 Hz 的主要收益来自转矩，组合进一步改善。
- 已复算 16000 步 actor/分配器/预览，以及 320 个真实历史预测窗口。

[完整报告](https://github.com/reingorcement/vehicle-response-prediction/blob/feat/predictive-stability-control-20261030/reports/channel_diagnosis_20261102_020850/README.md)

附件包含本轮 16 回合原始 NPZ、原生 PAR/echo/log、配置与身份记录、报告、图表及新增源码。解压到该仓库根目录，保留目录层级。
原 SAC checkpoint 没有改写，仍使用 stability-server-20261031 Release 的同一 last.pt；本附件不重复打包该 104 MB 文件。

本轮结束后停止；提出的速度混合训练方案尚未执行。
