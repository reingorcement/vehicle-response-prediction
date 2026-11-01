完成 CarSim 2024.1 predictive SAC 首轮训练、原工况确定性评估和固定附着压力验证。

- 1000 回合、100 万步，从零训练；SAC 更新 990001 次，预测器冻结。
- 原工况基线与策略评估各 20 回合；压力验证 13 种配置、14 组配对、28 回合，μ 始终为 0.9。
- 30 km/h、35°、0.3 Hz 下横摆跟踪 RMS 降低 57.46%；同波形下 55 至 80 km/h 出现 1.43% 至 7.19% 的退化。
- 全部压力回合无失稳，尚未验证扩大失稳边界。详细诊断包含训练覆盖、幅值与相位、奖励分项以及输入保持假设的影响。

[结果与分析报告](https://github.com/reingorcement/vehicle-response-prediction/blob/feat/predictive-stability-control-20261030/reports/stability_server_20261031/README.md)

附件包含完整实验记录、原始回合输入输出、原生归档、部署脚本与日志，以及最终 SAC 检查点。五个 `records-partNN.zip` 为独立 ZIP；全部解压到同一干净仓库根目录，不要拼接。检查点文件放回 `runs/sac_predictive_1016caowen_20261030_155347/last.pt`。

下载后使用 `SHA256SUMS.txt` 校验附件；`release_manifest.json` 提供每个原始文件的路径、大小、SHA256 和所属附件。已安装的 CarSim 程序、许可证、Conda 环境及冗余数据库整树不在附件中。

本次发布保留既有算法、奖励、动作和控制目标，未追加训练或预测器微调。
