# 可移植预测权重

这里提交了已独立验证的第 166 epoch best 发布包及 SHA-256 文件，约 1.2 MB，无需 Git LFS。
该文件与服务器原发布包逐字节一致。2026-10-27 的降学习率续训未改善验证指标，因此继续使用此版本。

从仓库根目录运行 `python scripts/prepare_pretrained.py` 即可校验并解压到 `exports/`。
脚本只依赖 Python 标准库；重复运行会验证已有目录，内容不一致时拒绝覆盖。

ZIP SHA-256：`87a75657ff7ec2a083bab978b6e0eefecd1f58b3a9fa09f4b3901d3037e3027f`。
`weights.pt` SHA-256：`b0bfd6cc7aab3f76fbc479a4ee78016540de2cddba94411f8f453004f972714c`。

包内含模型源码、权重、训练归一化、信号契约、依赖锁、golden 样例、测试结果和独立复现记录。
它不包含原始训练数据、训练优化器、CarSim 二进制或强化学习控制器。
原始训练数据和完整 run 仍保存在训练服务器；普通推理不需要这些内容。
