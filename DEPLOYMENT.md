# v5.1 车辆响应预测包

本包是给定未来最终动作序列下的本地预测模块。只做监督辨识；不含 SAC/DSAC、CarSim DLL 或控制训练。先阅读 `evaluation/metrics.json` 和 `evaluation/limitations.json`。1.0 s 超出训练时域，控制准入待验证。

建议 Python 3.11，先按目标机器安装 PyTorch 2.10.0（CPU 或对应 CUDA wheel），再执行：

```bash
python -m pip install -r requirements-lock.txt
python -I examples/verify_export.py . --device cpu
python examples/offline_example.py .
# 有兼容 GPU 时再执行
python -I examples/verify_export.py . --device cuda:0
```

此服务器验证了 Linux/Python 3.11/PyTorch 2.10.0+cu128。目标主机 OS、驱动及硬件尚未验证；迁移后必须运行 golden 检查。`requirements-server-full.txt` 仅为溯源，包含本机其他依赖，不要求全部安装。加载只用源码重建网络和 `state_dict`，不依赖训练 Python 对象反序列化。

```python
from predictor import Predictor, HistoryBuffer
import torch
torch.set_num_threads(1)  # 本机 batch=1 延迟测试采用单线程
p = Predictor.load('/path/to/package', device='cpu')
# numpy 或 torch，SI 单位；history 截止 t-1，不包含 y_t。
z = p.encode(history_y_si, history_u_si)      # [B,20,10], [B,20,5] -> [B,16]
yhat_t = p.predict_current(z)                # 仅当前重构诊断
z_next, yhat_next = p.step(z, u_t_si)         # [B,5] -> t+1
future = p.rollout(z, future_u_si)             # [B,H,5] -> [B,H,10]
features = p.extract_state_features(future)  # H>=25，六维带符号特征
# 或 future = p.predict(history_y_si, history_u_si, future_u_si)
```

状态顺序：`vx, vy, beta, ax, ay, avz, omega_fl, omega_fr, omega_rl, omega_rr`。
单位分别是 m/s、m/s、rad、m/s²、m/s²、rad/s 及四路 rad/s。
动作顺序：左前、右前、左后、右后差速器输出轴替换转矩 Nm，以及**总方向盘转角 rad**。不能直接输入 actor 归一化动作、前轮转角、补偿角或实测轮端转矩。`signal_contract.json` 是完整契约。

CarSim 原生值换算：速度除 3.6；Beta 及方向盘 deg 乘 π/180；AVz deg/s 乘 π/180；轮速 rpm 乘 2π/60；Ax/Ay 原生 g 乘 9.80665。若使用师兄环境已经乘 9.8 的 Ax/Ay，显式乘 9.80665/9.8，不能再次乘 g。`AVz` 与 `yaw_rate_horizontal` 不可互换。模型内部已经标准化且解码器返回 SI，外部不要再次反归一化。原 actor 的固定 min-max 映射保持自身语义。

每个真实 20 ms 周期：历史缓冲此时应截止 t-1；用真实历史重新 encode；当前实测 y_t 供原 actor 第一次决策；获得未来动作方案后 rollout。真实动作执行后，将 `(t, 实测 y_t, 实际最终 u_t)` 放入 `HistoryBuffer.append`。初始 20 个样本期间 `ready=False`，不用重复初始状态伪装预热。reset、故障或时间断裂时清空缓冲。`HistoryBuffer` 检查连续时间，直接数组 API 则要求调用者保证真实历史来源和 SI 单位。

rollout 第 0 项对应 t+1，0.1/0.3/0.5/1.0 s 对应数组下标 4/14/24/49。训练的 26 个标签包含 y_t 和未来 25 项；公共接口只需真正起作用的 H 项动作。50 步调用会提示外推。不能用真实未来状态纠正窗口内递推，也不能用上轮想象历史作为本轮真实历史。

首版训练数据为限变化率的脚本激励，尚未验证普通 SAC/DSAC 快速动作分布、目标车辆一致性或有噪声 DSAC 条件。采集器有 0.5 ms 输入延迟，部署端需核对求解时序。未来附着突变无法从历史保证预知；没有侧倾输出，不具备侧翻预测结论。目标主机的 π0/K 推演与增强策略收益属于 Gate B/C，仍需单独验证。

数据覆盖还有明显动作幅值缺口：审计中方向盘仅约 ±81°（±1.414 rad），而普通入口配置允许约 ±539°。已记录逐步最大变化约 56 Nm／6°（每 20 ms）。即使接口可以接受更大的有限 SI 数值，也不表示该区域预测已经验证，API 不替真实控制器悄悄加限幅或限速。

如另行复制了原始数据集，还可独立复算冻结的 0.5 s 测试结果（正常推理不需要数据集）：

```bash
python -I examples/reproduce_metrics.py . /path/to/carsim_data --device cpu
```
