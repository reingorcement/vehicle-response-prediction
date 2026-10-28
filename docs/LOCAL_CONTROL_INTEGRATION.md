# 本地强化学习底盘控制中的预测器接入

本仓库提供已经训练好的车辆响应预测器，以及它的监督训练和离线评估代码。
它不是完整的 SAC/DSAC 控制项目：本地继续使用已有控制器、CarSim 环境、车辆配置、奖励与训练入口。
首次接入先保持现有观测维度和策略权重，独立记录预测误差，再在控制项目中验证增强策略。
将六维预测特征直接拼接到旧 actor 输入会改变网络输入契约，旧 actor 权重不能因此自动兼容。

## 拉取与独立验证

仓库是私有的，Git 客户端需使用有访问权限的 GitHub 账号。

```bash
git clone https://github.com/reingorcement/vehicle-response-prediction.git
cd vehicle-response-prediction
```

Windows PowerShell（建议 Python 3.11）：

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe scripts/prepare_pretrained.py
.\.venv\Scripts\python.exe -m pip install -r exports/subnet_v51_20261027_seed42_release/requirements-lock.txt
.\.venv\Scripts\python.exe -I scripts/verify_export.py exports/subnet_v51_20261027_seed42_release --device cpu
.\.venv\Scripts\python.exe scripts/offline_example.py exports/subnet_v51_20261027_seed42_release
```

Linux / macOS shell（本服务器只验证了 Linux；目标系统需实际运行上述 golden 检查）：

```bash
python3.11 -m venv .venv
.venv/bin/python scripts/prepare_pretrained.py
.venv/bin/python -m pip install -r exports/subnet_v51_20261027_seed42_release/requirements-lock.txt
.venv/bin/python -I scripts/verify_export.py exports/subnet_v51_20261027_seed42_release --device cpu
.venv/bin/python scripts/offline_example.py exports/subnet_v51_20261027_seed42_release
```

目标控制环境如已有 PyTorch，先检查能否满足包内依赖。CPU 推理无需 CUDA；使用 GPU 时应安装与本机驱动兼容的 PyTorch wheel，再额外执行 `--device cuda:0` 检查。
不要安装 `requirements-server-full.txt`：它仅记录服务器环境。独立环境验证成功后，将解压的完整预测包复制到现有控制工程的依赖目录，或在控制进程中显式添加其路径。

## 最小调用

以下代码由本地控制项目调用；包路径由你实际拉取/复制的位置确定。

```python
from pathlib import Path
import sys
import torch

package = Path("/absolute/path/to/exports/subnet_v51_20261027_seed42_release")
sys.path.insert(0, str(package))
from predictor import Predictor, HistoryBuffer

# 与主控制项目共享进程时，线程设置应由该项目统一决定。
model = Predictor.load(package, device="cpu")
history = HistoryBuffer()

# 历史均为真实观测/最终动作，截止 t-1。
# history_y_si: [B,20,10]; history_u_si: [B,20,5]
# future_u_si: [B,25,5]，由调用方提供的未来最终动作方案。
future_y_si = model.predict(history_y_si, history_u_si, future_u_si)
# [B,25,10]，第 0 项为 t+1，末项为 t+25（0.5 s）。
features = model.extract_state_features(future_y_si)
# [B,6]: AVz_0.1, beta_0.1, AVz_0.3, beta_0.3, AVz_0.5, beta_0.5
```

`future_u_si` 不是预测器自动生成的，也不是 actor 的归一化输出。调用方需按既有控制工程确定未来方案，并转换成最终 SI 动作。
如果已有参考策略推演逻辑，可用 `encode` / `step` / `rollout` 逐步调用；该策略推演逻辑属于本地控制工程，当前包没有替你实现或验证它。

## 每个真实 20 ms 周期的顺序

1. reset 后调用 `history.reset()`；收集满 20 个真实连续样本前 `history.ready` 为 False。
2. 周期 t 开始时，历史只能包含截至 t-1 的真实状态与实际最终动作。当前实测 y_t 仍供原 actor 决策。
3. 从真实历史重新编码，给定未来最终动作方案，获取条件预测。不要把上次想象的状态当成本周期真实历史。
4. 在该周期实际命令确定并执行后，把 `(t_seconds, measured_y_t_si, applied_final_u_t_si)` 追加到历史。
5. 仿真 reset、终止、故障或时间断裂后清空并重新预热。不要复制初始状态凑满历史。

## 信号契约

| 项目 | 顺序与单位 |
|---|---|
| 10 维状态 | vx、vy（m/s），beta（rad），ax、ay（m/s²），原生 AVz（rad/s），四轮 omega_fl/fr/rl/rr（rad/s） |
| 5 维最终动作 | 左前、右前、左后、右后差速器输出轴替换转矩（Nm），最终总方向盘转角（rad） |
| 未来端点下标 | 0.1 / 0.3 / 0.5 / 1.0 s → 4 / 14 / 24 / 49 |

AVz 不可替换为 `yaw_rate_horizontal`。方向盘输入不是前轮转角或补偿角。
模型内部已完成训练归一化，输出已经是 SI，外部不能再次反归一化。
原始 CarSim Ax/Ay 用 g×9.80665；若控制项目先前已乘 9.8，则再乘 9.80665/9.8 一次。
完整字段、单位、求解步长 0.5 ms 与输入延迟契约见包内 `signal_contract.json` 和仓库 [DEPLOYMENT.md](../DEPLOYMENT.md)。

## 本地仍需验证的内容

0.5 s 是主训练时域，1.0 s 仅为外推压力测试。已有测试中 0.1 s 的 beta 等变量不及 persistence；失败回合误差更大。
原脚本数据方向盘约 ±81°、指令限变化率，尚未覆盖普通 SAC/DSAC 全部动作分布。
目标车辆参数、实际采样/命令时序、控制容差和增强策略闭环收益都需在本地验证。
该服务器未运行 CarSim，也未训练强化学习控制器。详见 [原交付报告](../DELIVERY_REPORT.md) 和 [续训报告](../reports/subnet_v51_20261027_seed42_lr1e4/REPORT.md)。
