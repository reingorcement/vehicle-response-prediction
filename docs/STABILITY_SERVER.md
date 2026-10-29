# Python + CarSim 操纵稳定性控制：Windows 服务器交付

正式 SAC 训练在用户的 Windows 服务器执行。服务器需有可用的 CarSim 2024.1 求解器、许可证和车辆数据库。本机本次交付只做代码审查、离线测试、前向推理和无参数更新的短程 CarSim 基线验证，没有训练新 SAC，也没有更新预测器。验证数据见 `reports/stability_validation_20261030.json`。

## 控制目标和信号

驾驶员给出期望方向盘转角和目标车速。独立纵向 PI 用当前车速生成四轮均分基准转矩，包含负转矩、积分抗饱和和转矩变化率限制。SAC 只学习稳定性干预：四轮附加转矩和附加前轮转向对应的方向盘修正。总方向盘转角限制为 ±81°，每轮最终转矩限制为 ±280 Nm。

四轮修正要求 `sum(delta_torque) = 0`。策略用三个独立零和坐标表达四轮转矩，再加一个转向动作，所以 actor 动作为 **4 维**，CarSim 实际输入仍为 **5 维**。分配器联合处理零和、每轮最终转矩、残差幅值及残差变化率；纵向控制器同步保留可行余量。约束保持的是指令转矩总和，同轮径下可作为纵向驱动力约束；轮胎滑移、转向和轮荷变化仍会改变实际轮胎纵向合力，不能宣称真实纵向力严格恒定。

横摆参考只由驾驶员原始转向、当前速度、转向传动比、轴距和附着约束产生，并加一阶响应滤波。SAC 自己的修正转角不能改变参考目标。奖励使用真实下一时刻反馈：横摆参考跟踪、超过 3° 软阈值的质心侧偏风险、轻量车速误差、附加干预和干预变化率。β 超过 12°、侧倾超限、横摆率超限、倒车或求解器终止结束回合。没有圆轨迹或横向位置误差目标。

CarSim 当前反馈始终进入策略。冻结预测器使用 20 个真实连续历史样本，预测未来 0.1/0.3/0.5 秒的横摆角速度和质心侧偏角。预测前提为“当前驾驶员转向 + 当前纵向基准 + 上一步实际附加干预，经约束预览后的最终输入保持 0.5 秒”。它是明确假设下的未来响应，无法预知策略尚未输出的动作，也不读取未来驾驶员指令。历史未满 20 步时预测特征为零，并给出 ready 标志。当前反馈模式 31 维，预测模式 38 维。

代码全程为 Python + CarSim DLL。参考过组内 Simulink 模型的纵向需求/稳定性分配结构，未运行、打包或依赖 MATLAB/Simulink，也没有把 ARS 后轮转向接口误用为本项目的附加前轮转向。

## 服务器环境准备

```powershell
git clone --branch feat/predictive-stability-control-20261030 https://github.com/reingorcement/vehicle-response-prediction.git
cd vehicle-response-prediction
conda env create -f environment.yml
conda activate vehicle-response-rl
python scripts/prepare_pretrained.py
```

`environment.yml` 固定本机验证的 Python 3.11 与 PyTorch CUDA 12.8 环境。服务器可用 GPU 的型号、驱动及许可证仍需在服务器执行下面的检查确认。`device: auto` 在没有可用 CUDA 时选择 CPU；若明确指定 `cuda:0` 则不可用时直接报错。CPU 推理预测器为默认设置。

已随仓库包含 `vendor/rl_yuran_runtime` 的网络、回放和控制依赖源码、逐文件哈希及原项目兼容修复，不再依赖本机 E 盘的同级目录。也可在 YAML 中显式设置 `runtime.rl_root` 指向另一份同版本源码。不同来源的 `pycarsimlib` 不允许在同一进程混用。

编辑 `configs/stability_server.yaml`（预测 SAC）及 `configs/stability_feedback.yaml`（当前反馈 SAC），设置实际服务器路径：

```yaml
runtime:
  carsim_database: 'D:/CarSimData/1016shixi'
  native_work_root: 'C:/carsim_python_runtime'
  solver_path: null
  program_directory: null
  product_version: '2024.1'
```

数据库目录需包含 `simfile.sim` 或 `uesimfile.sim`，且 INPUT 指向有效的完整展开 PAR。若迁移后的 simfile 仍记录旧安装路径，显式填写 `solver_path` 和 `program_directory`。INPUT 必须对应服务器真实存在的展开 PAR。不要把示例 `D:/CarSimData` 当成本机已经验证的路径。

YAML 中相对路径均相对 YAML 所在目录解析。原生求解器工作目录必须为可写 ASCII 路径；Unicode 数据库/安装目录通过该目录下的独立 junction 别名访问。原数据库只读，改动后的 PAR/SIM 与原生输出保存在本次运行目录。数据库、DLL 和许可证不在 GitHub 或交付 ZIP 中，需要在服务器保留/迁移。一个进程及同一台机器的受控会话只能同时打开一个求解器；不要同时启动两个训练命令。

## 检查和基线

下面的命令不更新网络：

```powershell
# 只检查环境、预测器校验和、CPU/GPU 前向；不启动 CarSim。
python scripts/check_stability.py --config configs/stability_server.yaml

# 实际调用服务器 CarSim，1 回合 80 步，只运行驾驶员 + 纵向控制器。
python scripts/check_stability.py --config configs/stability_server.yaml --native-check --run-dir runs/server_native_check

# 默认20回合，每回合20秒；SAC残差固定为0，测基线并记录预测。
python scripts/evaluate_stability.py --config configs/stability_server.yaml --mode baseline --run-dir runs/baseline
```

所有 `run-dir` 必须是新目录，禁止覆盖历史结果。默认基准工况为 30 km/h、35° 方向盘幅值、0.3 Hz 正弦，附着系数 0.9；还支持 straight、step、double_sine。波形是自定义明确输入，不等同于法规标准工况。默认工况每回合重复，种子独立且可复现；**没有自动做工况随机化或覆盖全部稳定性场景**。在服务器训练前应按研究方案设置速度、附着和驾驶员转向，评估时分别保存不同工况 YAML。35° 默认工况较温和，本机基线已稳定，因此不能仅凭该工况的 reward 宣称学到了极限操稳改善。

纵向默认 `kp=400, ki=40`，单位分别为总轮端 Nm/(m/s)、Nm/(m/s·s)。这是针对本机 1016shixi 车辆的短程基线校核值，不是从组内不同车辆的 Simulink 参数直接照搬。更换车辆、轮端定义或工况后，先验证独立纵向基线。

## 服务器正式训练、续训和停止

只有显式指定 `--mode train` 才会更新 SAC；`train_stability.py` 默认也只是 check。

```powershell
# 两个独立实验，依次执行；不能拿旧圆轨迹checkpoint续训。
python scripts/train_stability.py --config configs/stability_server.yaml --mode train --run-dir runs/sac_predictive --episodes 1000
python scripts/train_stability.py --config configs/stability_feedback.yaml --mode train --run-dir runs/sac_feedback --episodes 1000

# 从完整回合边界恢复，episodes表示本次再跑多少回合，输出到新目录。
python scripts/train_stability.py --config configs/stability_server.yaml --mode train --checkpoint runs/sac_predictive/last.pt --run-dir runs/sac_predictive_resume01 --episodes 1000
```

PowerShell 包装等价命令：`./scripts/run_stability.ps1 -Mode train -Config configs/stability_server.yaml -RunName sac_predictive -Episodes 1000`。默认 `-Mode check`。Conda 必须在当前终端可用；若系统策略禁用 PowerShell 脚本，使用上面的 Python 入口即可，无需修改执行策略。

可在正在运行的目录创建空文件 `STOP`，或发送 Ctrl+C；程序会完成当前回合、保存断点、关闭原生求解器后停止。直接杀进程只能恢复到最近已完成的 checkpoint。默认每 10 回合及正常结束保存；可改 `training.save_every`。运行状态写入 `status.json`，回合指标在 `metrics.jsonl`。

新断点格式为 `stability_sac_v1`：保存 actor/双 critic/target/优化器/熵温度/回放/RNG/回合进度。恢复严格核对任务、奖励、观测、控制时序、关键源码、整个预测包、实际 solver DLL 与展开 PAR 哈希。部署路径和设备可以变化；跨设备不承诺浮点轨迹逐位一致。旧圆轨迹的网络维数、任务和回放均不同，明确拒绝加载。异常时保存诊断；仅在原生求解器关闭及归档成功后写 completed。

## 固定策略评估和公平对照

```powershell
python scripts/evaluate_stability.py --config configs/stability_server.yaml --checkpoint runs/sac_predictive/last.pt --run-dir runs/eval_predictive --episodes 20
python scripts/evaluate_stability.py --config configs/stability_feedback.yaml --checkpoint runs/sac_feedback/last.pt --run-dir runs/eval_feedback --episodes 20
python scripts/evaluate_stability.py --compare-runs runs/baseline runs/eval_predictive --output runs/baseline_vs_predictive.json
python scripts/evaluate_stability.py --compare-runs runs/eval_feedback runs/eval_predictive --output runs/feedback_vs_predictive.json
```

评估只加载 actor，不导入训练回放、优化器或训练回合计数；新更新次数为 0，历史更新次数另列。允许改变驾驶员工况、初速度、附着和时长，差异记录在 `evaluation.json`。车辆几何、动作定义、控制器、奖励和模型版本保持严格一致。当前反馈 SAC 与预测 SAC 必须独立训练；不能将同一策略的预测特征在评估时清零来代替当前反馈实验。

`results.json` 给出横摆跟踪 RMS、β 峰值和超阈值比例、车速误差、四轮修正总和、干预幅值、限幅次数和终止原因。对照命令检查工况、种子、控制器、实际求解器和源码一致。较短的失败回合不能仅看更小 RMS，必须同时看失败次数和持续时间。

## 数据积累和交付边界

`episodes/*.npz` 为 `stability_episode_v1`。含原始 CarSim 输出及单位、SI 前/后状态、最终实际输入、驾驶员指令、纵向基准、策略原始动作、约束后的干预、预测输入计划/输出、参考、reward 分项、时钟和终止状态。只有真实完整 20 ms 转换进入连续数组；不足一个控制周期的求解器末尾片段单独保存在 `terminal_fragment_json`，不进入 replay 或预测器历史。异常中断的文件名带 `_interrupted`，不混入完成回合报告。

不调用 predictor 的反向传播或优化器。新数据暂只采集和校验，没有接入自动预测器更新；后续须先审查数据覆盖与质量，再由用户授权。旧 `finetune_local_predictor.py` 是历史手动工具，不在新运行流程中，也不接受新数据 schema 直接训练。

`control_integration`、`train_joint.py` 和 `train_1016shixi.ps1` 保留为历史圆轨迹原型与回归兼容；新任务入口始终是 `stability_control`。历史 1000 回合的失败结果不代表新操稳任务的效果，也不作为本次训练成果。

可以直接从 GitHub 新分支部署；如需离线传代码，在干净提交上运行：

```powershell
python scripts/build_stability_bundle.py --output artifacts_local/stability_server_bundle.zip
```

ZIP 包含代码、配置、依赖源码、预测器压缩包、说明和 `BUNDLE_MANIFEST.json`，旁边保存 ZIP SHA-256。不含 CarSim 资产、训练数据或旧策略。解压后按本文准备 Conda、执行 `prepare_pretrained.py` 并配置实际服务器数据库路径。
