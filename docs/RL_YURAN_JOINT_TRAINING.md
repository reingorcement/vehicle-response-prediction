> 历史圆轨迹原型记录。当前操稳控制与服务器部署请使用 [STABILITY_SERVER.md](STABILITY_SERVER.md)。本页的历史运行结果、旧 checkpoint 和启动命令不代表新操稳任务。

# 本地 rl_yuran + SUBNET 预测增强 SAC

已在本机克隆并接入 `../rl_yuran`。当前方案按用户确认固定为：**预测器冻结，只更新 30 维输入 SAC；总方向盘转角限制为 ±81°；记录真实 CarSim 输入输出供后续积累数据**。不实现交替更新，不因达到某个数据量自动更新预测器。将来更新预测器必须重新获得用户明确同意。

用户已于 2026-10-29 明确授权启动训练，取代此前“先把代码写好，不要开始训练”的限制。本次使用 conda 环境 `vehicle-response-rl`，SAC 在 CUDA 上运行、冻结预测器在 CPU 上推理；计划总计 1000 回合，每回合最多 1500 步，前 10000 步随机探索并积累回放，之后更新 SAC。每回合保存 `last.pt` 和 `episodes/*.npz`。当前启动时间、目录、进程及日志路径见 `reports/active_training_launch.json`；实际进度以 run 内 `metrics.jsonl` 为准，完成后写入 `summary.json`，异常写入 `failure.json`。

首次运行 `runs/carsim_sac_frozen_81deg_20261029_213724` 在第 97 回合保存时遇到 Windows 文件占用：检查工具读取 `last.pt` 期间阻止了原子替换。完整临时检查点经验证后保留为 `recovered_episode_000097.pt`，包含 16496 步、6497 次 SAC 更新及完整回放、优化器和随机数状态；原始数据与异常记录均保留。保存逻辑已增加最多 5 秒的短暂重试，真实 Windows 文件锁及 CPU/CUDA 恢复测试共 5 项通过（`reports/checkpoint_recovery_tests.xml`）。续训目录为 `runs/carsim_sac_frozen_81deg_20261029_213724_resume01`，从第 98 回合继续剩余 903 回合；前 97 回合数据仍在原目录。运行中观察 `metrics.jsonl`，避免长时间打开正在替换的 `last.pt`。

此前 2 回合/160 步的接口验证保留于 `runs/carsim_frozen_sac_probe_003`；它使用旧的 ±539° 范围，不能作为新 ±81° 配置的训练或性能结果。本次从新 SAC 参数和空回放开始，没有恢复旧限幅检查点。

## 位置与入口

当前工程：`E:/zhuomian/01_实习项目/03_wmpre-control/vehicle-response-prediction`。

本地控制工程：`E:/zhuomian/01_实习项目/03_wmpre-control/rl_yuran`。

上游克隆提交：`9ee2e2bb1bba5f836ee646f3721f702ffd261659`，本地分支 `local/rl-yuran-integration`。原发布包校验和与权重保持不变。

| 文件 | 功能 |
|---|---|
| `scripts/train_joint.py` | 检查环境、训练、恢复、确定性评估 |
| `scripts/train_1016shixi.ps1` | 通过 conda 环境启动本机数据库配置；默认 ±81°，`-CheckOnly` 不训练 |
| `environment.yml` | 独立 conda 环境定义（Python 3.11 / PyTorch CUDA 12.8） |
| `control_integration/environment.py` | 真实历史缓冲、条件预测、观测增强、故障处理 |
| `control_integration/signals.py` | 名称映射、SI 换算、归一化动作与最终指令转换 |
| `control_integration/sac.py` | 直接调用 rl_yuran 的 SACPolicyNet、QValueNet、ReplayBuffer，执行 SAC 更新 |
| `control_integration/carsim.py` | 配置 CircularEnv 数据库与参考轨迹、检查求解步长、修复环境边界行为 |
| `control_integration/native.py` | CarSim 2024.1 隔离运行、实际通道顺序/单位/时钟校验 |
| `control_integration/episodes.py` | 每回合 SI 数据保存和严格读取 |
| `scripts/summarize_collected_data.py` | 数据量、合法预测窗口、原始数据与 SI 一致性、动作覆盖统计；不训练 |
| `scripts/finetune_local_predictor.py` | 早先已有的独立监督续训入口；当前不调用、不授权运行 |
| `tests/test_control_integration.py` | 时序、单位、回放与检查点等测试 |
| `local_patches/` | rl_yuran 原文件备份、统一补丁和哈希记录 |

## 本机直接运行

当前使用独立 conda 环境 **`vehicle-response-rl`**，位置为 `D:/Miniconda3/envs/vehicle-response-rl`。Python 3.11.17，PyTorch 2.10.0+cu128，支持本机 RTX 5060 Laptop GPU。环境从本机已验证的 conda 环境独立克隆并补齐本项目依赖，运行不再依赖旧 `.venv` 或父环境的 site-packages。原环境未修改。

可用 `conda activate vehicle-response-rl` 进入环境；下面使用不依赖 shell 激活状态的 `conda run`。启动封装脚本也默认选择此环境。

只验证环境和入口可执行 `.\scripts\train_1016shixi.ps1 -CheckOnly`，不需要填写 RunName，不启动 CarSim 或训练。

```powershell
Set-Location 'E:\zhuomian\01_实习项目\03_wmpre-control\vehicle-response-prediction'

# 导入真实 rl_yuran 的网络和环境类；校验预测包、预测形状与 actor 维度，不启动 CarSim。
conda run --no-capture-output -n vehicle-response-rl python scripts/train_joint.py --check

# 只检查数据记录、路径解析等接口，不加载 CarSim、不更新网络。
conda run --no-capture-output -n vehicle-response-rl python -m pytest -q tests/test_native_collection.py
```

若在另一台 Windows/NVIDIA 机器安装，使用项目的 `environment.yml` 创建 conda 环境，再准备预测包。两个工程可以保留为同级目录，也可用 `--rl-root` 显式选择。

```powershell
conda env create -f environment.yml
conda run --no-capture-output -n vehicle-response-rl python scripts/prepare_pretrained.py
conda run --no-capture-output -n vehicle-response-rl python scripts/train_joint.py --check
```

## 手动启动 SAC

数据库已定位为 `D:/data/Carsim_Trucksim_data/carsim2024_Dta/1016shixi`，从其 `uesimfile.sim` 解析源参数和求解器路径。默认参考轨迹取 rl_yuran 内的 `Circular_v0.csv`。

```powershell
# 新一次训练使用新 RunName；同一 CarSim 求解器不能并行运行两次训练。
.\scripts\train_1016shixi.ps1 -RunName sac_1016_81deg_001 -Episodes 1000
```

恢复训练时可加 `-ResumeCheckpoint '原运行目录/last.pt'`，并使用新 RunName；`-Episodes` 指本次追加回合数，回合编号和总步数从检查点接续。旧 ±539° 检查点不能用于当前 ±81° 配置。

程序复制展开的车辆参数到私有 ASCII 工作目录，生成本次独立 `.par/.sim`，配置 5 个输入和 17 个输出。通过 CarSim 原生 API 检查实际通道名称与顺序、Replace 模式、单位增益及求解器时钟，GUI 不必切换现有输入输出配置。所有生成文件在结束时复制到 run 的 `native/runtime/`，原数据库文件保持只读。

- 求解器步长必须为 0.0005 秒，策略周期为 0.02 秒；动作在 t+0.0005 首次送入求解器。
- 输入顺序：`IMP_MY_OUT_D1_L, IMP_MY_OUT_D1_R, IMP_MY_OUT_D2_L, IMP_MY_OUT_D2_R, IMP_STEER_SW`，Replace 模式；前四项 Nm，方向盘 deg。转换给预测器时方向盘变为 rad。
- 输出顺序：`Throttle, XCG_TM, YCG_TM, Yaw, Pitch, Roll, Vx, Vy, Beta, Ax, Ay, Steer_SW, AVz, AVy_L1, AVy_R1, AVy_L2, AVy_R2`。CarSim 原生 Vx/Vy 为 km/h，角度 deg，AVz deg/s，Ax/Ay 为 g，轮速 rpm。
- 数据库应使用匹配的车辆参数、轮胎、转向映射与路面设定，并准备有效 CarSim 安装和许可证。
- 当前动作范围：四轮转矩各 ±280 Nm，总方向盘转角 **±81°**。CLI 默认 81，拒绝大于 81 的配置；这里不是前轮转角。幅值限幅不等于变化率限幅，当前不另加动作变化率限制，统计脚本会记录每 20 ms 的最大变化。
- 独立运行配置使用初速 30 km/h（`--initial-speed`），路面附着系数 0.9，关闭内置驾驶员/速度控制器，由 SAC 接管五路输入。原参考速度随机化仍为 20–60 km/h。
- `--reference-csv '实际轨迹.csv'` 可选择其他本地轨迹，但必须与数据库道路对应。

通过临时目录隔离求解器输出，并采用 OS 文件锁与现有本机 CarSim 采集器互斥。源参数/求解器哈希、初速、附着系数与原生通道契约保存在 run 的 `native/` 下。

## 接入逻辑

```text
CarSim 当前实测状态 ──> rl_yuran 原 23 维观测 ───────────────┐
截至 t-1 的 20 个真实 (y,u) -> SUBNET -> 6 维预测 + ready ──┼─> 30维 SAC -> 5维动作
上一次实际指令保持 25 步 ────────────────> 条件预测方案 ────┘              |
CarSim <──────── 最终四轮转矩 + 总方向盘转角 <────────────── 动作映射 ──────┘
```

1. reset 后缓冲为空，前 20 次真实交互期间预测特征为零，ready=0。不能重复初值伪造历史。
2. 时刻 t 的历史截止 t-1，预测器不把当前 y_t 当作编码历史。原 actor 观测仍包含当前实测状态。
3. 未来动作方案为上一周期**最终实际指令**保持 25 步。它是明确的条件预测，不声称提前知道 actor 未来会输出什么。无循环调用 actor、无使用真实未来状态。
4. 取未来 0.1/0.3/0.5 秒的 AVz、beta：下标 4/14/24，共六维。使用发布包 ymean/ystd 标准化，然后追加 ready，actor 输入从 23 维变为 30 维。旧 23 维 actor 不兼容。
5. 真正动作确定后额外计算一次该动作条件下的单步预测，用于记录 `one_step_nmse`。这一误差使用实际执行动作，而非保持上一动作方案。
6. 执行真实动作后追加 `(t, y_t, u_t)`。不追加 y_{t+1} 与 u_t 的错配对，不把想象状态写回历史。
7. reset、终止或异常后清空历史。时间不连续、非有限状态/动作/奖励直接报错并记录 `failure.json`，不吞掉异常继续训练。

速度除 3.6；Beta/AVz/方向盘乘 π/180；轮速乘 2π/60。CircularEnv 已把加速度乘 9.8，适配器再乘 9.80665/9.8，避免二次乘 g。模型内部归一化及 SI 输出保持上游定义。

SAC 使用 rl_yuran 原 actor/双 Q 网络，但由新训练循环管理。alpha 与网络在同一设备；actor 更新时冻结 critic 参数；目标值区分真正终止和步数截断，后者保留 bootstrap。预测器全程冻结，训练完成会核对其参数未改变。

## 输出、恢复与评估

每个 run 都要求新目录，防止覆盖已有实验。

| 产物 | 内容 |
|---|---|
| `config.json`, `integration.json` | 参数、软件版本、本地源文件哈希、权重哈希、观测与动作契约 |
| `metrics.jsonl` | 回合奖励、长度、终止/截断、SAC loss、alpha、实际动作条件单步 NMSE |
| `episodes/episode_*.npz` | SI 状态 `[T+1,10]`、SI 动作 `[T,5]`、float64 原始输出 `[T+1,17]`、原生最终动作 `[T,5]`、归一化动作、时间、奖励、参考误差、终止/截断、求解器状态及合成标志 |
| `native/source.json`, `native/native_contract.json` | 车辆配置来源与哈希、原生输入输出顺序、单位、求解时序 |
| `last.pt` | actor、critic、target、alpha、全部优化器、回放池、随机数状态与计数 |
| `summary.json` | 正常完成统计 |
| `failure.json` | 异常类型、错误与堆栈 |

`last.pt` 默认每 10 回合及正常结束时保存；`--save-every 1` 可每回合保存。只在完整回合边界恢复，不恢复 DLL 内部状态；重启后重新 reset CarSim。测试覆盖 CPU/CUDA 恢复后下一次 SAC 更新逐参数一致，但未承诺 CarSim 跨进程逐位确定性。

```powershell
# 默认网络参数保持一致；如果首次运行改过 hidden-dim/capacity，恢复时也传入相同值。
# episodes 表示本次追加回合数。
conda run --no-capture-output -n vehicle-response-rl python scripts/train_joint.py `
  --carsim-db 'D:\data\Carsim_Trucksim_data\carsim2024_Dta\1016shixi' --device cuda:0 `
  --resume runs/circular_predictive_sac_001/last.pt `
  --run-dir runs/circular_predictive_sac_002 --episodes 100

conda run --no-capture-output -n vehicle-response-rl python scripts/train_joint.py `
  --carsim-db 'D:\data\Carsim_Trucksim_data\carsim2024_Dta\1016shixi' --device cuda:0 `
  --evaluate runs/circular_predictive_sac_001/last.pt `
  --run-dir runs/circular_predictive_sac_eval --episodes 10
```

评估使用确定性均值动作，不更新任何网络。更换预测包权重、网络源文件、观测/动作契约时会拒绝直接恢复原检查点。合成检查点与真实 CarSim 检查点也不可混用。

## 数据积累（不更新预测器）

`y_si[t]` 与 `u_si[t]` 是同一时刻的真实状态和最终执行指令，`y_si[t+1]` 是下一真实状态。回合末端状态单独保留，不跨 reset 拼窗口。原始输出保留 float64；同时保存模型输入所需 float32 SI 数值，避免以后无法核查单位和动作含义。

```powershell
conda run --no-capture-output -n vehicle-response-rl python scripts/summarize_collected_data.py `
  runs/carsim_frozen_sac_probe_003/episodes `
  --output runs/carsim_frozen_sac_probe_003/collected_data_summary.json
```

统计真实回合数、交互数、时间长度、合法预测窗口、状态/动作范围、每步动作变化、超出旧训练覆盖的动作，并核对原始值到 SI 的一致性。合成数据单独列出，不计入真实覆盖。72 个相互重叠窗口并不等于 72 个独立样本，也没有自动训练门槛；日后是否足够还应结合工况多样性、失败回合、数据质量和独立验证集判断，最后由用户决定是否允许更新。

## 早先保留的独立预测器续训入口（当前不运行）

以下是早先已实现的独立能力，仅保留说明。当前 SAC 启动脚本、数据记录和统计过程均不调用它；使用它需用户今后明确同意。

```powershell
conda run --no-capture-output -n vehicle-response-rl python scripts/finetune_local_predictor.py `
  --data-dir runs/circular_predictive_sac_001/episodes `
  --run-dir runs/predictor_finetune_001 --device cuda:0 `
  --epochs 50 --patience 10 --lr 1e-4

conda run --no-capture-output -n vehicle-response-rl python -I scripts/verify_export.py `
  runs/predictor_finetune_001/package --device cpu
```

至少需要两个各含 45 次有效交互的完整回合。按回合切分 train/validation，不跨 reset 构造窗口；同内容回合拒绝重复；只读取指定目录下的 `.npz`，不会递归混入其他数据。固定原归一化参数，训练标签为 y_t 加未来 25 步，验证选择只看未来 25 步 NMSE。原权重也参与验证比较，若续训无提升则保留父权重。该入口重新创建 Adam，不是服务器原 run 的精确优化器续训。

新包位于 run 内 `package/`，包含新权重、SHA256、新 golden 和本次验证记录；不沿用父模型的质量指标。原发布包不覆盖。golden 用于序列化/部署一致性，不是泛化评估。此局部回合划分也不能替代独立道路/工况闭环评估。

用新预测包训练策略时添加 `--package runs/predictor_finetune_001/package` 并建立新的 SAC run。当前采用阶段式训练；不把变化后的预测特征与旧回放混在一起。

合成回合默认禁止进入预测器续训。只有专门检查代码时使用 `--allow-synthetic`；导出会保留合成标识，不得当作可用车辆模型。

## 对 rl_yuran 的必要修改

原文件备份在 `local_patches/original/`，差异在 `local_patches/rl_yuran.patch`。

- `pycarsimlib/core.py`：DLL 缺失给出明确路径；步长必须是求解器步长整数倍；推进时间前验证动作；求解器返回结束/错误后立即停止本次积分。
- `pycarsimlib/api/vs_solver.py`：支持只有 DLLFILE/SOFILE 的 simfile；显式相对路径相对于 simfile 解析；缺少目录信息时明确报错。
- `pycarsimlib/envs/circular_test0.py`：构造器增加可选 `carsim_manager` 注入参数，以便使用隔离运行和已核验原生通道；不影响原有调用方式。
- 新 `ConfiguredCircularEnv` 子类局部处理 reset 残留动作、零速除法、横向误差正负两侧终止和倒车判断。原奖励权重、网络结构和参考路径算法仍复用 rl_yuran。

移植到另一份相同版本 rl_yuran 时，可在其根目录先用 `git apply --check ../vehicle-response-prediction/local_patches/rl_yuran.patch` 检查，再 `git apply`。本机已经应用，不要重复应用。

## 验证记录与当前执行状态

2026-10-30 检查结果：训练于 2026-10-29 22:27:53（北京时间）结束，前段 97 回合加续训 903 回合共 1000 回合、190948 步、180949 次 SAC 更新。所有回合均因横向误差绝对值超过 10 m 而终止，没有达到 30 秒时限；训练最长 9.22 秒。前 100 回合平均奖励 -31.33，末 100 回合 3.43，但平均持续时间仅从 3.39 秒增至 3.85 秒。两个运行目录的全部训练数据均通过完整性检查，原生输入输出换算通过、方向盘无超限。

最终 `last.pt` 以 seed=20261030 在 `runs/carsim_sac_eval_20261030_010622` 完成 20 回合确定性闭环评估，覆盖 15 个不同目标车速；使用同一条参考圆、相同 30 km/h 初速。评估无 SAC 或预测器更新，检查点文件哈希未变。平均持续 4.123 秒，最长 6.76 秒，横向误差总体 RMSE=4.099 m，全部因横向偏差超过 10 m 终止。重复目标速度在这个确定性环境中产生相同轨迹，不能把 20 回合视为 20 个独立工况。当前策略不具备稳定跟踪能力。

配置核查还发现：参考圆半径为 30 m；按源 CarSim 齿条行程表和两前轮转角表线性插值，方向盘 81° 对应两轮约 4.29° / 4.49°。采用两轮平均转角和 2.91 m 轴距的静态自行车模型，转弯半径估计为 37.92 m，30 m 参考圆需要约 102.17° 方向盘。该估算未计轮胎侧偏、转向柔顺性、瞬态和差动转矩横摆作用，不是不可达性的严格证明；应优先核查任务与限幅的兼容性。本次检查没有修改 ±81° 限幅、参考轨迹或奖励，也没有启动新一轮训练。

完整审计及图表位于 `reports/sac_results_20261030/`。`scripts/analyze_sac_results.py --output reports/sac_results_20261030` 可从已保存数据重建结果；该脚本不运行策略或更新模型。下列记录保留早期验证历史。

- 原发布包本机 CPU / RTX 5060 Laptop GPU golden 均通过，最大绝对差异约 `7.63e-6`；报告见 `reports/local_cpu_verification.json` 与 `reports/local_cuda_verification.json`。
- CPU/GPU 均完成 160 步合成闭环、129 次 SAC 更新，原预测器参数不变。
- 恢复、确定性评估、回合数据读写、监督续训与新包导出已运行。
- 前一版 15 项测试通过，报告见 `reports/local_integration_tests.xml`。
- 用户要求停止训练之前，真实 CarSim 2 回合/160 步/129 次 SAC 更新通过，预测器零更新；原生通道和单位核验通过，160 条真实转移、72 个重叠预测窗口已留存。该次试验使用旧 ±539° 范围，只说明链路可执行。
- 2026-10-29 已按用户新授权启动 ±81° 的真实 SAC 训练，run 为 `carsim_sac_frozen_81deg_20261029_213724`；训练进度见该目录的 `metrics.jsonl`。训练开始不代表已收敛或通过独立闭环性能评估；预测器无自动更新任务。
- 最新 11 项不更新网络的接口检查通过，报告为 `reports/code_only_interface_tests.xml`；当前交付状态为 `reports/current_delivery_status.json`。旧 ±539° 检查点的动作契约与当前配置不同，不能直接恢复到 ±81° 策略。
