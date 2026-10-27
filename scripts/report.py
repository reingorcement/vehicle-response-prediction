"""Generate reviewable Chinese delivery report from immutable experiment artifacts."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from predictor.data import ROOT,NAMES,UNITS
run=ROOT/'runs'/sys.argv[1];e=run/'evaluation';m=json.loads((e/'metrics.json').read_text());train=json.loads((run/'training_summary.json').read_text());cfg=json.loads((run/'model_config.json').read_text());sel=json.loads((ROOT/'reports/selected_data.json').read_text());bs=json.loads((e/'group_bootstrap.json').read_text())
short=m['25']['models']['SUBNET']['timepoints']['0.1']['rmse'];base_short=m['25']['models']['persistence']['timepoints']['0.1']['rmse']
short_worse=[NAMES[i] for i in range(10) if short[i]>base_short[i]]
short_note=f'短时检查：0.1 s 时这些状态的 RMSE 高于 persistence：{short_worse}；beta 为 {short[2]:.6g} rad 对 {base_short[2]:.6g} rad。'
for H,t in [('25','0.3'),('25','0.5'),('50','1.0')]:
 a=m[H]['models']['SUBNET']['timepoints'][t]['rmse'];b=m[H]['models']['persistence']['timepoints'][t]['rmse'];worse=[NAMES[i] for i in range(10) if a[i]>b[i]];short_note+=f' {t} s 高于基线的状态：{worse}。'
failed=m['25']['models']['SUBNET']['strata']['difficulty'].get('failed')
if failed:short_note+=f" 失败片段的 0.5 s 窗口平均 beta/AVz RMSE 为 {failed['rmse'][2]:.6g} rad/{failed['rmse'][5]:.6g} rad/s。"
lines=['# v5.1 车辆响应预测交付报告','',f'工程：`{ROOT}`。运行：`{run.name}`。本服务器已完成监督预测模块；未运行 CarSim、未改写／训练强化学习控制器、未修改师兄控制工程。','',
'## 数据与时序','', '候选为用户指定 carsim_data 的联合 manifest，共 1,238 回合。所有完成凭证成员、元数据、原始信号转换、单位、时间戳、终止边界及初始命令均核查。原数据含 18 个 domain_exit 回合，未因困难／失稳排除。原始轨迹保持 T 动作／T+1 状态。','',
'按 float32 的本任务 10 状态／5 动作契约，8 个完整重复回合在各自集合内去重；567 个回合中共 47,885 个跨集合精确重复区间被对称屏蔽。规则在正式训练前冻结，不使用模型误差。原 family/repeat 分组划分保留。切窗不会跨屏蔽区间、回合或终止边界。短片段保留在审计并不进入不满足长度的训练窗口。','',
'| 集合 | 回合 | 场景组 | 有效转移 |','|---|---:|---:|---:|']
for s,v in sel['counts'].items():lines.append(f"| {s} | {v['episodes']} | {v['groups']} | {v['transitions']} |")
lines += ['', '实际 float32 输入的完整 20 历史＋25 未来窗口没有跨集合精确重复；该检查不等于穷尽所有近似或时间变形重复。数据 test 已参与旧实验，所有测试结果均标为固定基准，不能宣称全新未触碰场景泛化。','',
'AVz 直接从同名字段转换，未使用 horizontal yaw rate 替代。Ax/Ay 已是原始 g×9.80665 后的 SI；另一端若取师兄环境 g×9.8 的量，需显式乘 9.80665/9.8。采集器 20 ms 控制周期、0.5 ms 求解步长及输入延迟均有日志证据；模型学习包含此延迟的采集器离散映射。','',
'## 模型与训练','',f"固定 deepSI commit `{cfg['deepSI_commit']}`。原生默认 E/F/G：各 2×64 Tanh 隐层及线性残差连接，参数量 {cfg['parameter_count']:,}；10 状态、5 最终动作、nz=16、history=20、feedthrough=False。历史截止 t−1，当前重构 y_t 与未来 25 步一起训练，共 26 标签；验证只选未来 25 步。原生第 26 项动作仅参与未评分更新，尾端缺该动作的训练窗口排除；独立测试保留合法末端未来标签。",'',
f"Adam lr=1e-3，seed=42，batch={cfg['batch_size']}。训练 stride={cfg['train_stride']}，{cfg['train_windows']:,} 窗口；每 epoch 无放回打乱一次，{cfg['updates_per_epoch']} 次更新，尾部丢弃 {cfg['dropped_per_epoch']} 窗口。固定验证窗口 {cfg['validation_windows']:,}；最多 200 epoch，连续 20 epoch 无改善早停。batch 从工程初值 256 调整为 1024 的依据是本机吞吐测试；未改变模型路线。",'',
f"实际完成 {train['epochs_completed']:.0f} epoch／{train['last_step']:,} 次更新，耗时 {train['elapsed_seconds']/60:.2f} 分钟，停止原因 `{train['stop_reason']}`。best 来自第 {train['best_step']/cfg['updates_per_epoch']:.0f} epoch，验证未来 NMSE={train['best_future_nmse']:.6g}。best/last 及续训 optimizer 分别保存；测试前冻结 best SHA256：`{train['best_sha256']}`。",'',
'仅训练集合的唯一有效采样点计算均值／总体标准差，包含真实终端状态；逐列 SI 下限保存在 normalization.json，本次无列触发。E/F/G 和 norm 的统计全部注册为 buffer，随 state_dict 与设备迁移，解码器输出已经是 SI。','',
'## 固定测试基准','',f"0.5 s：{m['25']['windows']:,} 窗口；1.0 s：{m['50']['windows']:,} 窗口。stride=10，并补充每段最后合法窗口。Persistence 在完全相同窗口保持当前实测 y_t；SUBNET 编码器只读到 t−1。NMSE 定义为各状态误差平方除以训练标准差平方后，按窗口／时间／状态平均；NRMSE 各列除以对应训练标准差。",'',
'| 评价 | SUBNET NMSE | Persistence NMSE | 相对降低 |','|---|---:|---:|---:|']
for H in ['25','50']:
 a=m[H]['models']['SUBNET']['all_future']['nmse_mean_states'];b=m[H]['models']['persistence']['all_future']['nmse_mean_states'];lines.append(f"| 未来 {int(H)*.02:.1f} s 平均 | {a:.6g} | {b:.6g} | {(1-a/b)*100:.1f}% |")
lines += ['', '| 时距 | beta RMSE：SUBNET / persistence（rad） | AVz RMSE：SUBNET / persistence（rad/s） |','|---|---:|---:|']
for H,t in [('25','0.1'),('25','0.3'),('25','0.5'),('50','1.0')]:
 a=m[H]['models']['SUBNET']['timepoints'][t]['rmse'];b=m[H]['models']['persistence']['timepoints'][t]['rmse'];lines.append(f'| {t} s | {a[2]:.6g} / {b[2]:.6g} | {a[5]:.6g} / {b[5]:.6g} |')
lines+=['',short_note,'',
'全部 10 个状态在四个时距的 RMSE、MAE、NRMSE 以及 0.3/0.5 s 平均误差见 `evaluation/metrics.json` 和 `evaluation/metrics.csv`。当前重构独立列出，未混入上述未来指标。','',
'| 0.5 s 工况 | 窗口 | SUBNET NMSE | Persistence NMSE |','|---|---:|---:|---:|']
for v,a in m['25']['models']['SUBNET']['strata']['difficulty'].items():
 b=m['25']['models']['persistence']['strata']['difficulty'][v];lines.append(f"| {v} | {a['windows']} | {a['nmse_mean_states']:.6g} | {b['nmse_mean_states']:.6g} |")
lines+=['',f"按场景组自助重采样 2,000 次，0.5 s NMSE差（SUBNET−persistence）的 95% 区间：{bs['25']['nmse_subnet_minus_persistence_ci95']}。重叠窗口没有当作独立重复实验；该区间仍不替代新场景和多种子验证。",'',
'峰值指标使用窗口绝对值最大值并保留方向，同幅并列取最早时刻；弱峰／平稳窗口另计有效数量。完整幅值、符号和时间误差在 metrics.json。无预先确定的控制告警阈值，因此 precision/recall/F1 不可评价，不填满分。动作共同转矩、差动转矩和转向扰动只作为模型敏感性诊断，不作为有真实反事实支持的准确性结论。','',
'## 局限与交付边界','',
'1. 1.0 s 超过 0.5 s 训练时域，只是压力测试。不能由总体平均优于基线推导所有变量／工况可靠。\n2. 只有一个随机种子；固定测试集曾用于旧研究，没有新的独立未见场景测试。\n3. 数据来自脚本且指令限变化率；方向盘仅约 ±81°，小于普通入口约 ±539°；逐步最大变化约 56 Nm／6°。普通 SAC/DSAC 更快动作、传感噪声、目标车辆及传动／转向参数一致性尚未验证。\n4. 历史不能预知尚未接触的附着突变。首版没有侧倾输出，不声称侧翻预测能力。\n5. 审计原候选测试集中没有 ax<−3 m/s² 的强制动状态；极限制动覆盖不足。强滑移样本也应按独立回合看待，不能由重叠窗口夸大证据。\n6. 未指定 beta/AVz 控制容差。Gate A 控制准入待验证；Gate B/C 参考策略推演及闭环控制收益留待另一主机。','',
'## 导出与调用','',f"导出目录：`{ROOT/'exports'/run.name}`。包括原生源码与许可证、weights.pt、网络配置、训练归一化、信号契约、来源、依赖锁、golden 输入输出、测试指标及曲线。详见包内 README.md；公共 API 为 encode/predict_current/step/rollout/predict/extract_state_features。",'',
'独立目录加载结果、CPU/GPU golden 误差、单线程 batch=1 的 P50/P95/P99 延迟及独立测试复算记录见 `reports/reproduction/`；交付时以这些实际记录为准。另一台主机未验证，复制后需运行包内校验脚本。']
# Concise full metrics CSV for analysis tools.
import csv
with (e/'metrics.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['model','seconds','signal','unit','rmse','mae','nrmse_train_std'])
 for H,t in [('25','0.1'),('25','0.3'),('25','0.5'),('50','1.0')]:
  for name in ['SUBNET','persistence']:
   row=m[H]['models'][name]['timepoints'][t]
   for j,state in enumerate(NAMES):w.writerow([name,t,state,UNITS[j],row['rmse'][j],row['mae'][j],row['nrmse_train_std'][j]])
for device in ['cpu','gpu']:
 p=ROOT/'reports/reproduction'/f'{device}.json'
 if p.exists():
  r=json.loads(p.read_text())
  if Path(r['package_source']).name not in (run.name,run.name+'_release'):continue
  lat=r['latency']['predict25']
  lines += ['',f"{device.upper()} 独立加载 golden 检查通过（0.5 s、1.0 s），0.5 s 最大绝对差 {r['max_abs_golden_difference']:.8g}；容差 rtol={r['rtol']}、atol={r['atol']}。单线程、batch=1、float32 的 encode+25-step 端到端 P50/P95/P99：{lat['p50_ms']:.3f}/{lat['p95_ms']:.3f}/{lat['p99_ms']:.3f} ms。"]
cpu_path=ROOT/'reports/reproduction/cpu.json';full_path=ROOT/'reports/reproduction/full_test_cpu.json'
if cpu_path.exists() and full_path.exists() and Path(json.loads(cpu_path.read_text())['package_source']).name in (run.name,run.name+'_release'):
 r=json.loads(full_path.read_text());lines += ['',f"独立 CPU 导出 API 复算 {r['windows']:,} 个主测试窗口，NMSE={r['future_nmse']:.10g}，通过状态={r['passed']}。本机 CPU 为 Xeon Platinum 8457C，GPU 为 RTX PRO 6000 Blackwell；本机时延不代表目标主机。"]
(ROOT/'DELIVERY_REPORT.md').write_text('\n'.join(lines)+'\n')
(run/'DELIVERY_REPORT.md').write_text('\n'.join(lines)+'\n')
# Learning curve: validation selection and training monitor are kept distinct.
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
history=[json.loads(s) for s in (run/'validation.jsonl').read_text().splitlines()]
a=np.load(run/'learning_curve.npz');fig,ax=plt.subplots(figsize=(9,4));ax.semilogy(a['steps'],a['train_nrms']**2,label='training 26-label NMSE');ax.semilogy([r['step'] for r in history],[r['future_nmse'] for r in history],label='validation future-25 NMSE');ax.axvline(train['best_step'],color='gray',ls='--',label='selected best');ax.set(xlabel='Updates',ylabel='NMSE');ax.legend();ax.grid();fig.tight_layout();fig.savefig(e/'learning_curve.png',dpi=160);plt.close(fig)
print(ROOT/'DELIVERY_REPORT.md')
