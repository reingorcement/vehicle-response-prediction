"""Report the completed validation-only continuation without changing releases."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictor.data import ROOT, write_json, sha256_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run')
    args = ap.parse_args()
    run = ROOT / 'runs' / args.run
    config = json.loads((run / 'model_config.json').read_text())
    parent = ROOT / 'runs' / config['parent_run']
    summary = json.loads((run / 'training_summary.json').read_text())
    decision = json.loads((run / 'promotion_decision.json').read_text())
    assert decision['candidate_sha256'] == sha256_file(run / 'best.pt')
    if decision['promote']:
        raise ValueError('Promotion needs new independent evaluation and export verification before reporting delivery')
    rows = list(map(json.loads, (run / 'validation.jsonl').read_text().splitlines()))
    best_new = min(rows[1:], key=lambda r: r['future_nmse'])
    assert summary['best_step'] == 0, 'This report is for an unchanged parent-best winner'
    assert sha256_file(parent / 'best.pt') == summary['best_sha256']
    release = ROOT / 'exports' / (config['parent_run'] + '_release')
    archive = release.with_suffix('.zip')
    expected_archive = archive.with_suffix('.zip.sha256').read_text().split()[0]
    assert sha256_file(archive) == expected_archive
    hashes = json.loads((release / 'SHA256SUMS.json').read_text())
    for name, digest in hashes.items():
        assert sha256_file(release / name) == digest, name
    assert sha256_file(release / 'weights.pt') == summary['best_sha256']
    out = ROOT / 'reports' / args.run
    out.mkdir(exist_ok=False)
    write_json(out / 'comparison.json', {
        'promote': False, 'parent_validation': decision['parent'], 'best_added_epoch': best_new,
        'last_added_epoch': rows[-1], 'selected': decision['candidate'],
        'future_nmse_change_best_added_percent': (best_new['future_nmse'] / decision['parent']['future_nmse'] - 1) * 100,
        'continued_model_test_evaluated': False,
        'reason': 'No validation improvement; the selected weights are byte-identical to the verified parent release',
        'preserved_archive': str(archive), 'preserved_archive_sha256': expected_archive,
        'parent_release_all_file_hashes_verified': True})
    for name in ['model_config.json', 'training_summary.json', 'continuation_protocol.json',
                 'promotion_decision.json', 'preflight.json', 'validation.jsonl']:
        (out / name).write_bytes((run / name).read_bytes())
    original = json.loads((parent / 'evaluation/metrics.json').read_text())
    lines = [f'# v5.1 受控续训报告：{args.run}', '',
        '结论：本次降学习率续训未改善验证指标，保留原第 166 epoch best 和原交付包。'
        '现有数据上继续增加相同训练轮数没有得到本次实验证据支持。', '',
        f"从原 best 第 {config['parent_best_epoch']} epoch、Adam 第 {config['parent_best_step']} 步恢复。"
        f"追加 {summary['epochs_completed']:g} epoch / {summary['last_step']} 次更新后触发连续 10 epoch 无改善早停；"
        f"训练阶段耗时 {summary['elapsed_seconds']:.2f} 秒，不含数据哈希复核。"
        f"新增轮次中最好的为第 {best_new['epoch']:g} 轮（累计第 {best_new['cumulative_epoch']:g} 轮），仍劣于原 best。", '',
        '固定 deepSI commit `3851ebda19144c658e0efc9beed25d3c916ed8d5` 的原生 SUBNET：'
        '10 状态、5 最终 SI 动作、20 ms、20 步历史、16 维隐状态、feedthrough=False。'
        '原生训练损失仍是 26 个等权标签，包含当前重构和未来 25 步；验证选模只计算未来 25 步。', '',
        'Adam 学习率从 1e-3 降为 1e-4，恢复原 best 对应动量；batch=1024，seed=42，'
        f"训练 stride=5，共 {config['train_windows']} 个窗口，每 epoch {config['updates_per_epoch']} 次更新，"
        f"原生 drop-last 每轮舍弃 {config['dropped_per_epoch']} 项。"
        '恢复原批次排列流；最多追加 50 epoch，patience=10。'
        '数据划分、排除掩码、训练归一化和固定验证窗口均复核一致。', '',
        '训练前冻结选择规则：按验证集未来 25 步平均 NMSE 选 best；只有平均 NMSE 严格下降，'
        '且 beta、AVz 的未来 25 步 NMSE 都不高于原 best，才更新候选交付。'
        '本次不满足规则，未对新增轮次做测试集评估，也没有根据测试集调参或追加训练。', '',
        '| 验证指标 | 原第 166 轮 | 新增轮次中最好（+8 轮） | 相对原模型变化 |',
        '|---|---:|---:|---:|']
    for key, title in [('future_nmse', '未来 25 步平均 NMSE'), ('beta_nmse', 'beta NMSE'), ('avz_nmse', 'AVz NMSE')]:
        a, b = decision['parent'][key], best_new[key]
        lines.append(f'| {title} | {a:.9f} | {b:.9f} | {(b/a-1)*100:+.2f}% |')
    lines += ['', '最终选择仍为续训起点，保存的 best.pt 与原 best.pt SHA-256 完全一致。'
        'last.pt 保留本次最后一轮，仅供实验溯源，不作为部署权重。', '',
        '以下是保留模型的既有固定测试基准结果，并非本次重新评测结果：', '',
        '| 时域 | 原保留模型 NMSE | persistence NMSE |', '|---|---:|---:|']
    for h in ('25', '50'):
        m = original[h]['models']
        lines.append(f"| {int(h)*.02:.1f} s | {m['SUBNET']['all_future']['nmse_mean_states']:.9f} | "
                     f"{m['persistence']['all_future']['nmse_mean_states']:.9f} |")
    lines += ['', '原包已有 CPU/GPU golden、独立 CPU 全部 0.5 s 测试窗口复算和 ZIP 解压加载检查。'
        '本次重新核对了原 best、已发布目录每个记录文件及 ZIP 的 SHA-256，均未变更。'
        '没有创建重复导出包，也没有将续训最后一轮替换进旧包。', '',
        '6 项契约/续训测试、5 batch 试运行通过；起始验证误差与父 best 完全一致。'
        '首个 smoke 因原训练后已增加的 API 输入契约检查导致全源码哈希限制过严，在训练前退出；'
        '复核该差异后只对训练使用的 model.py/data.py 强制要求与父训练完全一致。'
        '相关失败日志与空 run 保留，成功试运行使用独立目录。', '',
        '模型局限：0.1 s 的 beta 等状态仍不如 persistence；'
        '原失败回合分层误差明显高于总体；仅单 seed；'
        '1.0 s 超出 0.5 s 训练时域；测试集是已多次使用的固定基准；'
        '方向盘覆盖约 ±81°，普通入口允许约 ±539°；'
        '限变化率脚本激励未覆盖普通 SAC/DSAC 快速动作分布；'
        '目标车辆、求解时序、控制容差及闭环收益仍须另一主机验证。'
        '继续相同数据训练不能补齐这些覆盖缺口。', '',
        f"保留导出包：`{archive}`。", '',
        f"ZIP SHA-256：`{expected_archive}`。", '',
        f"权重 SHA-256：`{summary['best_sha256']}`。", '',
        '另一台主机解压后按包内 README.md 安装依赖，先运行：', '',
        '```bash', 'python -I examples/verify_export.py . --device cpu', '```', '',
        '正常推理加载 `Predictor.load(package, device="cpu")`，调用 '
        '`predict(history_y_si, history_u_si, future_u_si)`；输入分别为 '
        '`[B,20,10]`、`[B,20,5]`、`[B,25,5]`，输出 `[B,25,10]`，从 t+1 开始且全部为 SI。'
        '历史截止 t-1，AVz 使用原生字段语义，方向盘为最终总转角。完整单位与时序见 DEPLOYMENT.md。', '',
        '复现本次续训（RUN_ID 必须为未存在的新目录）：', '', '```bash',
        f'.venv/bin/python scripts/continue_training.py --parent {config["parent_run"]} --run RUN_ID --device cuda:0',
        '```']
    report = '\n'.join(lines) + '\n'
    (out / 'REPORT.md').write_text(report)
    (run / 'CONTINUATION_REPORT.md').write_text(report)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    for ax, (key, title) in zip(axes, [('future_nmse', 'All-state future25 NMSE'), ('beta_nmse', 'Beta future25 NMSE'), ('avz_nmse', 'AVz future25 NMSE')]):
        ax.plot([r['epoch'] for r in rows], [r[key] for r in rows], marker='.', label='Continuation')
        ax.axhline(decision['parent'][key], color='gray', linestyle='--', label='Parent best')
        ax.set(xlabel='Additional epochs', ylabel=title)
        ax.grid()
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'validation_progress.png', dpi=160)
    print(report, end='')


if __name__ == '__main__':
    main()
