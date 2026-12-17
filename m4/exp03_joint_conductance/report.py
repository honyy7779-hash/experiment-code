"""Summarize paired synthetic tests. Selection uses validation scores only."""
import csv
import json
from pathlib import Path

import numpy as np

from run import GROUPS, METRICS, ROOT, STEPS, sha

ORDER = ['binary_S', 'binary_J', 'binary_F', 'electric_S', 'electric_S75',
         'electric_J', 'electric_S25', 'electric_F']
CONTRASTS = [
    ('两项一起改', 'binary_S', 'electric_J'),
    ('只改奖励', 'binary_S', 'binary_J'),
    ('联合奖励下加电导输入', 'binary_J', 'electric_J'),
    ('结构奖励下加电导输入', 'binary_S', 'electric_S'),
    ('功能奖励下加电导输入', 'binary_F', 'electric_F'),
    ('电导输入下改联合奖励', 'electric_S', 'electric_J'),
    ('电导输入下结构权重 75%', 'electric_S', 'electric_S75'),
    ('电导输入下结构权重 25%', 'electric_S', 'electric_S25'),
    ('电导输入下改纯功能奖励', 'electric_S', 'electric_F'),
]


def dump(name, headers, rows):
    with (ROOT/name).open('w', encoding='utf-8-sig') as fp:
        out = csv.writer(fp)
        out.writerow(headers)
        out.writerows(rows)


def load(mode):
    folder = ROOT/mode
    cfg = json.loads((folder/'config.json').read_text())
    assert cfg['alpha'] == GROUPS[mode] and cfg['group'] == mode
    assert cfg['electric'] == mode.startswith('electric')
    assert cfg['hashes']['run.py'] == sha(ROOT/'run.py')
    history = json.loads((folder/'val.json').read_text())
    assert [r['step'] for r in history] == list(range(500, STEPS+1, 500))
    assert all(abs(r['joint']-.5*(r['structure']+r['rcf']))<1e-12 for r in history)
    best = min(history, key=lambda r:r['joint'])
    picks = json.loads((folder/'selection.json').read_text())
    assert picks == {'best':best['step'], 'last':STEPS}
    data = {}
    for key, step in picks.items():
        with (folder/f'test_{step}.csv').open() as fp:
            rows = list(csv.DictReader(fp))
        idx = [(r['id'], r['family'], int(r['N'])) for r in rows]
        assert len(idx) == len(set(idx)) == 1600
        values = np.array([[float(r[m]) for m in METRICS] for r in rows])
        assert np.isfinite(values).all() and (values >= 0).all() and (values <= 1).all()
        np.testing.assert_allclose(values[:, 2], values[:, :2].mean(1), atol=1e-14)
        assert (values[:, 0]>=values[:, 3]-1e-12).all()
        data[key] = (step, values, idx)
    return cfg, best, data


def intervals(values, strata):
    # Each draw uses the same sampled graphs across all metrics and models.
    rng = np.random.default_rng(2026)
    draws = np.zeros((5000, *values.shape[1:]))
    for indices in strata:
        x = values[indices].reshape(len(indices), -1)
        for j in range(0, len(draws), 500):
            counts = rng.multinomial(len(x), np.full(len(x), 1/len(x)), size=500)
            draws[j:j+500] += (counts @ x).reshape(500, *values.shape[1:])
    return np.quantile(draws/len(values), [.025, .975], axis=0)


def plot(table, strata):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ref = table['binary_S']['best'][1]
    names = ORDER[1:]
    delta = np.stack([table[m]['best'][1]-ref for m in names], 1)
    low, high = intervals(delta, strata)
    center = delta.mean(0)
    colors = ['#6b7585' if name.startswith('binary') else '#007970' for name in names]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True)
    for k, (ax, title) in enumerate(zip(axes, ['Structure', 'Function (RCF)', 'Joint'])):
        ax.axvline(0, lw=1, color='#99a5b5', ls='--')
        ax.set_title(title, fontsize=11, pad=11, weight='bold')
        for j, color in enumerate(colors):
            ax.plot([low[j,k]*1000, high[j,k]*1000], [j,j], color=color, lw=1.8)
            ax.scatter(center[j,k]*1000, j, color=color, s=36, edgecolors='white', linewidths=.6, zorder=3)
        ax.set_yticks(range(len(names)), names)
        ax.grid(axis='y', color='#e6eaee', lw=.6)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='both', length=0, pad=6, labelsize=9)
    axes[0].invert_yaxis()
    fig.subplots_adjust(left=.16, bottom=.19, top=.77, wspace=.2, right=.98)
    fig.text(.03, .92, 'Area differences from the topology-only structural baseline', size=14, weight='bold')
    fig.text(.03, .05, 'Difference × 1,000   |   Left of zero is better   |   Paired 95% intervals across 1,600 graphs   |   One training seed', size=9)
    fig.savefig(ROOT/'comparison.png', dpi=160)
    plt.close(fig)


def main():
    table, best, configs, secs = {}, {}, [], {}
    for mode in ORDER:
        cfg, best[mode], table[mode] = load(mode)
        configs.append({k:v for k,v in cfg.items() if k not in ['group','alpha','electric','row_mix']})
        secs[mode] = float((ROOT/mode/'seconds').read_text())
    assert all(c == configs[0] for c in configs) and configs[0]['parameters'] == 2045
    idx = table[ORDER[0]]['best'][2]
    assert all(t[2] == idx for mode in ORDER for t in table[mode].values())
    strata = [np.array([j for j, (_, f, n) in enumerate(idx) if f == fam and n == size])
              for fam in ['er','ba'] for size in [30,40,50,100,200]]
    assert [len(s) for s in strata] == [200,200,200,100,100]*2
    splits = {'all':np.arange(1600), 'er':np.concatenate(strata[:5]), 'ba':np.concatenate(strata[5:])}
    summary, comparisons = [], []
    doc = ['# 总电导、联合奖励和节点电导输入', '',
           '所有面积越低越好。主比较为 binary_S 与 electric_J。各组均按 512 张验证图的联合面积最低选模，固定第 5,000 步另作复核。结构面积和 RCF 均除以初始稳定节点数，联合面积取二者均值。旧 AUDC 仍除以原始节点数。', '']
    rec = min(ORDER, key=lambda m: best[m]['joint'])
    doc += [f'按验证集联合面积选出的组为 **{rec}**，验证值 {best[rec]["joint"]:.6f}。下表测试结果来自同一批 1,600 张合成图。', '']
    base = table['binary_S']['best'][1].mean(0)
    for mode, label in [('electric_J', '同时加入电导输入与等权联合奖励'),
                        ('electric_S', '保留结构奖励，加入电导输入'),
                        ('binary_J', '保留原输入，改用等权联合奖励')]:
        change = (table[mode]['best'][1].mean(0)/base-1)*100
        doc.append(f'- {label}，相对 binary_S 的结构面积变化 {change[0]:+.2f}%，功能面积变化 {change[1]:+.2f}%，联合面积变化 {change[2]:+.2f}%。')
    doc.append('')
    with (ROOT/'probe.csv').open() as fp:
        probes = {r['group']:r for r in csv.DictReader(fp)}
    assert set(probes) == {m for m in ORDER if m.startswith('electric')}
    doc += ['## 输入是否影响决策', '',
            '冻结验证集选出的权重，比较同一张图上的首次决策。仅把控制层边权改成 1 时，输入仍包含拓扑决定的有效电导。关闭电导输入时，模型恢复为仅使用节点度特征。完整轨迹始终用真实边权评分。', '',
            '| 模型 | 初始图数 | 改为单位边权后首步改变 | 关闭电导输入后首步改变 | 使用电导的联合面积 | 关闭电导后的联合面积 |',
            '|---|---:|---:|---:|---:|---:|']
    for mode, r in probes.items():
        assert int(r['step']) == best[mode]['step'] and int(r['n']) == 512
        doc.append(f"| {mode} | {r['n']} | {r['changed_unit_control']} | {r['changed_degree_only']} | {float(r['on_joint']):.6f} | {float(r['off_joint']):.6f} |")
    doc += ['', '这一检查反映模型对输入变化的敏感性。评估加入特征后的训练收益，应比较下方各自独立训练的模型。', '']
    plot(table, strata)
    doc += ['![各组相对纯拓扑结构基线的面积差与配对区间](comparison.png)', '',
            '图中各行均与 binary_S 比较，横轴为面积差乘以 1,000，零线左侧表示改善。灰色组仅使用拓扑，绿色组加入电导输入。', '']
    for key, title in [('best','验证集选模'),('last','统一第 5,000 步')]:
        doc += [f'## {title}', '',
                '| 组别 | 结构权重 | 步数 | 结构面积 | 功能 RCF | 联合面积 | 旧 AUDC |',
                '|---|---:|---:|---:|---:|---:|---:|']
        for mode in ORDER:
            step, x, _ = table[mode][key]
            for family, sel in splits.items():
                summary.append([mode, GROUPS[mode], key, step, family, len(sel), *x[sel].mean(0),
                                best[mode]['joint'], secs[mode]])
            doc.append(f'| {mode} | {GROUPS[mode]:.0%} | {step} | ' +
                       ' | '.join(f'{z:.6f}' for z in x.mean(0)) + ' |')
        doc += ['', '各项变化均相对左侧对照组计算。负数表示面积下降。区间为联合面积绝对差的 95% 分层配对区间。', '',
                '| 改动 | 对照 → 改动 | 结构 | RCF | 联合 | ER 联合 | BA 联合 | 联合差区间 |',
                '|---|---|---:|---:|---:|---:|---:|---:|']
        diffs = np.stack([table[b][key][1]-table[a][key][1] for _,a,b in CONTRASTS], 1)
        low, high = intervals(diffs, strata)
        for j, (label, a, b) in enumerate(CONTRASTS):
            x, y = table[a][key][1], table[b][key][1]
            changes = [(y[sel].mean(0)/x[sel].mean(0)-1)*100 for sel in splits.values()]
            for i, metric in enumerate(METRICS):
                comparisons.append([key, label, a, b, metric, x[:, i].mean(), y[:, i].mean(),
                                    diffs[:, j, i].mean(), low[j,i], high[j,i], *[z[i] for z in changes]])
            doc.append(f'| {label} | {a} → {b} | ' +
                       ' | '.join(f'{z:+.2f}%' for z in [*changes[0][:3],changes[1][2],changes[2][2]]) +
                       f' | [{low[j,2]:+.6f}, {high[j,2]:+.6f}] |')
        doc.append('')
    doc += ['## 检验范围', '',
            f'- 8 组训练、验证和测试累计 {sum(secs.values()):.0f} 秒，包含各组必要的选模及末步复测。参数均为 2,045 个，训练种子 2026，初始参数哈希一致。',
            '- 每个图族 800 张，按图族和规模分为 10 层，每层有放回抽样，组间按图配对，共 5,000 次。区间只反映固定模型的测试图差异，未校正多重比较。',
            '- 这些合成测试图曾用于早期实验。单种子短训练无法确认跨种子收益，也无法验证真实业务吞吐量。',
            '- [方法与复现](README.md) · [分组均值](summary.csv) · [配对差异](differences.csv) · [独立核验](verify.log)']
    dump('summary.csv', ['group','alpha','selection','step','family','graphs',*METRICS,'best_val_joint','group_seconds'], summary)
    dump('differences.csv', ['selection','comparison','reference','alternative','metric','mean_ref','mean_new','delta','lower','upper','pct','pct_er','pct_ba'], comparisons)
    (ROOT/'REPORT.md').write_text('\n'.join(doc)+'\n')
    print('\n'.join(doc))


if __name__ == '__main__':
    main()
