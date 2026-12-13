# Physics proof sheet: criticality benchmarks, k_eff time series, neutron balance, kinetics vs point kinetics,
# Frank-Tamm spectrum and colour. usage: python proof.py validate.json cherenkov.json telemetry.json out.jpg
import sys, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

FD = os.environ.get('FONT_DIR', '/System/Library/Fonts')
fp = os.path.join(FD, 'Hiragino Sans GB.ttc')
if os.path.exists(fp):
    font_manager.fontManager.addfont(fp)
    plt.rcParams['font.family'] = font_manager.FontProperties(fname=fp).get_name()
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.8, 'axes.edgecolor': '#888',
                     'axes.unicode_minus': False})
C1, C2, C3, C4, INK, MUTED = '#257de0', '#f47230', '#00b894', '#f2a600', '#222222', '#777777'

V = json.load(open(sys.argv[1])); CK = json.load(open(sys.argv[2])); T = json.load(open(sys.argv[3]))
out = sys.argv[4]
fig, ax = plt.subplots(2, 3, figsize=(21, 12.5))

# (a) criticality benchmarks, deviation in pcm
a = ax[0, 0]
rows = []
s = V['sood_Ua-1-0-SL']
rows.append(('单群 Sood Ua-1-0-SL\nMC - 解析(k=1)', s['dev_pcm'], s['k_std'] * 1e5))
for n, lab in (('fuel', '燃料区'), ('absorber', '吸收体区')):
    r = V['inf_' + n]
    rows.append((f'8 群无限介质·{lab}\nMC - 确定论', r['mc_minus_det_pcm'], r['k_mc_std'] * 1e5))
    rows.append((f'8 群无限介质·{lab}\n多群 - 连续能量', r['mg_minus_ce_pcm'], r['k_ce_std'] * 1e5))
for k, v in V.items():
    if k.startswith('bench_'):
        lab = '二维裸燃料方块' if 'bare' in k else '二维燃料+吸收体环'
        rows.append((f'{lab}\n8 群 MC - 连续能量', v['diff_pcm'], np.hypot(v['k_mc_std'], v['k_ce_std']) * 1e5))
y = np.arange(len(rows))[::-1]
a.errorbar([r[1] for r in rows], y, xerr=[2 * r[2] for r in rows], fmt='o', color=C1, ms=8, capsize=4, lw=2)
a.axvline(0, color=MUTED, lw=1)
a.set_yticks(y); a.set_yticklabels([r[0] for r in rows], fontsize=11)
a.set_xlabel('Δk（pcm，误差棒 2σ）')
a.set_title('临界基准对比', loc='left', fontsize=15, color=INK)
a.text(0.98, 0.97, '二维有限堆芯的偏差来自 8 群 P0 输运修正\n与无限介质能谱收缩（强泄漏时低估泄漏）', transform=a.transAxes,
       ha='right', va='top', fontsize=10.5, color=MUTED)
for yy, r in zip(y, rows):
    a.text(r[1] + 2 * r[2] + 40, yy, f'{r[1]:+.0f}', ha='left', va='center', fontsize=11, color=INK)
a.set_xlim(-400, max(r[1] + 2 * r[2] for r in rows) + 350)

# (b) k_eff time series
b = ax[0, 1]
f = np.array([t['f'] for t in T]); k = np.array([t['k_dyn'] for t in T])
b.plot(f, k, color=C1, lw=1.5, label='瞬时 k_eff（每帧中子平衡）')
ks = [(t['f'], t['k_static'], t['k_static_std']) for t in T if 'k_static' in t]
if ks:
    b.errorbar([q[0] for q in ks], [q[1] for q in ks], yerr=[2 * q[2] for q in ks], fmt='s', color=C2, ms=8,
               label='静态 k_eff（功率迭代）')
b.axhline(1, color=MUTED, lw=1)
b.set_ylim(min(0.985, k.min() - 0.002), max(1.015, k.max() + 0.002))
ab_ = np.array([t['absorber_frac'] for t in T]); ok_ = ab_ < 0.7
b.set_xlabel('视频帧'); b.set_title(f'k_eff 时序：剪影<70% 的帧中位数 {np.median(k[ok_]):.4f}，{np.mean(abs(k[ok_]-1)<0.01)*100:.0f}% 在 1±0.01 内', loc='left', fontsize=15)
b.legend(frameon=True, framealpha=0.92, facecolor='white', edgecolor='none', loc='lower left')
ab = np.array([t['absorber_frac'] for t in T])
lowfuel = ab > 0.85
if lowfuel.any():
    b.fill_between(f, b.get_ylim()[0], b.get_ylim()[1], where=lowfuel, color='#dddddd', alpha=0.6, lw=0, label='剪影占画面 >85%（燃料不足）')
    b.legend(frameon=True, framealpha=0.92, facecolor='white', edgecolor='none', loc='lower left')

# (c) neutron balance + estimator agreement
c = ax[0, 2]
bal = np.array([t['balance'] for t in T]); rat = np.array([t['abs_ce_over_analog'] for t in T])
c.plot(f, (rat - 1) * 100, color=C3, lw=1.2, label='吸收率：碰撞估计 / 逐事件计数 - 1（两者尾部外推方式不同）')
c.plot(f, bal * 100, color=C1, lw=1.5, label='中子守恒残差（产生 - 吸收 - 泄漏，含尾部外推）')
c.set_ylabel('%'); c.set_xlabel('视频帧')
c.set_title(f'中子守恒：残差 |max| {np.abs(bal).max():.1e}', loc='left', fontsize=15)
c.legend(frameon=False, loc='upper left', fontsize=11)

# (d) kinetics vs point kinetics
d = ax[1, 0]
for (key, kv), col in zip(V['kinetics'].items(), (C1, C2)):
    t = np.arange(len(kv['P_mc'])) / 30
    p0 = np.mean(kv['P_mc'][:30]); q0 = np.mean(kv['P_pk'][:30])
    d.plot(t, np.array(kv['P_mc']) / p0, color=col, lw=1.5, label=f'蒙特卡洛 ρ={key[4:]}')
    d.plot(t, np.array(kv['P_pk']) / q0, color=INK, lw=1, ls='--')
d.plot([], [], color=INK, ls='--', lw=1, label='点堆动力学（6 群缓发中子）')
d.set_xlabel('时间（s），1 s 处阶跃引入反应性'); d.set_ylabel('相对功率')
d.set_title('缓发中子动力学核验', loc='left', fontsize=15); d.legend(frameon=False, fontsize=11)

# (e) Frank-Tamm spectrum
e = ax[1, 1]
lam = np.array(CK['lam']); ppf = np.array(CK['ppf'])
aw = None
e.plot(lam, ppf / ppf[lam == 400], color=C1, lw=2, label=f'池水中产生（拟合斜率 λ^{CK["loglog_slope_350_650"]:.2f}）')
e.plot(lam, (400 / lam) ** 2, color=MUTED, lw=1, ls='--', label='Frank–Tamm 关系 λ^-2')
if 'trans6' in CK:
    e.plot(lam, ppf * np.array(CK['trans6']) / ppf[lam == 400], color=C3, lw=2, label='穿过 6 m 池水后')
e.set_xlabel('波长（nm）'); e.set_ylabel('光子数谱（400 nm 归一）')
e.set_title(f'切伦科夫光谱：每次裂变 {CK["photons_per_fission_300_600"]:.0f} 个光子（300–600 nm）', loc='left', fontsize=15)
e.legend(frameon=False)

# (f) colour and thresholds (text panel)
g = ax[1, 2]
g.axis('off')
rgb = np.clip(np.array(CK['rgb_lin_depth6m']) / max(CK['rgb_lin_depth6m']), 0, 1) ** (1 / 2.2)
g.add_patch(plt.Rectangle((0.0, 0.62), 0.28, 0.3, color=rgb, transform=g.transAxes))
lines = [f'渲染色（6 m 池水后）CIE xy = ({CK["xy_depth6m"][0]:.3f}, {CK["xy_depth6m"][1]:.3f})',
         f'水折射率 n(589 nm) = {CK["n_589"]:.4f}',
         f'切伦科夫阈值 β > 1/n = {CK["beta_threshold_400nm"]:.3f}（400 nm）',
         f'电子阈值动能 {CK["T_threshold_MeV_400nm"] * 1000:.0f} keV',
         f'β→1 时 300–600 nm 光产额 {CK["photons_per_cm_beta1_300_600"]:.0f} 光子/cm',
         f'1 MeV 电子全程 {CK["photons_1MeV_electron_300_600"]:.0f} 个光子',
         f'瞬发裂变 γ：{CK["fission_gammas_per_fission"]:.1f} 个/裂变，{CK["fission_gamma_energy_MeV"]:.1f} MeV',
         f'缓发中子份额 β = {V["beta"] * 1e5:.0f} pcm（ENDF/B-VIII.0）']
for i, l in enumerate(lines):
    g.text(0.0, 0.52 - i * 0.068, l, transform=g.transAxes, fontsize=13.5, color=INK)
g.set_title('切伦科夫与动力学参数', loc='left', fontsize=15)
fig.tight_layout()
fig.savefig(out, dpi=110)
print(out)
