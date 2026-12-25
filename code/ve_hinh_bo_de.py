# -*- coding: utf-8 -*-
"""Hinh minh hoa Bo de 1 / Menh de 1 bang so lieu that SS70 (NSGA-II, moc 4.000 lan danh gia).
(a) mat tham chieu 17 nghiem; (b) luot 4: thieu PA 4 (diem trong) -> du a, b, x*_ref -> khung trung -> chon dung;
(c) luot 1: chi thieu PA 17 (= diem bien b) -> khung co lai -> TOPSIS-mm chon PA 8 (ben kia buoc nhay).
Trong so bang nhau, TOPSIS-mm (mcdm.chon). Ve dung kho in 13,5 cm."""
import os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import du_lieu as dl, mcdm

plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8.5, 'mathtext.fontset': 'stix',
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
                     'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5})
XANH, TIM, DO, VANG, XAM = '#1f6fb4', '#7b3fa0', '#c62828', '#f2b200', '#9e9e9e'
W = np.array([0.5, 0.5])

Fref = np.asarray(dl.ss70_tham_chieu()['F'], float); Fref = Fref[np.argsort(Fref[:, 0])]
L = {l['luot']: l for l in dl.ss70_luot() if l['alg'] == 'NSGA-II' and l['FE'] == 4000}
LUOT_DU, LUOT_THIEU = 4, 1


def co(F, x):
    return any(np.allclose(q, x, rtol=1e-5) for q in F)


def pa(x):
    return 1 + int(np.argmin(np.abs(Fref - x).sum(1)))


a, b = Fref[0], Fref[-1]
xs = Fref[mcdm.chon(Fref, W, 'TOPSIS-mm')]

fig, axs = plt.subplots(1, 3, figsize=(13.5 / 2.54, 4.7 / 2.54), sharey=True)
fig.subplots_adjust(left=0.075, right=0.995, bottom=0.165, top=0.9, wspace=0.08)
tieu_de = ['(a) $F_{ref}$: 17 nghiệm',
           '(b) $F_r$ đủ $a$, $b$: chọn đúng',
           '(c) $F_r$ thiếu $b$: chọn sai']
mats = [Fref, L[LUOT_DU]['F'], L[LUOT_THIEU]['F']]
ket = {}
for k, (ax, F) in enumerate(zip(axs, mats)):
    F = np.asarray(F, float); F = F[np.argsort(F[:, 0])]
    lo, hi = F.min(0), F.max(0)
    xr = F[mcdm.chon(F, W, 'TOPSIS-mm')]
    ket[k] = (len(F), pa(xr), lo, hi)
    if k > 0:  # khung va diem cua mat tham chieu lam nen
        ax.add_patch(Rectangle(Fref.min(0), *(Fref.max(0) - Fref.min(0)), fc='none', ec=XAM, lw=0.6, ls=(0, (3, 2))))
        thieu = np.array([q for q in Fref if not co(F, q)])
        ax.scatter(thieu[:, 0], thieu[:, 1], s=22, fc='none', ec=DO, lw=0.7, zorder=3)
    mau = XANH if k == 0 else TIM
    ax.add_patch(Rectangle(lo, *(hi - lo), fc=mau, alpha=0.07, ec=mau, lw=1.0))
    ax.plot(F[:, 0], F[:, 1], '-', color=mau, lw=0.5, alpha=0.6)
    ax.scatter(F[:, 0], F[:, 1], s=9, color=mau, zorder=4, lw=0)
    ax.scatter(*xs, s=70, marker='*', fc=VANG, ec='black', lw=0.4, zorder=6)
    if k == 2:
        ax.scatter(*xr, s=34, marker='s', fc='none', ec=DO, lw=1.1, zorder=7)
        ax.annotate('$x_r^*$ = PA %d' % pa(xr), xr, (xr[0] + 75, xr[1] + 1.1), fontsize=8, color=DO,
                    arrowprops=dict(arrowstyle='-', color=DO, lw=0.5, shrinkB=3))
        ax.annotate('thiếu $b$', b, (b[0] - 60, b[1] + 1.6), fontsize=8, color=DO, ha='center',
                    arrowprops=dict(arrowstyle='-', color=DO, lw=0.5, shrinkB=4))
        ax.text(hi[0] - 3, hi[1] - 0.25, 'khung co lại\n$f^{\\max}_1$ = %s' % ('%.1f' % hi[0]).replace('.', ','), ha='right', va='top',
                fontsize=7.5, color=TIM)
    if k == 1:
        ax.text(1040, 96.6, 'khung\ntrùng (a)', ha='right', va='center', fontsize=7.5, color=TIM)
        ax.annotate('thiếu PA 4\n(điểm trong)', Fref[3], (Fref[3][0] + 120, Fref[3][1] - 0.4), fontsize=7.5, color=DO,
                    ha='center', va='center', arrowprops=dict(arrowstyle='-', color=DO, lw=0.5, shrinkB=4))
    lab = '$x_{ref}^*$ = PA %d' % pa(xs) if k == 0 else '$x_{ref}^*$'
    ax.annotate(lab, xs, (xs[0] - 40, xs[1] - 2.3), fontsize=8, ha='center',
                arrowprops=dict(arrowstyle='-', color='black', lw=0.5, shrinkB=4))
    if k < 2:
        ax.text(b[0] - 4, b[1] + 0.35, '$b$', ha='right', va='bottom', fontsize=8.5)
    ax.text(a[0] - 6, a[1] - 0.2, '$a$', ha='right', va='top', fontsize=8.5)
    ax.set_title(tieu_de[k], fontsize=8.5, pad=3)
    ax.set_xlim(775, 1075); ax.set_ylim(91.6, 100.6)
    ax.set_xticks([800, 900, 1000]); ax.set_xlabel('$V_{bt}$ (m³)', fontsize=8, labelpad=1)
    ax.tick_params(length=2, pad=1.5)
axs[0].set_ylabel('$M_{ct}$ (t)', fontsize=8, labelpad=1)
axs[0].text(1062, 99.9, 'khung chuẩn hoá\n$[f^{\\min}, f^{\\max}]$', ha='right', va='top', fontsize=7.5, color=XANH)
for ax in axs:
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: ('%g' % v).replace('.', ',')))

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'hinh', 'Hinh2_bo_de_khung_chuan_hoa.png')
fig.savefig(out, dpi=400)
print(out)
for k, v in ket.items():
    print('o', 'abc'[k], 'so diem', v[0], 'PA chon', v[1], 'fmin', np.round(v[2], 2), 'fmax', np.round(v[3], 2))
print('x*_ref = PA', pa(xs), xs)
