# -*- coding: utf-8 -*-
"""ve_hinh.py - Hinh 1-4 cua bai #11 (PNG 300 dpi, chu Times New Roman, nhan tieng Viet).
H1: 3 mat tham chieu + PA duoc chon (trong so bang nhau) theo 5 phuong phap
H2: quet w1 -> vi tri PA chon tren mat (chi so chuan hoa theo f1) cho 4 phuong phap co trong so
H3: ti le chon dung (TOPSIS min-max, trong so bang nhau) theo so lan danh gia FE
H4: hoi tiec (TOPSIS min-max) theo IGD cua tung luot
"""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

import du_lieu as dl
import mcdm

D = os.path.dirname(os.path.abspath(__file__))
KQ = os.path.join(D, '..', 'ket_qua')
HINH = os.path.join(D, '..', 'hinh')
os.makedirs(HINH, exist_ok=True)
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 10, 'axes.linewidth': 0.6,
                     'axes.edgecolor': '#555555', 'axes.labelcolor': '#222222', 'xtick.color': '#444444',
                     'ytick.color': '#444444', 'legend.frameon': False, 'savefig.dpi': 300,
                     'mathtext.fontset': 'stix'})
S = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
GRID = dict(color='#e6e6e6', linewidth=0.5)
PPM = [('TOPSIS-vec', 'TOPSIS (véc-tơ)', S[0], 'o'), ('TOPSIS-mm', 'TOPSIS (min–max)', S[1], 's'),
       ('VIKOR', 'VIKOR', S[2], '^'), ('Ly tuong', 'Điểm lý tưởng', S[3], 'D'), ('Diem gay', 'Điểm gãy', S[6], 'v')]
ALG = {'E-MOSFOA': (S[0], 'o'), 'B-MOSFOA': (S[1], 's'), 'NSGA-II': (S[2], '^'), 'GDE3': (S[3], 'D'),
       'MOFDA': (S[4], 'v'), 'E-MOSFOA-DE': (S[6], 'P'), 'RS': ('#8c8c8c', 'x')}
MATS = [dl.ss70_tham_chieu(), dl.w100_tham_chieu(), dl.p2_tham_chieu()]
TEN = {'SS70': '(a) SS70', 'W100': '(b) W100', 'P2': '(c) P2'}


def kieu(ax):
    ax.grid(True, **GRID)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def h1():
    fig, axs = plt.subplots(1, 3, figsize=(16 / 2.54, 6.2 / 2.54 * 1.25))
    for ax, M in zip(axs, MATS):
        F = M['F']
        ax.plot(F[:, 0], F[:, 1], '-', color='#bdbdbd', lw=1, zorder=1)
        ax.scatter(F[:, 0], F[:, 1], s=10, color='#9e9e9e', zorder=2, label='Mặt Pareto')
        for i, (pp, nh, c, mk) in enumerate(PPM):
            k = mcdm.chon(F, None if pp == 'Diem gay' else [.5, .5], pp)
            ax.scatter(F[k, 0], F[k, 1], s=70 - 10 * i, marker=mk, facecolor='none', edgecolor=c, linewidth=1.4,
                       zorder=3 + i, label=nh)
        ax.set_xlabel(M['f1'])
        ax.set_ylabel(M['f2'])
        ax.set_title(TEN[M['ten']], fontsize=9.5)
        kieu(ax)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(HINH, 'Hinh2_mat_tham_chieu_va_PA_chon.png'), bbox_inches='tight')
    plt.close(fig)


def h2():
    q = json.load(open(os.path.join(KQ, 'ch2_quet_w1.json')))
    g = np.round(np.arange(0, 1.0001, 0.001), 3)
    fig, axs = plt.subplots(1, 3, figsize=(16 / 2.54, 6.0 / 2.54 * 1.25), sharey=True)
    for ax, M in zip(axs, MATS):
        F = M['F']
        pos = (F[:, 0] - F[:, 0].min()) / (F[:, 0].max() - F[:, 0].min())
        for pp, nh, c, mk in PPM[:4]:
            s = np.array(q[M['ten']][pp])
            ax.step(g, pos[s], where='post', color=c, lw=1.6, label=nh)
        ax.axvline(0.5, color='#777777', lw=0.6, ls='--')
        ax.set_xlabel('Trọng số $w_1$ của mục tiêu $f_1$')
        ax.set_title(TEN[M['ten']], fontsize=9.5)
        ax.set_xlim(0, 1)
        kieu(ax)
    axs[0].set_ylabel('Vị trí PA được chọn trên mặt\n$(f_1 - f_{1,\\min})/(f_{1,\\max} - f_{1,\\min})$')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(HINH, 'PhuLuc_quet_trong_so.png'), bbox_inches='tight')
    plt.close(fig)


def doc_th():
    return list(csv.DictReader(open(os.path.join(KQ, 'ch3_tong_hop.csv'), encoding='utf-8')))


def h3(pp='TOPSIS-mm'):
    R = [r for r in doc_th() if r['pp'] == pp]
    pan = [('SS70', None, '(a) SS70'), ('W100', None, '(b) W100'), ('P2', 'N10', '(c) P2, N = 10'),
           ('P2', 'N20', '(d) P2, N = 20')]
    fig, axs = plt.subplots(1, 4, figsize=(16 / 2.54, 5.6 / 2.54 * 1.3), sharey=True)
    for ax, (m, nn, tt) in zip(axs, pan):
        rr = [r for r in R if r['mat'] == m and (nn is None or r['alg'].endswith(nn))]
        algs = []
        for r in rr:
            a = r['alg'].replace('-N10', '').replace('-N20', '')
            if a not in algs:
                algs.append(a)
        for a in [x for x in ALG if x in algs]:
            x = [r for r in rr if r['alg'].replace('-N10', '').replace('-N20', '') == a]
            x.sort(key=lambda r: int(r['FE']))
            c, mk = ALG[a]
            ax.plot([int(r['FE']) for r in x], [float(r['trung_%']) for r in x], '-', marker=mk, ms=4.5, color=c,
                    lw=1.5, label=a)
        if m in ('W100', 'SS70'):
            ax.set_xscale('log')
            # 23/12: bo nhan vach phu (truoc day chong nhau o SS70), nhan so kieu Viet
            tk = [500, 1000, 2000, 4000] if m == 'SS70' else [1000, 2500, 5000, 12550]
            ax.set_xticks(tk)
            ax.set_xticklabels(['{:,}'.format(v).replace(',', '.') for v in tk], fontsize=7.5,
                               rotation=0 if m == 'SS70' else 30)
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        else:
            ax.set_xticks([250, 500, 750, 1000]); ax.set_xticklabels(['250', '500', '750', '1.000'], fontsize=7.5)
        ax.set_title(tt, fontsize=9.5)
        ax.set_xlabel('Số lần đánh giá (FE)')
        ax.set_ylim(-3, 103)
        kieu(ax)
    axs[0].set_ylabel('Tỷ lệ chọn đúng (%)')
    hs, ls = {}, {}
    for ax in axs:
        for h, l in zip(*ax.get_legend_handles_labels()):
            hs.setdefault(l, h)
    ordl = [a for a in ALG if a in hs]
    fig.legend([hs[a] for a in ordl], ordl, loc='lower center', ncol=7, fontsize=8.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(HINH, 'Hinh3_ti_le_chon_dung_theo_FE.png'), bbox_inches='tight')
    plt.close(fig)


def h4(pp='TOPSIS-mm'):
    R = [r for r in csv.DictReader(open(os.path.join(KQ, 'ch3_luot.csv'), encoding='utf-8')) if r['pp'] == pp]
    fig, axs = plt.subplots(1, 3, figsize=(16 / 2.54, 5.8 / 2.54 * 1.3))
    for ax, m in zip(axs, ['SS70', 'W100', 'P2']):
        rr = [r for r in R if r['mat'] == m]
        for a in ALG:
            x = [r for r in rr if r['alg'].replace('-N10', '').replace('-N20', '') == a]
            if not x:
                continue
            c, mk = ALG[a]
            ig = np.array([float(r['IGD']) for r in x])
            ht = np.array([float(r['hoi_tiec']) for r in x])
            ax.scatter(np.maximum(ig, 1e-5), np.maximum(ht, 0) + 1e-4, s=9, marker=mk, color=c, alpha=0.55,
                       linewidths=0.6, label=a)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('IGD')
        ax.set_title(TEN[m], fontsize=9.5)
        kieu(ax)
    axs[0].set_ylabel('Tổn thất điểm số $\\Delta C$ + 10$^{-4}$')
    hs = {}
    for ax in axs:
        for h, l in zip(*ax.get_legend_handles_labels()):
            hs.setdefault(l, h)
    ordl = [a for a in ALG if a in hs]
    fig.legend([hs[a] for a in ordl], ordl, loc='lower center', ncol=7, fontsize=8.5, bbox_to_anchor=(0.5, -0.01),
               markerscale=1.8)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(HINH, 'Hinh4_hoi_tiec_theo_IGD.png'), bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    h1(); h2(); h3(); h4()
    print(os.listdir(HINH))
