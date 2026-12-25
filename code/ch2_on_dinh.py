# -*- coding: utf-8 -*-
"""ch2_on_dinh.py - CH2: do on dinh cua lua chon tren 3 mat tham chieu (SS70, W100, P2).

Dau ra (../ket_qua/):
  ch2_lua_chon.csv      mat x trong so (bang nhau/entropy/CRITIC) x phuong phap -> phuong an chon
  ch2_monte_carlo.csv   mat x phuong phap: so PA khac nhau duoc chon, P_max, so PA co P > 5 %, khoang w1 giu lua chon goc
  ch2_xac_suat.csv      xac suat duoc chon cua tung PA (Monte Carlo)
  ch2_dong_thuan.csv    ti le dong thuan giua cac cap phuong phap (cung bo trong so ngau nhien)
  ch2_dao_hang.csv      ti le dao hang khi bo 1 PA khong duoc chon / khi them 1 PA bi troi
  ch2_quet_w1.json      w1 -> PA chon (de ve hinh)
"""
import json
import os

import numpy as np

import du_lieu as dl
import mcdm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ket_qua')
os.makedirs(OUT, exist_ok=True)
PP = ['TOPSIS-vec', 'TOPSIS-mm', 'VIKOR', 'Ly tuong']
NMC = 10000
RNG = np.random.default_rng(20261217)
W1 = RNG.random(NMC)                       # Dirichlet(1,1) cho 2 tieu chi = U(0,1)


def main():
    mats = [dl.ss70_tham_chieu(), dl.w100_tham_chieu(), dl.p2_tham_chieu()]
    rows_sel, rows_mc, rows_p, rows_dt, rows_rr, quet = [], [], [], [], [], {}
    for M in mats:
        F, ten = M['F'], M['ten']
        n = len(F)
        wset = {'Bang nhau': np.array([.5, .5]), 'Entropy': mcdm.w_entropy(F), 'CRITIC': mcdm.w_critic(F)}
        # -- diem gay (khong trong so)
        kg = mcdm.chon(F, None, 'Diem gay')
        rows_sel.append((ten, '-', 'Diem gay', '-', kg + 1, *F[kg]))
        for wn, w in wset.items():
            for pp in PP:
                k = mcdm.chon(F, w, pp)
                rows_sel.append((ten, wn, pp, '%.3f/%.3f' % tuple(w), k + 1, *F[k]))
        # -- Monte Carlo
        C = {pp: np.array([mcdm.chon(F, [a, 1 - a], pp) for a in W1]) for pp in PP}
        for pp in PP:
            cnt = np.bincount(C[pp], minlength=n) / NMC
            k0 = mcdm.chon(F, [.5, .5], pp)
            # khoang w1 lien tuc quanh 0,5 giu nguyen lua chon goc (quet min 0,001)
            g = np.round(np.arange(0, 1.0001, 0.001), 3)
            s = np.array([mcdm.chon(F, [a, 1 - a], pp) for a in g])
            quet.setdefault(ten, {})[pp] = s.tolist()
            i5 = 500
            lo = i5
            while lo > 0 and s[lo - 1] == k0:
                lo -= 1
            hi = i5
            while hi < len(g) - 1 and s[hi + 1] == k0:
                hi += 1
            rows_mc.append((ten, pp, n, int((cnt > 0).sum()), cnt.max(), int(cnt.argmax()) + 1,
                            int((cnt > 0.05).sum()), cnt[k0], g[lo], g[hi]))
            for i in range(n):
                rows_p.append((ten, pp, i + 1, F[i, 0], F[i, 1], cnt[i]))
        for i, a in enumerate(PP):
            for b in PP[i + 1:]:
                rows_dt.append((ten, a, b, float((C[a] == C[b]).mean())))
        # -- dao hang: (a) bo 1 PA khong duoc chon; (b) them 1 PA bi troi (dich chuyen A-/chuan hoa)
        for pp in PP:
            for wn in ['Bang nhau']:
                w = wset[wn]
                k0 = mcdm.chon(F, w, pp)
                doi = 0
                for j in range(n):
                    if j == k0:
                        continue
                    G = np.delete(F, j, axis=0)
                    k1 = mcdm.chon(G, w, pp)
                    if not np.allclose(G[k1], F[k0]):
                        doi += 1
                # them PA bi troi: lay ngau nhien 1000 diem trong hop [f_min, 1.5 f_max] bi troi boi it nhat 1 diem cua F
                doi2, tong2 = 0, 0
                lo, hi = F.min(axis=0), F.max(axis=0)
                for _ in range(1000):
                    z = lo + RNG.random(2) * (hi - lo) * np.array([1.5, 1.5])
                    if not np.any((F[:, 0] <= z[0]) & (F[:, 1] <= z[1])):
                        continue
                    tong2 += 1
                    G = np.vstack([F, z])
                    k1 = mcdm.chon(G, w, pp)
                    if not np.allclose(G[k1], F[k0]):
                        doi2 += 1
                rows_rr.append((ten, pp, wn, n - 1, doi, doi / (n - 1), tong2, doi2, doi2 / max(tong2, 1)))
        # diem gay: dao hang khi bo 1
        doi = 0
        for j in range(n):
            if j == kg:
                continue
            G = np.delete(F, j, axis=0)
            if not np.allclose(G[mcdm.chon(G, None, 'Diem gay')], F[kg]):
                doi += 1
        rows_rr.append((ten, 'Diem gay', '-', n - 1, doi, doi / (n - 1), 0, 0, np.nan))

    def ghi(fn, head, rows):
        with open(os.path.join(OUT, fn), 'w', encoding='utf-8') as fo:
            fo.write(head + '\n')
            for r in rows:
                fo.write(','.join(('%.6g' % x) if isinstance(x, (float, np.floating)) else str(x) for x in r) + '\n')

    ghi('ch2_lua_chon.csv', 'mat,trong_so,phuong_phap,w1/w2,PA,f1,f2', rows_sel)
    ghi('ch2_monte_carlo.csv', 'mat,phuong_phap,n,so_PA_duoc_chon,P_max,PA_P_max,so_PA_P>5%,P_PA_goc,w1_tu,w1_den', rows_mc)
    ghi('ch2_xac_suat.csv', 'mat,phuong_phap,PA,f1,f2,P', rows_p)
    ghi('ch2_dong_thuan.csv', 'mat,pp_a,pp_b,ti_le_dong_thuan', rows_dt)
    ghi('ch2_dao_hang.csv', 'mat,phuong_phap,trong_so,so_lan_bo,so_lan_doi,ti_le_bo,so_lan_them_troi,so_lan_doi_them,ti_le_them',
        rows_rr)
    json.dump(quet, open(os.path.join(OUT, 'ch2_quet_w1.json'), 'w'))
    for fn in ['ch2_lua_chon.csv', 'ch2_monte_carlo.csv', 'ch2_dong_thuan.csv', 'ch2_dao_hang.csv']:
        print('=====', fn)
        print(open(os.path.join(OUT, fn), encoding='utf-8').read())


if __name__ == '__main__':
    main()
