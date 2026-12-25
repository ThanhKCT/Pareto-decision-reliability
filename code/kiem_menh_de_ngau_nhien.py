# -*- coding: utf-8 -*-
"""kiem_menh_de_ngau_nhien.py - Thu phan vi du cho Menh de 1 tren mat tong hop ngau nhien (22/12/2026).

Moi phep thu: F_ref = tap khong troi ngau nhien (n = 3..40 diem, hai muc tieu cuc tieu); w1 ~ U(0,1);
F_r = {a, b, x_ref*} + tap con ngau nhien cua F_ref + cac diem bi troi (p + do lech duong, ke ca do lech
rat nho 1e-13..1e-9 de thu quy tac hoa diem), sau do LOC KHONG TROI.
Kiem: (1) TOPSIS-mm, diem ly tuong, diem gay -> ky vong 0 phan vi du (Menh de 1);
      (2) VIKOR, TOPSIS-vec -> dem phan vi du (menh de khong bao dam);
      (3) Bo dieu kien "F_r khong troi" (khong loc) -> dem phan vi du (gia thiet co can khong);
      (4) Bo dieu kien "co 2 diem bien" -> dem phan vi du.
Dau ra: ../ket_qua/kiem_toan_V3/menh_de_ngau_nhien.txt (+ mot phan vi du cu the cho VIKOR neu co).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from kiem_toan_V3 import pick, same  # noqa: E402

OUT = os.path.join(HERE, '..', 'ket_qua', 'kiem_toan_V3')
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261222)


def nd(F):
    o = np.lexsort((F[:, 1], F[:, 0])); keep = []; m = np.inf
    for i in o:
        if F[i, 1] < m:
            keep.append(i); m = F[i, 1]
    return F[np.array(keep)]


def mat_ngau_nhien():
    n = rng.integers(3, 41)
    kieu = rng.integers(0, 3)
    t = np.sort(rng.random(n))
    if kieu == 0:      # cong deu
        f2 = 1 - t ** rng.uniform(0.3, 3)
    elif kieu == 1:    # co buoc nhay
        f2 = 1 - t + 0.3 * (t > rng.random()) * -1 + rng.normal(0, 0.02, n)
    else:              # ngau nhien
        f2 = rng.random(n)
    F = np.c_[t * rng.uniform(1, 1000) + rng.uniform(0, 1000), f2 * rng.uniform(1, 100) + rng.uniform(0, 100)]
    return nd(F)


def tao_Fr(Fref, keep_idx, n_dom, loc=True):
    P = [Fref[i] for i in keep_idx]
    for _ in range(n_dom):
        p_ = Fref[rng.integers(len(Fref))]
        sc = 10.0 ** rng.uniform(-13, 0) * (Fref.max(0) - Fref.min(0))
        d = rng.random(2) * sc
        if rng.random() < 0.3:
            d[rng.integers(2)] = 0.0       # bi troi yeu (bang o mot thanh phan)
        if d.max() == 0:
            d[0] = sc[0]
        P.append(p_ + d)
    F = np.array(P)
    F = np.unique(F, axis=0)
    return nd(F) if loc else F


def main():
    N = 20000
    PP = ['TOPSIS-mm', 'Ly tuong', 'Diem gay', 'VIKOR', 'TOPSIS-vec']
    pv = {k: 0 for k in PP}; pv_noloc = {k: 0 for k in PP}; pv_nobien = {k: 0 for k in PP}
    n_noloc = {k: 0 for k in PP}; n_nobien = {k: 0 for k in PP}
    vd = {}
    for it in range(N):
        Fref = mat_ngau_nhien()
        if len(Fref) < 3:
            continue
        w1 = rng.random(); w = np.array([w1, 1 - w1])
        ia, ib = int(np.argmin(Fref[:, 0])), int(np.argmin(Fref[:, 1]))
        for pp in PP:
            kx = pick(Fref, w, pp); x = Fref[kx]
            khac = [i for i in range(len(Fref)) if i not in (ia, ib, kx)]
            sub = [i for i in khac if rng.random() < rng.random()]
            nd_ = int(rng.integers(0, 15))
            # (1)(2) du dieu kien
            Fr = tao_Fr(Fref, [ia, ib, kx] + sub, nd_)
            bad = not same(Fr[pick(Fr, w, pp)], x, rtol=1e-12)
            pv[pp] += bad
            if bad and pp not in vd:
                vd[pp] = (Fref, Fr, w, x, Fr[pick(Fr, w, pp)])
            # (3) khong loc khong troi (chi xet khi tap thuc su co diem bi troi)
            Fr2 = tao_Fr(Fref, [ia, ib, kx] + sub, max(nd_, 3), loc=False)
            if len(nd(Fr2)) < len(Fr2):
                n_noloc[pp] += 1
                b2 = not same(Fr2[pick(Fr2, w, pp)], x, rtol=1e-12)
                pv_noloc[pp] += b2
                if b2 and ('noloc_' + pp) not in vd:
                    vd['noloc_' + pp] = (Fref, Fr2, w, x, Fr2[pick(Fr2, w, pp)])
            # (4) thieu mot diem bien (neu x khong phai diem bien do)
            drop = ia if rng.random() < 0.5 else ib
            if drop != kx:
                base = [i for i in [ia, ib, kx] + sub if i != drop]
                Fr3 = tao_Fr(Fref, base, nd_)
                if not any(np.allclose(z, Fref[drop]) for z in Fr3):
                    n_nobien[pp] += 1
                    pv_nobien[pp] += not same(Fr3[pick(Fr3, w, pp)], x, rtol=1e-12)
    L = ['So phep thu: %d mat ngau nhien x 5 phuong phap (w1 ~ U(0,1), moi phep thu 1 trong so)' % N]
    L.append('(1)-(2) Du dieu kien Menh de 1 (F_r loc khong troi, co a, b, x_ref*): so phan vi du')
    for pp in PP:
        L.append('   %-10s %d / %d' % (pp, pv[pp], N))
    L.append('(3) Bo buoc loc khong troi (F_r co diem bi troi): so phan vi du / so phep thu hop le')
    for pp in PP:
        L.append('   %-10s %d / %d' % (pp, pv_noloc[pp], n_noloc[pp]))
    L.append('(4) Thieu mot diem bien: so lan doi lua chon / so phep thu hop le')
    for pp in PP:
        L.append('   %-10s %d / %d' % (pp, pv_nobien[pp], n_nobien[pp]))
    for k in ('VIKOR', 'noloc_TOPSIS-mm'):
        if k in vd:
            Fref, Fr, w, x, y = vd[k]
            L.append('\nPhan vi du cu the [%s]: w = (%.4f, %.4f)' % (k, *w))
            L.append('F_ref = ' + np.array2string(Fref, precision=4, max_line_width=200).replace('\n', ' '))
            L.append('F_r   = ' + np.array2string(Fr, precision=4, max_line_width=200).replace('\n', ' '))
            L.append('chon tren F_ref: %s ; chon tren F_r: %s' % (np.round(x, 4), np.round(y, 4)))
    txt = '\n'.join(L); print(txt)
    open(os.path.join(OUT, 'menh_de_ngau_nhien.txt'), 'w', encoding='utf-8').write(txt)


if __name__ == '__main__':
    main()
