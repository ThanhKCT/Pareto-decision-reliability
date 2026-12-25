# -*- coding: utf-8 -*-
"""Kiem Menh de 1 tren toan bo du lieu: neu F_r chua PA dung va 2 diem bien cua F_ref thi PA chon tren F_r = x_ref*
(ky vong dung cho TOPSIS-mm, Ly tuong, Diem gay voi moi w; VIKOR khong duoc bao dam vi S+-, R+- phu thuoc ca tap)."""
import numpy as np, du_lieu as dl, mcdm
def co(F, f): return len(F) > 0 and bool(np.any(np.all(np.isclose(F, f, rtol=1e-5), axis=1)))
sets = []
S = dl.ss70_tham_chieu()['F']; sets += [(S, L['F']) for L in dl.ss70_luot()]
W = dl.w100_tham_chieu()['F']
for L in dl.w100_luot(moc_vong=[1000, 2500, 5000]): sets += [(W, F) for F in list(L['ts'].values()) + [L['F']]]
P = dl.p2_tham_chieu()['F']; sets += [(P, L['F']) for L in dl.p2_luot()]
for pp in ['TOPSIS-mm', 'Ly tuong', 'VIKOR', 'Diem gay', 'TOPSIS-vec']:
    n = ok = 0
    for w1 in ([0.5] if pp == 'Diem gay' else [0.1, 0.3, 0.5, 0.7, 0.9]):
        w = np.array([w1, 1 - w1])
        for Fref, Fr in sets:
            a, b = Fref[np.argmin(Fref[:, 0])], Fref[np.argmin(Fref[:, 1])]
            fr = Fref[mcdm.chon(Fref, w, pp)]
            if co(Fr, a) and co(Fr, b) and co(Fr, fr):
                n += 1; ok += np.allclose(Fr[mcdm.chon(Fr, w, pp)], fr, rtol=1e-5)
    print('%-10s du dieu kien %5d  chon dung %5d' % (pp, n, ok))
