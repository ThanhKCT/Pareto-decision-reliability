# -*- coding: utf-8 -*-
"""kiem_phan_bien.py - Kiem toan theo phieu phan bien noi bo (22/12/2026).

(1) Entropy: trong so goc (p = f / sum f) co phu thuoc goc toa do / don vi khong;
    trong so entropy tren gia tri loi ich da chuan hoa min-max b = (fmax - f)/(fmax - fmin)
    -> bat bien voi phep cong hang so va doi don vi; lua chon cua 4 phuong phap voi hai cach.
(2) So luot / so mat.
(3) Mau so Menh de 1 theo bai toan x trong so x phuong phap; hoa diem tren F_ref.
Chi doc du lieu qua du_lieu.py cua thu muc bai goc (khong sua du lieu goc).
"""
import os
import sys
import numpy as np

BAI = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))  # sua 22/12: duong dan cu thieu cap 02_Projects
sys.path.insert(0, os.path.join(BAI, 'code'))
import du_lieu as dl  # noqa: E402
import mcdm  # noqa: E402

# (sua 22/12) dung duong dan mac dinh cua du_lieu.py
PP = ['TOPSIS-vec', 'TOPSIS-mm', 'VIKOR', 'Ly tuong']
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ket_qua')


def w_entropy_mm(F):
    """Entropy tren ma tran loi ich chuan hoa min-max: b_ij = (fmax - f_ij)/(fmax - fmin) in [0,1];
    p_ij = b_ij / sum_i b_ij; quy uoc 0 ln 0 = 0."""
    F = np.asarray(F, float)
    lo, hi = F.min(0), F.max(0)
    B = (hi - F) / np.where(hi - lo > 0, hi - lo, 1.0)
    P = B / B.sum(0)
    E = -(np.where(P > 0, P * np.log(np.where(P > 0, P, 1)), 0)).sum(0) / np.log(len(F))
    d = 1 - E
    return d / d.sum()


def w100_ref():
    """Mat 75 nghiem tu W100_gop.npz (4.080 to hop sau khi chay lai), cung quy tac nhu du_lieu.w100_tham_chieu."""
    z = np.load(os.path.join(BAI, 'data', 'W100', 'W100_gop.npz'))
    F, D = z['F'], z['D']
    ok = (~np.isnan(D[:, 10])) & (D[:, 8] <= 1e-9)
    Ff = F[ok]; Pp = Ff[dl.khong_troi(Ff)]; Pp = Pp[np.argsort(Pp[:, 0])].copy(); Pp[:, 1] *= 1000.0
    return dict(ten='W100', F=Pp)


def main():
    out = []
    p = lambda *a: out.append(' '.join(str(x) for x in a))
    mats = [dl.ss70_tham_chieu(), w100_ref(), dl.p2_tham_chieu()]
    p('=== (1) ENTROPY')
    for M in mats:
        F = M['F']
        w0 = mcdm.w_entropy_goc(F)
        sh = F.copy(); sh[:, 0] += F[:, 0].mean()
        sc = F.copy(); sc[:, 1] *= 1000
        w1 = w_entropy_mm(F)
        p(M['ten'], 'goc w=%.3f/%.3f | +hang so (TB f1) vao f1: %.3f/%.3f | f2 x1000: %.3f/%.3f'
          % (*w0, *mcdm.w_entropy_goc(sh), *mcdm.w_entropy_goc(sc)))
        p(M['ten'], 'min-max loi ich w=%.3f/%.3f | +hang so: %.3f/%.3f | f2 x1000: %.3f/%.3f'
          % (*w1, *w_entropy_mm(sh), *w_entropy_mm(sc)))
        for pp in PP:
            k0, k1 = mcdm.chon(F, w0, pp), mcdm.chon(F, w1, pp)
            p('   %-10s goc -> PA %d (%.5g; %.5g) | min-max -> PA %d (%.5g; %.5g)'
              % (pp, k0 + 1, *F[k0], k1 + 1, *F[k1]))
    txt = '\n'.join(out); print(txt)
    open(os.path.join(OUT, 'log_kiem_phan_bien.txt'), 'w', encoding='utf-8').write(txt)
    try:
        pr = dl.p2_luot()
        p('\nP2 so mat', len(pr), '| so luot', len({(x['alg'], x['N'], x['luot']) for x in pr}))
    except Exception as e:
        p('P2 luot: khong doc duoc', e)
    try:
        s = dl.ss70_luot()
    except Exception as e:
        p('SS70/W100 luot: khong co tep tren may nay ->', type(e).__name__); s = None
    if s is None:
        txt = '\n'.join(out); print(txt)
        open(os.path.join(OUT, 'log_kiem_phan_bien.txt'), 'w', encoding='utf-8').write(txt); return
    p('\n=== (2) SO LUOT / SO MAT')
    s, w, pr = dl.ss70_luot(), dl.w100_luot(moc_vong=[1000, 2500, 5000]), dl.p2_luot()
    p('SS70 so mat', len(s), '| so (alg,FE,luot) khac nhau', len({(x['alg'], x['FE'], x['luot']) for x in s}),
      '| so (alg,luot) khac nhau', len({(x['alg'], x['luot']) for x in s}))
    p('W100 so luot', len(w), '| so mat', sum(len(x['ts']) + 1 for x in w))
    p('P2 so mat', len(pr), '| so luot', len({(x['alg'], x['N'], x['luot']) for x in pr}))
    p('\n=== (3) MAU SO MENH DE 1')
    sets = {'SS70': (mats[0]['F'], [x['F'] for x in s]),
            'W100': (mats[1]['F'], [F for x in w for F in list(x['ts'].values()) + [x['F']]]),
            'P2': (mats[2]['F'], [x['F'] for x in pr])}
    co = lambda F, f: len(F) > 0 and bool(np.any(np.all(np.isclose(F, f, rtol=1e-5), axis=1)))
    for pp in ['TOPSIS-mm', 'Ly tuong', 'VIKOR', 'Diem gay', 'TOPSIS-vec']:
        tong = ok = 0
        dong = []
        for ten, (Fref, Frs) in sets.items():
            a, b = Fref[np.argmin(Fref[:, 0])], Fref[np.argmin(Fref[:, 1])]
            co_ab = [co(Fr, a) and co(Fr, b) for Fr in Frs]
            for w1 in ([0.5] if pp == 'Diem gay' else [0.1, 0.3, 0.5, 0.7, 0.9]):
                wv = np.array([w1, 1 - w1])
                kref = mcdm.chon(Fref, wv, pp); fr = Fref[kref]
                sc = mcdm.diem_gay(Fref) if pp == 'Diem gay' else mcdm.PHUONG_PHAP[pp](Fref, wv)
                hoa = int(np.isclose(sc, sc.max(), rtol=0, atol=1e-12).sum() > 1)
                n = k = 0
                for Fr, cab in zip(Frs, co_ab):
                    if cab and co(Fr, fr):
                        n += 1; k += bool(np.allclose(Fr[mcdm.chon(Fr, wv, pp)], fr, rtol=1e-5))
                dong.append('%s w1=%.1f PA%-3d du dk=%4d dung=%4d hoa=%d' % (ten, w1, kref + 1, n, k, hoa))
                tong += n; ok += k
        p('%-10s TONG du dieu kien %d chon dung %d' % (pp, tong, ok))
        for d in dong:
            p('     ', d)
    txt = '\n'.join(out)
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, 'log_kiem_phan_bien.txt'), 'w', encoding='utf-8').write(txt)
    print(txt)


if __name__ == '__main__':
    main()
