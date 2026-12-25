# -*- coding: utf-8 -*-
"""kiem_V5_menh_de.py - Kiem chung lai chung minh Menh de 1 cho ban V5 (23/12/2026).

Bon phep kiem, moi phep ung voi mot buoc cua chung minh trong ban V5 (muc 2.4):
  K1  Bo de 1 (cung thang) tren DU LIEU THAT: moi F_r khong troi, chua 2 diem bien -> min/max trung F_ref.
  K2  Buoc (ii) don dieu chat tren [0,1]^2 (1.000.000 cap ngau nhien) va phan vi du khi r > 1 (TOPSIS).
  K3  Ca menh de tren mat SO NGUYEN (luoi 0..8): diem so hoa nhau CHINH XAC xay ra thuong xuyen,
      nen quy tac hoa diem (buoc iii) duoc thu that; kem diem bi troi sat nut (1e-13, 1e-10).
  K4  Tinh can cua gia thiet: bo loc khong troi / bo mot diem bien -> co phan vi du.
Cai dat phuong phap lay tu kiem_toan_V3.py (doc lap voi mcdm.py) va doi chieu them voi mcdm.chon.
Dau ra: ../ket_qua/kiem_V5/log_kiem_V5_menh_de.txt
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kiem_toan_V3 as kt  # noqa: E402
import mcdm  # noqa: E402

OUT = os.path.join(HERE, '..', 'ket_qua', 'kiem_V5')
os.makedirs(OUT, exist_ok=True)
LOG = []


def p(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    LOG.append(s)


PHU = ['TOPSIS-mm', 'Ly tuong', 'Diem gay']          # phuong phap menh de bao phu
KHAC = ['VIKOR', 'TOPSIS-vec']                       # khong bao dam / khong ap dung


def khong_troi(F):
    F = np.asarray(F, float)
    keep = np.ones(len(F), bool)
    for i in range(len(F)):
        d = np.all(F <= F[i], 1) & np.any(F < F[i], 1)
        if d.any():
            keep[i] = False
    # bo trung lap (giu 1 ban)
    G = F[keep]
    _, idx = np.unique(G, axis=0, return_index=True)
    return G[np.sort(idx)]


def k1_bo_de_du_lieu():
    p('=== K1. BO DE 1 (cung thang) TREN DU LIEU THAT')
    refs, rec = kt.nap()
    FR = {k: v['F'] for k, v in refs.items()}
    tong = du = ok = khong_troi_ok = 0
    for r in rec:
        F = r['F']; Fref = FR[r['mat']]
        if len(F) == 0:
            continue
        tong += 1
        # F_r co that su khong troi noi bo?
        khong_troi_ok += len(khong_troi(F)) == len(F)
        a = Fref[np.argmin(Fref[:, 0])]; b = Fref[np.argmin(Fref[:, 1])]
        if kt.has(F, a) and kt.has(F, b):
            du += 1
            ok += bool(np.allclose(F.min(0), Fref.min(0), rtol=1e-5) and np.allclose(F.max(0), Fref.max(0), rtol=1e-5))
    p('So F_r khac rong: %d | F_r khong troi noi bo: %d/%d' % (tong, khong_troi_ok, tong))
    p('F_r du 2 diem bien: %d | trong do min/max trung F_ref (rtol 1e-5): %d/%d' % (du, ok, du))
    # thieu diem bien -> thang co khac khong? (de minh hoa vi sao can dieu kien)
    hep = 0; thieu = 0
    for r in rec:
        F = r['F']; Fref = FR[r['mat']]
        if len(F) < 2:
            continue
        a = Fref[np.argmin(Fref[:, 0])]; b = Fref[np.argmin(Fref[:, 1])]
        if not (kt.has(F, a) and kt.has(F, b)):
            thieu += 1
            rg_r = F.max(0) - F.min(0); rg_f = Fref.max(0) - Fref.min(0)
            hep += bool(np.any(rg_r < rg_f * (1 - 1e-5)))
    p('F_r (>= 2 diem) thieu diem bien: %d | trong do pham vi min-max hep hon F_ref o it nhat 1 muc tieu: %d' % (thieu, hep))
    return FR, rec


def k2_don_dieu():
    p('\n=== K2. BUOC (ii): DON DIEU CHAT TREN [0,1]^2')
    rng = np.random.default_rng(20261223)
    N = 1_000_000
    w1 = rng.uniform(1e-3, 1 - 1e-3, N); W = np.c_[w1, 1 - w1]
    r = rng.uniform(0, 1, (N, 2))
    # r' >= r, it nhat mot thanh phan chat (co 1/3 truong hop chi tang 1 thanh phan)
    d = rng.uniform(0, 1, (N, 2)) * (1 - r)
    m = rng.integers(0, 3, N)
    d[m == 1, 1] = 0; d[m == 2, 0] = 0
    d = np.maximum(d, 0); d[(d.sum(1) == 0), 0] = np.minimum(1e-9, 1 - r[(d.sum(1) == 0), 0])
    rp = r + d
    ok_mask = (rp > r).any(1)

    def C(R):
        dp = np.sqrt(((W * R) ** 2).sum(1)); dn = np.sqrt(((W * (1 - R)) ** 2).sum(1)); return dn / (dp + dn)

    def L(R):
        return -np.sqrt(((W * R) ** 2).sum(1))

    def K(R):
        return (1 - R[:, 0] - R[:, 1]) / np.sqrt(2)
    for nm, f in (('TOPSIS-mm C', C), ('Diem ly tuong -L', L), ('Diem gay K', K)):
        s1, s2 = f(r)[ok_mask], f(rp)[ok_mask]
        p('%-18s cap hop le %d | vi pham s(r) > s(r\') : %d | ty le s(r) == s(r\') (fp): %.2e'
          % (nm, ok_mask.sum(), int(np.sum(s1 <= s2) - np.sum(s1 == s2)), np.mean(s1 == s2)))
    # vi du ngoai hop: r = (1;0) va r' = (1,5;0) -- r troi r' nhung C(r') co the lon hon
    for w_ in (0.3, 0.5, 0.7):
        Wd = np.array([[w_, 1 - w_]])
        def Cs(R):
            dp = np.sqrt(((Wd * R) ** 2).sum(1)); dn = np.sqrt(((Wd * (1 - R)) ** 2).sum(1)); return dn / (dp + dn)
        p('  ngoai hop, w1=%.1f: C(1;0)=%.4f  C(1,5;0)=%.4f  C(3;0)=%.4f' % (w_, Cs(np.array([[1, 0.]]))[0],
                                                                        Cs(np.array([[1.5, 0.]]))[0], Cs(np.array([[3, 0.]]))[0]))


def tao_Fref(rng, G=8):
    k = int(rng.integers(2, min(G, 9) + 1))
    f1 = np.sort(rng.choice(np.arange(G + 1), k, replace=False))
    f2 = np.sort(rng.choice(np.arange(G + 1), k, replace=False))[::-1]
    sc = rng.choice([1.0, 7.0, 100.0, 1e3]) , rng.choice([1.0, 3.0, 50.0])
    off = rng.choice([0.0, 10.0, 500.0]), rng.choice([0.0, 2.0, 80.0])
    return np.c_[off[0] + sc[0] * f1, off[1] + sc[1] * f2].astype(float), sc


def tao_Fr(rng, Fref, sc, idx_bat_buoc, loc=True, nhieu=True):
    n = len(Fref)
    chon = set(idx_bat_buoc) | {i for i in range(n) if rng.random() < 0.5}
    pts = [Fref[i] for i in sorted(chon)]
    if nhieu:
        for _ in range(int(rng.integers(0, 12))):
            q = Fref[rng.integers(n)]
            kieu = rng.random()
            if kieu < 0.6:   # bi troi tren luoi so nguyen (co the bi troi yeu)
                dd = rng.integers(0, 4, 2).astype(float)
                if dd.sum() == 0:
                    dd[rng.integers(2)] = 1
                z = q + dd * np.array(sc)
            else:            # bi troi sat nut
                eps = rng.choice([1e-13, 1e-10, 1e-7])
                dd = np.array([eps, 0.0]) if rng.random() < 0.5 else np.array([0.0, eps])
                if rng.random() < 0.3:
                    dd = np.array([eps, eps])
                z = q + dd * np.maximum(np.abs(q), 1)
            pts.append(z)
    F = np.array(pts, float)
    if loc:
        F = khong_troi(F)
    rng.shuffle(F)
    return F


def co_trong(F, x):
    return bool(np.any(np.all(F == x, 1)))


def k3_k4_luoi_nguyen():
    p('\n=== K3/K4. MAT SO NGUYEN (luoi 0..8, co ti le, dich goc): hoa diem chinh xac + diem bi troi sat nut')
    rng = np.random.default_rng(20261224)
    NT = 60000
    W1 = [0.5, 0.1, 0.2, 0.25, 0.3, 0.4, 0.6, 0.7, 0.75, 0.8, 0.9]
    cnt = {k: dict(n=0, sai=0, hoa_ref=0, hoa_r=0, sai_mcdm=0) for k in PHU + KHAC}
    nec = {k: {'bo_loc': [0, 0], 'thieu_bien': [0, 0]} for k in PHU + KHAC}
    vd_sai = {}
    for t in range(NT):
        Fref, sc = tao_Fref(rng)
        w1 = W1[t % len(W1)] if t % 3 else float(rng.uniform(0.01, 0.99))
        w = np.array([w1, 1 - w1])
        ia = int(np.argmin(Fref[:, 0])); ib = int(np.argmin(Fref[:, 1]))
        for pp in PHU + KHAC:
            k = kt.pick(Fref, w, pp); x = Fref[k]
            s = kt.SC[pp](Fref, w, Fref)
            hoa = int(np.sum(s >= s.max() - kt.TOL)) > 1
            Fr = tao_Fr(rng, Fref, sc, [ia, ib, k])
            assert co_trong(Fr, Fref[ia]) and co_trong(Fr, Fref[ib]) and co_trong(Fr, x)
            sr = kt.SC[pp](Fr, w, Fr)
            c = cnt[pp]; c['n'] += 1; c['hoa_ref'] += hoa; c['hoa_r'] += int(np.sum(sr >= sr.max() - kt.TOL)) > 1
            kr = kt.pick(Fr, w, pp)
            if not np.array_equal(Fr[kr], x):
                c['sai'] += 1
                vd_sai.setdefault(pp, (Fref.tolist(), Fr.tolist(), w.tolist()))
            # doi chieu voi mcdm.chon (cai dat cua bai bao)
            if not np.array_equal(Fr[mcdm.chon(Fr, w, pp)], Fr[kr]):
                c['sai_mcdm'] += 1
            # K4a: khong loc khong troi
            Fu = tao_Fr(rng, Fref, sc, [ia, ib, k], loc=False)
            if len(Fu) > len(khong_troi(Fu)):
                nec[pp]['bo_loc'][1] += 1
                nec[pp]['bo_loc'][0] += not np.array_equal(Fu[kt.pick(Fu, w, pp)], x)
            # K4b: bo mot diem bien (khac x*)
            bo = [i for i in (ia, ib) if i != k]
            if bo and len(Fref) > 2:
                j = bo[int(rng.integers(len(bo)))]
                Fm = Fr[~np.all(Fr == Fref[j], 1)]
                if len(Fm) >= 1:
                    nec[pp]['thieu_bien'][1] += 1
                    nec[pp]['thieu_bien'][0] += not np.array_equal(Fm[kt.pick(Fm, w, pp)], x)
    p('So phep thu moi phuong phap: %d (1/3 voi w1 ngau nhien, 2/3 voi w1 huu ti, 1/11 trong so do la w1 = 0,5)' % NT)
    p('%-11s %10s %10s %14s %14s %12s' % ('phuong phap', 'du DK', 'doi lua chon', 'hoa diem F_ref', 'hoa diem F_r', 'lech mcdm'))
    for pp in PHU + KHAC:
        c = cnt[pp]
        p('%-11s %10d %10d %14d %14d %12d' % (pp, c['n'], c['sai'], c['hoa_ref'], c['hoa_r'], c['sai_mcdm']))
    p('K4 - tinh can cua gia thiet (so lan doi lua chon / so phep thu):')
    for pp in PHU + KHAC:
        a, b = nec[pp]['bo_loc'], nec[pp]['thieu_bien']
        p('   %-11s bo loc khong troi: %5d/%5d | thieu 1 diem bien: %5d/%5d' % (pp, a[0], a[1], b[0], b[1]))
    for pp, (Fref, Fr, w) in vd_sai.items():
        p('Vi du doi lua chon (%s), w = %s:\n   F_ref = %s\n   F_r   = %s' % (pp, np.round(w, 3).tolist(), Fref, Fr))


if __name__ == '__main__':
    k1_bo_de_du_lieu()
    k2_don_dieu()
    k3_k4_luoi_nguyen()
    open(os.path.join(OUT, 'log_kiem_V5_menh_de.txt'), 'w', encoding='utf-8').write('\n'.join(LOG))
