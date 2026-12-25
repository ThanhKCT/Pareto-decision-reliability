# -*- coding: utf-8 -*-
"""du_lieu.py - Doc 3 bo du lieu CO SAN cho bai #11 (khong chay FEM moi).

SS70 : ben 70.000 DWT, ket cau ben tren (bai JTST, '2. JTST. bai 7/code_v2'), khao sat toan bo 24.960 PA,
       mat Pareto chinh xac 17 diem; f1 = the tich be tong (m3), f2 = khoi luong cot thep (t).
       Luot: compare_algorithms_v2.mat (E-MOSFOA, E-MOSFOA-DE, B-MOSFOA, NSGA-II, RS x 500/1000/2000/4000 FE x 30).
W100 : ben 100.000 DWT, he coc (bai ICSCE, '6. ICSCE. bai 6/Wharf100DWT'), khao sat toan bo 4.080 PA
       (ban dau 743 SAP hong do phien SAP suy giam; da chay lai 18/12 -> 4.080 tinh duoc), mat kha thi 75 diem;
       f1 = khoi luong (t), f2 = chuyen vi ngang lon nhat (m -> doi ra mm).
       Luot: 30 E-MOSFOA (Np50, 250 vong) + 30 MOFDA (Np50, 50 vong), co lich su kho theo vong.
P2   : ben 100.000 DWT, bai toan P2 (bai JMST vong 2, '1. JMST. bai 7/.../05_P1_P2'), mat 'tot nhat da biet'
       34 diem (hop 160 luot); f1 = chi phi (ty dong), f2 = chuyen vi (mm).
       Luot: B-/E-MOSFOA, NSGA-II, GDE3 x N10/N20 x 20 luot; moc 250/500/750/1000 FE tu nhat ky.
Moi mat tra ve dang ma tran F (n x 2), CA HAI muc tieu cuc tieu.
"""
import glob
import os

import h5py
import numpy as np
import scipy.io as sio

# Goi phan bien: du lieu nguon nam trong ../data (cung ten tep, cung dinh dang voi nghien cuu nguon)
GOC = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data'))
SS70_DIR = os.path.join(GOC, 'SS70')
W100_DIR = os.path.join(GOC, 'W100')
P2_DIR = os.path.join(GOC, 'P2')


def khong_troi(F):
    """Chi so cac dong khong bi troi (2 muc tieu cuc tieu); trung lap chi giu 1."""
    F = np.asarray(F, float)
    if len(F) == 0:
        return np.array([], dtype=int)
    idx = np.lexsort((F[:, 1], F[:, 0]))
    giu, m = [], np.inf
    for i in idx:
        if F[i, 1] < m:
            giu.append(i)
            m = F[i, 1]
    return np.array(giu, dtype=int)


def mat(F):
    F = np.asarray(F, float)
    P = F[khong_troi(F)]
    return P[np.argsort(P[:, 0])]


# ------------------------------------------------------------------ SS70
def ss70_tham_chieu():
    import csv
    rows = list(csv.DictReader(open(os.path.join(SS70_DIR, 'true_pareto_v2.csv'), encoding='utf-8')))
    F = np.array([[float(r['f1_V_m3']), float(r['f2_steel_t'])] for r in rows])
    X = np.array([[float(r['h_DN_m']), float(r['h_DD_m']), float(r['h_DCT_m']), float(r['t_BMC_m'])] for r in rows])
    o = np.argsort(F[:, 0])
    return dict(ten='SS70', F=F[o], X=X[o], rows=[rows[i] for i in o],
                f1='$V_{bt}$ (m³)', f2='$M_{ct}$ (t)', exact=True)


def ss70_luot():
    d = sio.loadmat(os.path.join(SS70_DIR, 'compare_algorithms_v2.mat'), squeeze_me=True, struct_as_record=False)
    out = []
    for c in d['C']:
        F = np.atleast_2d(np.asarray(c.front, float))
        if F.size == 0:
            F = np.zeros((0, 2))
        out.append(dict(alg=str(c.alg), FE=int(c.budget), luot=int(c.run), F=mat(F) if len(F) else F,
                        HV=float(c.HV), IGD=float(c.IGD)))
    return out


# ------------------------------------------------------------------ W100
def _w100_bf():
    f = h5py.File(os.path.join(W100_DIR, 'Wharf100DWT_BRUTEFORCE_FINAL.mat'), 'r')
    X = f['Xall'][()].T
    F = f['fit'][()].T.copy()
    D = f['diagnostic'][()].T
    # Ghep ket qua chay lai 743 PA SAP hong (18/12/2026, B11-23); tep goc #6 giu nguyen
    g = os.path.join(W100_DIR, 'W100_gop.npz')
    if os.path.exists(g):
        z = np.load(g)
        assert np.allclose(z['X'], X)
        F, D = z['F'].copy(), z['D'].copy()
    return X, F, D


def _k(x):
    return (int(round(x[0])), int(round(x[1] * 100)), int(round(x[2] * 1000)))


def w100_tham_chieu():
    X, F, D = _w100_bf()
    ok = (~np.isnan(D[:, 10])) & (D[:, 8] <= 1e-9)        # tinh duoc va g = 0
    Xf, Ff = X[ok], F[ok]
    k = khong_troi(Ff)
    Xp, Fp = Xf[k], Ff[k]
    o = np.argsort(Fp[:, 0])
    Fp = Fp[o].copy(); Fp[:, 1] *= 1000.0                  # m -> mm
    return dict(ten='W100', F=Fp, X=Xp[o], f1='$M$ (t)', f2='$U$ (mm)', exact=True,
                n_tong=len(X), n_tinh_duoc=int((~np.isnan(D[:, 10])).sum()), n_kha_thi=int(ok.sum()))


def w100_luot(moc_vong=None):
    """Mat moi luot (chi nghiem kha thi g = 0, tra theo bang vet can). moc_vong: list chi so vong (0-based) de
    lay kho luu tru tai cac vong do (History.ArchiveX); None -> chi kho cuoi REP."""
    X, F, D = _w100_bf()
    tra = {_k(x): i for i, x in enumerate(X)}
    kt = (~np.isnan(D[:, 10])) & (D[:, 8] <= 1e-9)

    def loc(PX):
        I = [tra[_k(x)] for x in PX]
        I = sorted({i for i in I if kt[i]})
        if not I:
            return np.zeros((0, 2))
        Fi = F[I].copy(); Fi[:, 1] *= 1000.0
        return mat(Fi)

    out = []
    for fn in sorted(glob.glob(os.path.join(W100_DIR, 'Wharf100DWT_*_FULL_Np50_Maxit*_run*_FINAL.mat'))):
        alg = 'E-MOSFOA' if 'EMOSFOA' in fn else 'MOFDA'
        r = int(fn.split('_run')[1][:2])
        h = h5py.File(fn, 'r')
        cfe = h['History/CumulativeFEs'][()].ravel()
        rec = dict(alg=alg, luot=r, F=loc(h['REP/pos'][()].T), FE=int(cfe[-1]), ts={})
        if moc_vong is not None:
            AX = [h[x][()].T for x in h['History/ArchiveX'][()].ravel()]
            for fe in moc_vong:                                  # moc theo SO FE (lay vong cuoi co CumulativeFEs <= fe)
                j = np.where(cfe <= fe)[0]
                if len(j):
                    rec['ts'][fe] = loc(AX[j[-1]]) if AX[j[-1]].size else np.zeros((0, 2))
        out.append(rec)
    return out


# ------------------------------------------------------------------ P2
def p2_tham_chieu():
    import csv
    rows = list(csv.DictReader(open(os.path.join(P2_DIR, 'phan_tich', 'p2_mat_pareto_hop.csv'), encoding='utf-8')))
    F = np.array([[float(r['f1_ty']), float(r['f2_mm'])] for r in rows])
    X = np.array([[int(r['ix']), int(r['izb']), int(r['it']), int(r['izt'])] for r in rows])
    o = np.argsort(F[:, 0])
    return dict(ten='P2', F=F[o], X=X[o], f1='$C$ (tỷ đồng)', f2='$U$ (mm)', exact=False)


def p2_luot(moc=(0.25, 0.5, 0.75, 1.0)):
    out = []
    for f in sorted(glob.glob(os.path.join(P2_DIR, 'luot', 'P2_*.mat'))):
        d = sio.loadmat(f, squeeze_me=True)
        if int(d['luot']) == 99:
            continue
        Fl = np.atleast_2d(d['Flog']).astype(float)
        fs = np.atleast_1d(d['feasLog']).astype(bool)
        maxFE = int(d['maxFE'])
        for m in moc:
            fe = int(round(m * maxFE))
            Fx = Fl[:fe][fs[:fe]]
            out.append(dict(alg=str(d['ten']), N=int(d['N']), luot=int(d['luot']), FE=fe,
                            F=mat(Fx) if len(Fx) else np.zeros((0, 2))))
    return out


if __name__ == '__main__':
    for fn in (ss70_tham_chieu, w100_tham_chieu, p2_tham_chieu):
        R = fn()
        print(R['ten'], len(R['F']), 'diem; f1', R['F'][:, 0].min(), '-', R['F'][:, 0].max(),
              '; f2', R['F'][:, 1].min(), '-', R['F'][:, 1].max())
    W = w100_tham_chieu(); print('W100', W['n_tong'], W['n_tinh_duoc'], W['n_kha_thi'])
    s = ss70_luot(); print('SS70 luot', len(s), 'rong', sum(len(x['F']) == 0 for x in s))
    w = w100_luot(moc_vong=[1000, 2500, 5000]); print('W100 luot', len(w), [(x['alg'], x['FE'], len(x['F'])) for x in w[:2]],
                                                       {fe: len(v) for fe, v in w[0]['ts'].items()}, w[-1]['FE'])
    p = p2_luot(); print('P2 luot-moc', len(p))
