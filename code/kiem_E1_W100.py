# -*- coding: utf-8 -*-
"""Kiem E1 (743/4080 phuong an SAP hong) cua W100 (#6) bang du lieu CO SAN:
gop kho luu tru (REP + History.ArchiveX/ArchiveFitness) cua 30 luot E-MOSFOA + 30 luot MOFDA,
xem co diem nao (a) nam trong 743 phuong an hong cua vet can, (b) troi mat Pareto 59 diem."""
import glob, os, h5py, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'W100')
f = h5py.File(os.path.join(R, 'Wharf100DWT_BRUTEFORCE_FINAL.mat'), 'r')
X = f['Xall'][()].T; F = f['fit'][()].T; D = f['diagnostic'][()].T
bad = np.isnan(D[:, 10]); feas = (~bad) & (D[:, 8] <= 1e-9)
key = lambda x: (int(round(x[0])), int(round(x[1]*100)), int(round(x[2]*1000)))
badset = {key(x) for x in X[bad]}
pts = {}
def cell(fh, ds):
    out = []
    for r in fh[ds][()].ravel():
        a = fh[r][()]
        if a.size and a.ndim == 2: out.append(a.T)
    return out
for fn in sorted(glob.glob(os.path.join(R, 'Wharf100DWT_*_FULL_Np50_Maxit*_run*_FINAL.mat'))):
    alg = 'E' if 'EMOSFOA' in fn else 'M'
    h = h5py.File(fn, 'r')
    P = h['REP/pos'][()].T; Q = h['REP/pos_fit'][()].T
    for x, q in zip(P, Q): pts.setdefault(key(x), set()).add((alg, tuple(np.round(q, 9))))
    try:
        AX = cell(h, 'History/ArchiveX'); AF = cell(h, 'History/ArchiveFitness')
        for ax, af in zip(AX, AF):
            for x, q in zip(ax, af): pts.setdefault(key(x), set()).add((alg, tuple(np.round(q, 9))))
    except Exception as e:
        print('History loi', os.path.basename(fn), e)
print('so phuong an khac nhau trong kho cac luot:', len(pts))
inbad = {k: v for k, v in pts.items() if k in badset}
print('trong 743 phuong an hong cua vet can:', len(inbad))
# mat Pareto vet can chi tu nghiem kha thi (g = 0)
def nd(F):
    o = np.lexsort((F[:, 1], F[:, 0])); keep = []; m = np.inf
    for i in o:
        if F[i, 1] < m: keep.append(i); m = F[i, 1]
    return np.array(keep)
Ff = F[feas]; k = nd(Ff); PF = Ff[k]
print('mat Pareto vet can (chi g=0):', len(PF), ' (tep luu 59, co 1 diem bi phat)')
dom = []
for kk, v in inbad.items():
    for alg, q in v:
        q = np.array(q)
        if q[0] >= 1e5: continue
        if np.any((PF[:, 0] >= q[0]) & (PF[:, 1] >= q[1]) & ((PF[:, 0] > q[0]) | (PF[:, 1] > q[1]))):
            dom.append((kk, alg, q))
print('phuong an hong co trong kho luot va TROI mat vet can:', len(dom))
for d in dom[:30]: print(d)
# ---- tinh nhat quan: diem kho luot khop f cua vet can? ti le hong vung luot hay toi
idx = {key(x): i for i, x in enumerate(X)}
sai = 0; n = 0
for kk, v in pts.items():
    i = idx[kk]
    for alg, q in v:
        n += 1
        if not np.allclose(np.array(q), F[i], rtol=1e-4): sai += 1
print('diem kho luot so voi f vet can: lech %d / %d' % (sai, n))
K = np.array(list(pts.keys()))
for lo in (1.0, 1.2, 1.24):
    m = X[:, 1] >= lo - 1e-9
    print('x2>=%.2f: ti le hong vet can %.2f; so phuong an kho luot o vung nay %d' % (lo, bad[m].mean(), (K[:, 1] >= lo*100-0.5).sum()))
# xac suat 0 diem trung neu hong ngau nhien voi ti le vung
m = X[:, 1] >= 1.24 - 1e-9
p = bad[m].mean(); nk = (K[:, 1] >= 123.5).sum()
print('neu hong NGAU NHIEN: P(0/%d trung) = %.2e' % (nk, (1 - p) ** nk))
