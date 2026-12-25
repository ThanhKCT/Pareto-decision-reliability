# -*- coding: utf-8 -*-
"""ch3_bo_sung.py - Bo sung theo phieu phan bien (B11-22):
 (1) Bang 4 o: co PA dung x du 2 diem bien -> ti le chon dung (TOPSIS-mm, w = 0,5);
 (2) H, ti le co mat A = P(x* in F_r), H|co mat, kem khoang tin cay Wilson 95 % (moi lan chay la 1 quan sat);
 (3) Spearman IGD ~ hoi tiec THEO TUNG MOC, khoang tin cay bootstrap theo luot (2000 lan), khong dung p;
 (4) W100: mat 58 diem cu (truoc chay lai) coi nhu F_r cua mat 75 diem -> ti le giu nguyen lua chon."""
import csv, os
import numpy as np, scipy.stats as st
import du_lieu as dl, mcdm

KQ = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ket_qua')
def co(F, f): return len(F) > 0 and bool(np.any(np.all(np.isclose(F, f, rtol=1e-5), axis=1)))
def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * max(0, c - h), 100 * min(1, c + h))

rec = []   # (mat, alg, FE, luot, Fref, Fr)
S = dl.ss70_tham_chieu()['F']
for L in dl.ss70_luot(): rec.append(('SS70', L['alg'], L['FE'], L['luot'], S, L['F']))
W = dl.w100_tham_chieu()['F']
for L in dl.w100_luot(moc_vong=[1000, 2500, 5000]):
    for fe, F in list(L['ts'].items()) + [(12550, L['F'])]: rec.append(('W100', L['alg'], fe, L['luot'], W, F))
P = dl.p2_tham_chieu()['F']
for L in dl.p2_luot(): rec.append(('P2', '%s-N%d' % (L['alg'], L['N']), L['FE'], L['luot'], P, L['F']))

w = np.array([0.5, 0.5]); pp = 'TOPSIS-mm'
rows = []
for m, a, fe, r, Fr_, F in rec:
    xa, xb = Fr_[np.argmin(Fr_[:, 0])], Fr_[np.argmin(Fr_[:, 1])]
    xs = Fr_[mcdm.chon(Fr_, w, pp)]
    cd = co(F, xs); bien = co(F, xa) and co(F, xb)
    ok = len(F) > 0 and np.allclose(F[mcdm.chon(F, w, pp)], xs, rtol=1e-5)
    rows.append(dict(mat=m, alg=a, FE=fe, luot=r, co_dung=cd, du_bien=bien, trung=bool(ok)))

out = open(os.path.join(KQ, 'ch3_bo_sung.txt'), 'w', encoding='utf-8')
def pr(*x):
    s = ' '.join(str(v) for v in x); print(s); out.write(s + '\n')

pr('(1) Bang 4 o (TOPSIS-mm, w = 0,5): so truong hop chon dung / tong')
for m in ('SS70', 'W100', 'P2'):
    R = [x for x in rows if x['mat'] == m]
    cell = {}
    for cd in (True, False):
        for b in (True, False):
            g = [x for x in R if x['co_dung'] == cd and x['du_bien'] == b]
            cell[(cd, b)] = '%d/%d' % (sum(x['trung'] for x in g), len(g))
    pr(m, 'co PA dung+du bien', cell[(True, True)], '| co PA dung, thieu bien', cell[(True, False)],
       '| khong co PA dung, du bien', cell[(False, True)], '| khong co PA dung, thieu bien', cell[(False, False)])

pr('\n(2) H, A, H|A tai moc lon nhat (Wilson 95 %)')
fmax = {'SS70': 4000, 'W100': 12550, 'P2': 1000}
csvw = csv.writer(open(os.path.join(KQ, 'ch3_wilson.csv'), 'w', newline='', encoding='utf-8'))
csvw.writerow(['mat', 'alg', 'FE', 'n', 'H_%', 'H_lo', 'H_hi', 'A_%', 'A_lo', 'A_hi', 'H|A_%', 'H|A_lo', 'H|A_hi', 'du_bien_%'])
for m in ('SS70', 'W100', 'P2'):
    for a in sorted({x['alg'] for x in rows if x['mat'] == m}):
        for fe in sorted({x['FE'] for x in rows if x['mat'] == m}):
            g = [x for x in rows if x['mat'] == m and x['alg'] == a and x['FE'] == fe]
            n = len(g); k = sum(x['trung'] for x in g); na = sum(x['co_dung'] for x in g)
            ka = sum(x['trung'] for x in g if x['co_dung']); nb = sum(x['du_bien'] for x in g)
            h, A, hc = wilson(k, n), wilson(na, n), wilson(ka, na)
            csvw.writerow([m, a, fe, n, round(100 * k / n, 1), round(h[0], 1), round(h[1], 1), round(100 * na / n, 1), round(A[0], 1), round(A[1], 1),
                           round(100 * ka / na, 1) if na else '', round(hc[0], 1), round(hc[1], 1), round(100 * nb / n, 1)])
            if fe == fmax[m]:
                pr('%-5s %-14s n=%2d  H=%5.1f [%4.1f-%5.1f]  A=%5.1f  H|A=%s [%4.1f-%5.1f]  du bien=%5.1f' % (
                    m, a, n, 100 * k / n, h[0], h[1], 100 * na / n, ('%5.1f' % (100 * ka / na)) if na else '  -  ', hc[0], hc[1], 100 * nb / n))

pr('\n(3) Spearman IGD ~ hoi tiec theo tung moc (TOPSIS-mm, w = 0,5), bootstrap theo luot 2000 lan')
L = [r for r in csv.DictReader(open(os.path.join(KQ, 'ch3_luot.csv'), encoding='utf-8')) if r['pp'] == pp]
rng = np.random.default_rng(20261218)
csvs = csv.writer(open(os.path.join(KQ, 'ch3_spearman_moc.csv'), 'w', newline='', encoding='utf-8'))
csvs.writerow(['mat', 'FE', 'n', 'rho', 'lo', 'hi', 'ti_le_hoi_tiec_0_%'])
for m in ('SS70', 'W100', 'P2'):
    for fe in sorted({int(r['FE']) for r in L if r['mat'] == m}):
        g = [r for r in L if r['mat'] == m and int(r['FE']) == fe]
        x = np.array([float(r['IGD']) for r in g]); y = np.array([float(r['hoi_tiec']) for r in g])
        y = np.where(np.abs(y) < 1e-5, 0, y)   # P2: lech lam tron ~1e-6 giua nhat ky va mat tham chieu
        rho = st.spearmanr(x, y).statistic if np.ptp(y) > 0 else np.nan
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(x), len(x))
            if np.ptp(y[i]) > 0 and np.ptp(x[i]) > 0: bs.append(st.spearmanr(x[i], y[i]).statistic)
        lo, hi = (np.percentile(bs, [2.5, 97.5]) if len(bs) > 100 else (np.nan, np.nan))
        z0 = 100 * np.mean(y == 0)
        csvs.writerow([m, fe, len(x), round(rho, 3) if rho == rho else '', round(lo, 3) if lo == lo else '', round(hi, 3) if hi == hi else '', round(z0, 1)])
        pr('%-5s FE=%5d n=%3d rho=%s CI=[%s, %s] hoi tiec = 0: %.0f %%' % (m, fe, len(x), '%.2f' % rho if rho == rho else ' - ',
           '%.2f' % lo if lo == lo else '-', '%.2f' % hi if hi == hi else '-', z0))

pr('\n(4) W100: mat 58 diem cu la F_r cua mat 75 diem (10.000 bo trong so ngau nhien)')
X, F, D = dl._w100_bf()
import h5py
f = h5py.File(os.path.join(dl.W100_DIR, 'Wharf100DWT_BRUTEFORCE_FINAL.mat'), 'r')
Fo, Do = f['fit'][()].T, f['diagnostic'][()].T
ok = (~np.isnan(Do[:, 10])) & (Do[:, 8] <= 1e-9); Fc = Fo[ok][dl.khong_troi(Fo[ok])].copy(); Fc[:, 1] *= 1000
Fc = Fc[np.argsort(Fc[:, 0])]
pr('mat cu', len(Fc), 'diem; mat moi', len(W), 'diem; du 2 diem bien:', co(Fc, W[np.argmin(W[:, 0])]) and co(Fc, W[np.argmin(W[:, 1])]),
   '; so diem cu nam tren mat moi:', sum(co(W, z) for z in Fc))
Wr = np.random.default_rng(1).uniform(0, 1, 10000)
for p in list(mcdm.PHUONG_PHAP) + ['Diem gay']:
    same = cnd = cnd_ok = 0
    ws = [0.5] if p == 'Diem gay' else Wr
    for w1 in ws:
        ww = np.array([w1, 1 - w1]); xs = W[mcdm.chon(W, ww, p)]; xr = Fc[mcdm.chon(Fc, ww, p)]
        s = np.allclose(xs, xr, rtol=1e-5); same += s
        if co(Fc, xs): cnd += 1; cnd_ok += s
    pr('%-10s giu nguyen %.1f %%; khi mat cu chua x*: %d/%d dung' % (p, 100 * same / len(ws), cnd_ok, cnd))
out.close()
