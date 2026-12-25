# -*- coding: utf-8 -*-
"""ch3_diem_bien.py - Giai thich nguon sai 'chuan hoa': mat xap xi co du 2 diem bien (anchor) cua mat tham chieu khong?
Bang: mat x alg x FE: % luot co du 2 diem bien; ti le chon dung (TOPSIS-mm) khi co / khong du diem bien,
chi xet cac luot DA CO phuong an dung (de tach rieng anh huong chuan hoa)."""
import os, numpy as np
import du_lieu as dl, mcdm
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ket_qua')
def co(F, f): return bool(len(F)) and bool(np.any(np.all(np.isclose(F, f, rtol=1e-5), axis=1)))
rows = []
def chay(ten, Fref, luot):
    a, b = Fref[np.argmin(Fref[:, 0])], Fref[np.argmin(Fref[:, 1])]
    for pp in ['TOPSIS-mm', 'TOPSIS-vec']:
        fref = Fref[mcdm.chon(Fref, [.5, .5], pp)]
        grp = {}
        for L in luot:
            grp.setdefault((L['alg'], L['FE']), []).append(L['F'])
        for (alg, fe), Fs in sorted(grp.items()):
            bien = np.array([co(F, a) and co(F, b) for F in Fs])
            dung = np.array([co(F, fref) for F in Fs])
            trung = np.array([len(F) > 0 and np.allclose(F[mcdm.chon(F, [.5, .5], pp)], fref, rtol=1e-5) for F in Fs])
            m1, m0 = dung & bien, dung & ~bien
            rows.append((ten, pp, alg, fe, len(Fs), 100*bien.mean(), 100*dung.mean(), m1.sum(),
                         100*trung[m1].mean() if m1.any() else np.nan, m0.sum(), 100*trung[m0].mean() if m0.any() else np.nan))
chay('SS70', dl.ss70_tham_chieu()['F'], dl.ss70_luot())
W = dl.w100_tham_chieu(); wl = []
for L in dl.w100_luot(moc_vong=[1000, 2500, 5000]):
    wl += [dict(alg=L['alg'], FE=fe, F=F) for fe, F in L['ts'].items()] + [dict(alg=L['alg'], FE=L['FE'], F=L['F'])]
chay('W100', W['F'], wl)
pl = dl.p2_luot()
for L in pl: L['alg'] = '%s-N%d' % (L['alg'], L['N'])
chay('P2', dl.p2_tham_chieu()['F'], pl)
with open(os.path.join(OUT, 'ch3_diem_bien.csv'), 'w', encoding='utf-8') as fo:
    fo.write('mat,pp,alg,FE,so_luot,du_2_diem_bien_%,co_PA_dung_%,n_co_dung_du_bien,trung_%_khi_du_bien,n_co_dung_thieu_bien,trung_%_khi_thieu_bien\n')
    for r in rows: fo.write(','.join(('%.4g' % x) if isinstance(x, (float, np.floating)) else str(x) for x in r) + '\n')
print(open(os.path.join(OUT, 'ch3_diem_bien.csv'), encoding='utf-8').read())
