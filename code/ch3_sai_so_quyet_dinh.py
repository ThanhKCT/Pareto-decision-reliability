# -*- coding: utf-8 -*-
"""ch3_sai_so_quyet_dinh.py - CH3: sai so o muc quyet dinh khi mat Pareto chi xap xi.

Voi moi luot r (mat xap xi F_r) va phuong phap M (trong so bang nhau; them: trung binh theo luoi w1):
  x_ref* = PA chon tren mat tham chieu F_ref; x_r* = PA chon tren F_r (thang do cua chinh F_r).
  trung  : x_r* trung x_ref* (cung vec-to muc tieu)
  hoi tiec: s_ref(x_ref*) - s_ref(x_r*), s_ref = diem cua M tinh theo thang do + A+/A- cua F_ref
            (TOPSIS: he so gan gui; VIKOR: Q; Ly tuong: khoang cach; Diem gay: khoang cach den duong noi)
  df1, df2: (f(x_r*) - f(x_ref*)) / f(x_ref*) (%)
  Tach nguon sai: x_fix = PA chon tren F_r nhung voi thang do cua F_ref.
     thieu diem  : x_fix != x_ref*  (PA dung khong co trong F_r, hoac bi thay bang PA khac)
     chuan hoa   : x_fix == x_ref* nhung x_r* != x_ref*
  IGD: tu F_ref den F_r, chuan min-max theo F_ref.
Dau ra ../ket_qua/: ch3_luot.csv (tung luot), ch3_tong_hop.csv (theo mat x thuat toan x FE x phuong phap),
                    ch3_spearman.csv (hoi tiec ~ IGD).
"""
import os

import numpy as np
from scipy import stats

import du_lieu as dl
import mcdm

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'ket_qua')
os.makedirs(OUT, exist_ok=True)
PP = ['TOPSIS-vec', 'TOPSIS-mm', 'VIKOR', 'Ly tuong', 'Diem gay']
LUOI_W = np.linspace(0.1, 0.9, 9)


def igd(Fr, Fref):
    if len(Fr) == 0:
        return np.nan
    td = mcdm.thang_do(Fref, 'minmax')
    A, B = mcdm.ap_thang_do(Fref, td), mcdm.ap_thang_do(Fr, td)
    d = np.sqrt(((A[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))
    return float(d.min(axis=1).mean())


def danh_gia(Fr, Fref, pp, w):
    kref = mcdm.chon(Fref, w, pp)
    fref = Fref[kref]
    if len(Fr) == 0:
        return None
    k = mcdm.chon(Fr, w, pp)
    fr = Fr[k]
    s = mcdm.diem_theo_tham_chieu(np.vstack([fref, fr]), Fref, w, pp)
    sfix = mcdm.diem_theo_tham_chieu(Fr, Fref, w, pp)
    best = np.flatnonzero(np.isclose(sfix, sfix.max(), rtol=0, atol=1e-12))
    ffix = Fr[best[np.argmin(Fr[best, 0])]]
    trung = bool(np.allclose(fr, fref, rtol=1e-5))
    co_dung = bool(np.any(np.all(np.isclose(Fr, fref, rtol=1e-5), axis=1)))
    nguon = '' if trung else ('thieu_diem' if not np.allclose(ffix, fref, rtol=1e-5) else 'chuan_hoa')
    return dict(trung=trung, co_dung=co_dung, nguon=nguon, hoi_tiec=float(s[0] - s[1]),
                df1=100 * (fr[0] - fref[0]) / fref[0], df2=100 * (fr[1] - fref[1]) / fref[1])


def chay(ten, Fref, luot, khoa):
    rows = []
    for L in luot:
        Fr = L['F']
        g = igd(Fr, Fref)
        for pp in PP:
            r = danh_gia(Fr, Fref, pp, np.array([.5, .5]))
            if r is None:
                continue
            # trung binh ti le trung theo luoi trong so (bo qua voi Diem gay)
            if pp != 'Diem gay':
                hw = np.mean([danh_gia(Fr, Fref, pp, np.array([a, 1 - a]))['trung'] for a in LUOI_W])
            else:
                hw = float(r['trung'])
            rows.append(dict(mat=ten, **{k: L[k] for k in khoa}, n=len(Fr), IGD=g, pp=pp, trung_w=hw, **r))
    return rows


def main():
    tat_ca = []
    S = dl.ss70_tham_chieu()
    tat_ca += chay('SS70', S['F'], dl.ss70_luot(), ['alg', 'FE', 'luot'])
    W = dl.w100_tham_chieu()
    wl = dl.w100_luot(moc_vong=[1000, 2500, 5000])
    wl2 = []
    for L in wl:
        for fe, Fx in L['ts'].items():
            wl2.append(dict(alg=L['alg'], FE=fe, luot=L['luot'], F=Fx))
        wl2.append(dict(alg=L['alg'], FE=L['FE'], luot=L['luot'], F=L['F']))
    tat_ca += chay('W100', W['F'], wl2, ['alg', 'FE', 'luot'])
    P = dl.p2_tham_chieu()
    pl = dl.p2_luot()
    for L in pl:
        L['alg'] = '%s-N%d' % (L['alg'], L['N'])
    tat_ca += chay('P2', P['F'], pl, ['alg', 'FE', 'luot'])

    cols = ['mat', 'alg', 'FE', 'luot', 'n', 'IGD', 'pp', 'trung', 'co_dung', 'nguon', 'hoi_tiec', 'df1', 'df2', 'trung_w']
    with open(os.path.join(OUT, 'ch3_luot.csv'), 'w', encoding='utf-8') as fo:
        fo.write(','.join(cols) + '\n')
        for r in tat_ca:
            fo.write(','.join(('%.6g' % r[c]) if isinstance(r[c], float) else str(r[c]) for c in cols) + '\n')

    # tong hop
    import itertools
    key = lambda r: (r['mat'], r['alg'], r['FE'], r['pp'])
    tat_ca.sort(key=key)
    th, sp = [], []
    for k, grp in itertools.groupby(tat_ca, key=key):
        g = list(grp)
        tr = np.array([x['trung'] for x in g])
        ht = np.array([x['hoi_tiec'] for x in g])
        th.append((*k, len(g), 100 * tr.mean(), 100 * np.mean([x['trung_w'] for x in g]),
                   100 * np.mean([x['co_dung'] for x in g]),
                   100 * np.mean([x['nguon'] == 'thieu_diem' for x in g]),
                   100 * np.mean([x['nguon'] == 'chuan_hoa' for x in g]),
                   ht.mean(), np.median(ht), ht.max(),
                   np.mean(np.abs([x['df1'] for x in g])), np.max(np.abs([x['df1'] for x in g])),
                   np.mean(np.abs([x['df2'] for x in g])), np.max(np.abs([x['df2'] for x in g])),
                   np.mean([x['IGD'] for x in g])))
    with open(os.path.join(OUT, 'ch3_tong_hop.csv'), 'w', encoding='utf-8') as fo:
        fo.write('mat,alg,FE,pp,so_luot,trung_%,trung_luoiw_%,co_PA_dung_%,sai_thieu_diem_%,sai_chuan_hoa_%,'
                 'hoi_tiec_TB,hoi_tiec_trung_vi,hoi_tiec_max,|df1|_TB_%,|df1|_max_%,|df2|_TB_%,|df2|_max_%,IGD_TB\n')
        for r in th:
            fo.write(','.join(('%.4g' % x) if isinstance(x, (float, np.floating)) else str(x) for x in r) + '\n')
    # Spearman hoi tiec ~ IGD theo mat x pp (moi luot o FE cuoi + moi moc)
    keyb = lambda r: (r['mat'], r['pp'])
    tat_ca.sort(key=keyb)
    for k, grp in itertools.groupby(tat_ca, key=keyb):
        g = [x for x in grp if np.isfinite(x['IGD'])]
        rho, p = stats.spearmanr([x['IGD'] for x in g], [x['hoi_tiec'] for x in g])
        rho2, p2 = stats.spearmanr([x['IGD'] for x in g], [x['trung'] for x in g])
        sp.append((*k, len(g), rho, p, rho2, p2))
    with open(os.path.join(OUT, 'ch3_spearman.csv'), 'w', encoding='utf-8') as fo:
        fo.write('mat,pp,n,rho_IGD_hoitiec,p,rho_IGD_trung,p2\n')
        for r in sp:
            fo.write(','.join(('%.4g' % x) if isinstance(x, (float, np.floating)) else str(x) for x in r) + '\n')
    print(open(os.path.join(OUT, 'ch3_tong_hop.csv'), encoding='utf-8').read())
    print(open(os.path.join(OUT, 'ch3_spearman.csv'), encoding='utf-8').read())


if __name__ == '__main__':
    main()
