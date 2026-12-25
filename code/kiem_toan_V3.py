# -*- coding: utf-8 -*-
"""kiem_toan_V3.py - Kiem toan doc lap ban thao V3 (22/12/2026, theo Giao_viec_ra_soat_STCE_V3_v2.md).

Nguyen tac: chi DOC du lieu nguon qua du_lieu.py (bo nap du lieu); moi phuong phap MCDM, Wilson, bootstrap,
Spearman duoc CAI LAI DOC LAP o day (khong goi mcdm.py) roi doi chieu voi so cua V3 va voi mcdm.py.
Dau ra: ../ket_qua/kiem_toan_V3/*.txt|csv. Khong sua du lieu goc, khong ghi de ket qua cu.
"""
import collections
import csv
import glob
import itertools
import json
import os
import sys

import h5py
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import du_lieu as dl  # noqa: E402
import mcdm  # noqa: E402  (chi de doi chieu)

OUT = os.path.join(HERE, '..', 'ket_qua', 'kiem_toan_V3')
os.makedirs(OUT, exist_ok=True)
LOG = []


def p(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    LOG.append(s)


# =============================================================== cai dat doc lap
TOL = 1e-12


def scale_mm(Fm):
    lo, hi = Fm.min(0), Fm.max(0)
    return lo, np.where(hi - lo > 0, hi - lo, 1.0)


def s_topsis_mm(F, w, Fm):
    lo, rg = scale_mm(Fm)
    V = (F - lo) / rg * w
    Vm = (Fm - lo) / rg * w
    vp, vn = Vm.min(0), Vm.max(0)
    dp = np.sqrt(((V - vp) ** 2).sum(1)); dn = np.sqrt(((V - vn) ** 2).sum(1))
    return dn / (dp + dn)


def s_topsis_vec(F, w, Fm):
    den = np.sqrt((Fm ** 2).sum(0))
    V = F / den * w; Vm = Fm / den * w
    vp, vn = Vm.min(0), Vm.max(0)
    dp = np.sqrt(((V - vp) ** 2).sum(1)); dn = np.sqrt(((V - vn) ** 2).sum(1))
    return dn / (dp + dn)


def s_ideal(F, w, Fm):
    lo, rg = scale_mm(Fm)
    R = (F - lo) / rg
    return -np.sqrt(((w * R) ** 2).sum(1))


def s_vikor(F, w, Fm, nu=0.5):
    lo, rg = scale_mm(Fm)
    T = w * (F - lo) / rg; Tm = w * (Fm - lo) / rg
    S, R = T.sum(1), T.max(1); Sm, Rm = Tm.sum(1), Tm.max(1)
    Q = nu * (S - Sm.min()) / max(Sm.max() - Sm.min(), 1e-300) + (1 - nu) * (R - Rm.min()) / max(Rm.max() - Rm.min(), 1e-300)
    return -Q


def s_knee(F, w, Fm):
    lo, rg = scale_mm(Fm)
    R = (F - lo) / rg
    return (1 - R[:, 0] - R[:, 1]) / np.sqrt(2)


SC = {'TOPSIS-mm': s_topsis_mm, 'TOPSIS-vec': s_topsis_vec, 'Ly tuong': s_ideal, 'VIKOR': s_vikor, 'Diem gay': s_knee}


def pick(F, w, pp, Fm=None):
    Fm = F if Fm is None else Fm
    if len(F) == 1:
        return 0
    s = SC[pp](F, np.asarray(w, float), Fm)
    best = np.flatnonzero(s >= s.max() - TOL)
    return int(best[np.argmin(F[best, 0])])


def has(F, f, rtol=1e-5):
    return len(F) > 0 and bool(np.any(np.all(np.isclose(F, f, rtol=rtol), axis=1)))


def same(f, g, rtol=1e-5):
    return bool(np.allclose(f, g, rtol=rtol))


def wilson(k, n, z=1.959963984540054):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n; d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


# =============================================================== nap du lieu
def nap():
    S = dl.ss70_tham_chieu(); W = dl.w100_tham_chieu(); P = dl.p2_tham_chieu()
    rec = []  # dict(mat, alg, FE, luot, cfg, F)
    for L in dl.ss70_luot():
        rec.append(dict(mat='SS70', alg=L['alg'], FE=L['FE'], luot=L['luot'], cfg=L['alg'], F=L['F'], run=('SS70', L['alg'], L['FE'], L['luot'])))
    wl = dl.w100_luot(moc_vong=[1000, 2500, 5000])
    for L in wl:
        for fe, F in list(L['ts'].items()) + [(L['FE'], L['F'])]:
            rec.append(dict(mat='W100', alg=L['alg'], FE=fe, luot=L['luot'], cfg=L['alg'], F=F, run=('W100', L['alg'], L['luot'])))
    for L in dl.p2_luot():
        a = '%s-N%d' % (L['alg'], L['N'])
        rec.append(dict(mat='P2', alg=a, FE=L['FE'], luot=L['luot'], cfg=a, F=L['F'], run=('P2', a, L['luot'])))
    return dict(SS70=S, W100=W, P2=P), rec


def main():
    refs, rec = nap()
    FR = {k: v['F'] for k, v in refs.items()}

    # ------------------------------------------------ (B) so luot / mat / don vi quan sat
    p('=== (B) SO LUOT, SO MAT, DON VI QUAN SAT')
    for m in FR:
        R = [r for r in rec if r['mat'] == m]
        runs = {r['run'] for r in R}
        p('%-5s so mat = %4d | so luot doc lap (run) = %4d | so thuat toan/cau hinh = %s | moc FE = %s | mat rong = %d'
          % (m, len(R), len(runs), sorted({r['cfg'] for r in R}), sorted({r['FE'] for r in R}), sum(len(r['F']) == 0 for r in R)))
    p('TONG mat =', len(rec), '| TONG luot =', len({r['run'] for r in rec}))
    algs = {r['alg'].split('-N')[0] for r in rec}
    p('Thuat toan khac nhau:', len(algs), sorted(algs))
    # W100: luot co giong nhau khong (kiem seed/khoi tao) -- so sanh kho luu tru o moc dau giua cac luot
    fs = sorted(glob.glob(os.path.join(dl.W100_DIR, 'Wharf100DWT_*_FULL_Np50_Maxit*_run*_FINAL.mat')))
    sig = collections.defaultdict(list)
    for fn in fs:
        h = h5py.File(fn, 'r')
        ref0 = h['History/ArchiveX'][()].ravel()[0]
        A0 = h[ref0][()]
        alg = 'E-MOSFOA' if 'EMOSFOA' in fn else 'MOFDA'
        sig[alg].append(hash(np.round(A0, 9).tobytes()))
    for a, s in sig.items():
        p('W100 %s: so kho luu tru vong 1 khac nhau giua %d luot = %d' % (a, len(s), len(set(s))))
    # W100: so luot co mat cuoi giong nhau
    for a in ('E-MOSFOA', 'MOFDA'):
        for fe in (1000, 2500, 5000, 12550):
            Fs = [r['F'] for r in rec if r['mat'] == 'W100' and r['alg'] == a and r['FE'] == fe]
            p('W100 %-8s FE=%5d: so mat khac nhau %d/%d' % (a, fe, len({np.round(F, 6).tobytes() for F in Fs}), len(Fs)))

    # ------------------------------------------------ (F) mat tham chieu
    p('\n=== (F) MAT THAM CHIEU')
    for m, F in FR.items():
        p('%-5s n=%d  f1 %.6g..%.6g  f2 %.6g..%.6g' % (m, len(F), F[:, 0].min(), F[:, 0].max(), F[:, 1].min(), F[:, 1].max()))
        # khong troi noi bo, vec-to phan biet
        nd = len(dl.khong_troi(F)) == len(F)
        p('      khong troi noi bo: %s; vec-to phan biet: %s' % (nd, len(np.unique(np.round(F, 9), axis=0)) == len(F)))
    W = refs['W100']
    p('W100 tong %d, tinh duoc %d, kha thi %d' % (W['n_tong'], W['n_tinh_duoc'], W['n_kha_thi']))
    f = h5py.File(os.path.join(dl.W100_DIR, 'Wharf100DWT_BRUTEFORCE_FINAL.mat'), 'r')
    Fo, Do = f['fit'][()].T, f['diagnostic'][()].T
    ok = (~np.isnan(Do[:, 10])) & (Do[:, 8] <= 1e-9)
    Fc = Fo[ok][dl.khong_troi(Fo[ok])].copy(); Fc[:, 1] *= 1000; Fc = Fc[np.argsort(Fc[:, 0])]
    p('W100 cu: tinh duoc %d, loi %d, kha thi %d, mat %d diem' % ((~np.isnan(Do[:, 10])).sum(), np.isnan(Do[:, 10]).sum(), ok.sum(), len(Fc)))
    new = sum(not has(Fc, z) for z in FR['W100']); gone = sum(not has(FR['W100'], z) for z in Fc)
    p('W100 mat moi so voi cu: them %d, loai %d; diem bien cu %s / moi %s' % (
        new, gone, Fc[[0, -1]].round(4).tolist(), FR['W100'][[0, -1]].round(4).tolist()))
    z = np.load(os.path.join(dl.W100_DIR, 'W100_gop.npz'))
    ds = list(csv.DictReader(open(os.path.join(dl.W100_DIR, 'danh_sach_chay_lai.csv'), encoding='utf-8')))
    idx = np.array([int(r['idx_goc']) for r in ds]); dc = np.array([int(r['doi_chung']) for r in ds])
    p('Danh sach chay lai: %d dong, doi chung %d, chay lai loi %d' % (len(ds), dc.sum(), (dc == 0).sum()))
    # chi so co the la 1-based (MATLAB)
    for base in (0, 1):
        ii = idx - base
        if ii.min() < 0 or ii.max() >= len(Fo):
            continue
        cc = ii[dc == 1]
        ok_c = (~np.isnan(Fo[cc, 0]))
        rel = np.abs(z['F'][cc][ok_c] - Fo[cc][ok_c]) / np.maximum(np.abs(Fo[cc][ok_c]), 1e-300)
        bad = ii[dc == 0]
        p('  (chi so goc %d-based) doi chung: %d co gia tri cu, sai lech tuong doi max = %.2e | 743 PA chay lai: cu loi %d/%d, moi tinh duoc %d'
          % (base, ok_c.sum(), rel.max() if rel.size else np.nan, np.isnan(Do[bad, 10]).sum(), len(bad), (~np.isnan(z['D'][bad, 10])).sum()))

    # ------------------------------------------------ (G3) moi diem F_r bi F_ref troi yeu? F_r khong troi noi bo?
    p('\n=== (G3) KIEM GIA THIET G3 VA "F_r KHONG TROI" TREN MOI MAT')
    for m, Fref in FR.items():
        vio = 0; vmax = 0.0; ndv = 0; npt = 0
        for r in rec:
            if r['mat'] != m or len(r['F']) == 0:
                continue
            F = r['F']; npt += len(F)
            ndv += len(dl.khong_troi(F)) != len(F)
            for zz in F:
                # troi yeu voi dung sai tuong doi 1e-5 (lam tron nhat ky P2)
                okk = np.all(Fref <= zz * (1 + 1e-5) + 1e-12, axis=1)
                if not okk.any():
                    vio += 1
                    gap = np.min(np.max((Fref - zz) / np.abs(zz), axis=1)); vmax = max(vmax, gap)
        p('%-5s diem xet %d | vi pham G3: %d (do vuot tuong doi lon nhat %.2e) | mat co diem bi troi noi bo: %d' % (m, npt, vio, vmax, ndv))
    # Dung sai lam tron P2: diem cua nhat ky co trung chinh xac diem mat tham chieu khong?
    P2F = FR['P2']; dmax = 0.0
    for r in rec:
        if r['mat'] == 'P2':
            for zz in r['F']:
                d = np.abs(P2F - zz) / np.abs(zz); j = np.argmin(d.max(1))
                if d[j].max() < 1e-5:
                    dmax = max(dmax, d[j].max())
    p('P2: sai lech tuong doi lon nhat giua diem nhat ky va diem mat tham chieu "trung" = %.2e' % dmax)

    # ------------------------------------------------ (A) Menh de 1 tren du lieu
    p('\n=== (A) MENH DE 1 TREN DU LIEU (cai dat doc lap)')
    W1 = [0.1, 0.3, 0.5, 0.7, 0.9]
    rows_md = []
    for pp in ['TOPSIS-mm', 'Ly tuong', 'Diem gay', 'VIKOR', 'TOPSIS-vec']:
        tot = ok_ = 0; distinct = set(); detail = []
        for m, Fref in FR.items():
            a, b = Fref[np.argmin(Fref[:, 0])], Fref[np.argmin(Fref[:, 1])]
            ws = [0.5] if pp == 'Diem gay' else W1
            for w1 in ws:
                w = np.array([w1, 1 - w1]); kref = pick(Fref, w, pp); xr = Fref[kref]
                n = k = 0
                for r in rec:
                    if r['mat'] != m:
                        continue
                    F = r['F']
                    if has(F, a) and has(F, b) and has(F, xr):
                        n += 1; c = same(F[pick(F, w, pp)], xr); k += c
                        distinct.add((m, w1, np.round(F, 6).tobytes()))
                detail.append((m, w1, kref + 1, n, k))
                rows_md.append((pp, m, w1, kref + 1, n, k))
                tot += n; ok_ += k
        p('%-10s du dieu kien %5d  chon dung %5d  (so cap (mat, w, F_r) KHAC NHAU: %d)' % (pp, tot, ok_, len(distinct)))
        for d in detail:
            p('      %-5s w1=%.1f x_ref*=PA%-3d  n=%4d dung=%4d' % d)
    # doi chieu voi mcdm.py
    p('Doi chieu lua chon voi mcdm.py tren moi mat, 5 muc w:')
    lech = 0; tong = 0
    for r in rec:
        F = r['F']
        if len(F) == 0:
            continue
        for pp in ['TOPSIS-mm', 'Ly tuong', 'VIKOR', 'TOPSIS-vec']:
            for w1 in W1:
                tong += 1
                lech += pick(F, [w1, 1 - w1], pp) != mcdm.chon(F, [w1, 1 - w1], pp)
        tong += 1; lech += pick(F, [.5, .5], 'Diem gay') != mcdm.chon(F, None, 'Diem gay')
    p('   lech %d / %d lua chon' % (lech, tong))
    # hoa diem tren F_ref
    for m, Fref in FR.items():
        for pp in SC:
            for w1 in np.round(np.arange(0.001, 1.0, 0.001), 3):
                s = SC[pp](Fref, np.array([w1, 1 - w1]), Fref)
                srt = np.sort(s)[::-1]
                if srt[0] - srt[1] <= TOL:
                    p('   HOA DIEM tren %s %s w1=%.3f' % (m, pp, w1))
    p('   (khong in dong nao o tren = khong co hoa diem tren F_ref trong luoi w1 0,001..0,999)')

    # ------------------------------------------------ (C) Bang 4
    p('\n=== (C1) BANG 4 (TOPSIS-mm, w = 0,5)')
    w = np.array([.5, .5]); rows = []
    for r in rec:
        Fref = FR[r['mat']]; F = r['F']
        a, b = Fref[np.argmin(Fref[:, 0])], Fref[np.argmin(Fref[:, 1])]
        xr = Fref[pick(Fref, w, 'TOPSIS-mm')]
        cd = has(F, xr); bien = has(F, a) and has(F, b); hasA = has(F, a); hasB = has(F, b)
        tr = len(F) > 0 and same(F[pick(F, w, 'TOPSIS-mm')], xr)
        rows.append(dict(r, cd=cd, bien=bien, hasA=hasA, hasB=hasB, tr=tr))
    for m in FR:
        R = [x for x in rows if x['mat'] == m]
        cells = []
        for cd, bi in ((True, True), (True, False), (False, True), (False, False)):
            g = [x for x in R if x['cd'] == cd and x['bien'] == bi]
            cells.append('%d/%d' % (sum(x['tr'] for x in g), len(g)))
        p('%-5s (%d) %s' % (m, len(R), ' | '.join(cells)))

    # ------------------------------------------------ (C2) Bang 5 + so trong van ban
    p('\n=== (C2) BANG 5 va cac so trong muc 4.2-4.3 (TOPSIS-mm, w = 0,5)')
    G = np.linspace(0.1, 0.9, 9)

    def chi_tiet(r):
        Fref = FR[r['mat']]; F = r['F']
        xr = Fref[pick(Fref, w, 'TOPSIS-mm')]
        if len(F) == 0:
            return dict(tr=False, cd=False, src='thieu_diem', df1=np.nan, df2=np.nan, dC=np.nan, hbar=0.0)
        k = pick(F, w, 'TOPSIS-mm'); x = F[k]
        kfix = pick(F, w, 'TOPSIS-mm', Fm=Fref); xfix = F[kfix]
        tr = same(x, xr)
        src = '' if tr else ('thieu_diem' if not same(xfix, xr) else 'chuan_hoa')
        s = s_topsis_mm(np.vstack([xr, x]), w, Fref)
        hb = np.mean([same(F[pick(F, [g, 1 - g], 'TOPSIS-mm')], Fref[pick(Fref, [g, 1 - g], 'TOPSIS-mm')]) for g in G])
        return dict(tr=tr, cd=has(F, xr), src=src, df1=100 * (x[0] - xr[0]) / xr[0], df2=100 * (x[1] - xr[1]) / xr[1],
                    dC=s[0] - s[1], hbar=hb)

    for r in rows:
        r.update({('c_' + k): v for k, v in chi_tiet(r).items()})
    fmax = {'SS70': 4000, 'W100': 12550, 'P2': 1000}
    out5 = csv.writer(open(os.path.join(OUT, 'bang5_tai_lap.csv'), 'w', newline='', encoding='utf-8'))
    out5.writerow(['mat', 'cfg', 'FE', 'n', 'k_dung', 'H%', 'lo', 'hi', 'Hbar%', 'A%', 'H|A', 'thieu_diem%', 'chuan_hoa%',
                   '|df1|TB', '|df1|max', '|df2|TB', '|df2|max', 'du_bien%', 'dC_min', 'dC_max'])
    for m in FR:
        for c in sorted({x['cfg'] for x in rows if x['mat'] == m}):
            for fe in sorted({x['FE'] for x in rows if x['mat'] == m}):
                g = [x for x in rows if x['mat'] == m and x['cfg'] == c and x['FE'] == fe]
                n = len(g); k = sum(x['c_tr'] for x in g); na = sum(x['c_cd'] for x in g); ka = sum(x['c_tr'] for x in g if x['c_cd'])
                lo, hi = wilson(k, n)
                d1 = np.abs([x['c_df1'] for x in g]); d2 = np.abs([x['c_df2'] for x in g]); dC = np.array([x['c_dC'] for x in g])
                row = [m, c, fe, n, k, 100 * k / n, lo, hi, 100 * np.mean([x['c_hbar'] for x in g]), 100 * na / n, '%d/%d' % (ka, na),
                       100 * np.mean([x['c_src'] == 'thieu_diem' for x in g]), 100 * np.mean([x['c_src'] == 'chuan_hoa' for x in g]),
                       np.nanmean(d1), np.nanmax(d1), np.nanmean(d2), np.nanmax(d2), 100 * np.mean([x['bien'] for x in g]),
                       np.nanmin(dC), np.nanmax(dC)]
                out5.writerow([('%.4g' % v) if isinstance(v, float) else v for v in row])
                if fe == fmax[m]:
                    p('%-5s %-14s n=%2d H=%5.1f [%4.1f-%5.1f] Hbar=%5.1f A=%5.1f H|A=%-6s thieu/chuan=%4.1f/%4.1f |df1| TB/max=%.2f/%.2f du_bien=%5.1f'
                      % (m, c, n, row[5], lo, hi, row[8], row[9], row[10], row[11], row[12], row[13], row[14], row[17]))
    # cac so trong van ban
    def sel(m, c, fe):
        return [x for x in rows if x['mat'] == m and x['cfg'] == c and x['FE'] == fe]
    p('W100 MOFDA H theo moc:', [round(100 * np.mean([x['c_tr'] for x in sel('W100', 'MOFDA', fe)]), 1) for fe in (1000, 2500, 5000, 12550)])
    p('W100 E-MOSFOA H theo moc:', [round(100 * np.mean([x['c_tr'] for x in sel('W100', 'E-MOSFOA', fe)]), 1) for fe in (1000, 2500, 5000, 12550)])
    p('W100 MOFDA FE1000 |df1| max = %.2f %%' % np.nanmax(np.abs([x['c_df1'] for x in sel('W100', 'MOFDA', 1000)])))
    for fe in (500, 1000, 2000, 4000):
        g = sel('SS70', 'NSGA-II', fe)
        p('SS70 NSGA-II FE=%4d: A=%d/30 H=%d/30 du_bien=%d/30 | (du bien & dung)=%d | chi co a=%d chi co b=%d'
          % (fe, sum(x['c_cd'] for x in g), sum(x['c_tr'] for x in g), sum(x['bien'] for x in g),
             sum(x['bien'] and x['c_tr'] for x in g), sum(x['hasA'] and not x['hasB'] for x in g), sum(x['hasB'] and not x['hasA'] for x in g)))
    g = [x for x in rows if x['mat'] == 'SS70' and x['cfg'] == 'NSGA-II' and not x['c_tr'] and x['c_cd']]
    p('SS70 NSGA-II chon sai khi co PA dung (moi moc): |df1| max %.2f %%, |df2| max %.2f %%' % (
        np.max(np.abs([x['c_df1'] for x in g])), np.max(np.abs([x['c_df2'] for x in g]))))
    g = [x for x in rows if x['mat'] == 'SS70' and x['FE'] == 4000 and x['c_src'] == 'chuan_hoa']
    p('SS70 FE4000 sai do chuan hoa: |df1| max %.2f %%, |df2| max %.2f %%' % (
        np.max(np.abs([x['c_df1'] for x in g])), np.max(np.abs([x['c_df2'] for x in g]))))
    # P2: H|A = 100 % o bao nhieu cau hinh
    n100 = 0
    for c in sorted({x['cfg'] for x in rows if x['mat'] == 'P2'}):
        g = sel('P2', c, 1000); na = sum(x['c_cd'] for x in g); ka = sum(x['c_tr'] for x in g if x['c_cd'])
        n100 += (na == ka)
    p('P2 FE1000: so cau hinh co H|A = 100 %%: %d/8' % n100)
    dC = np.array([x['c_dC'] for x in rows if np.isfinite(x['c_dC'])])
    p('Hoi tiec dC (TOPSIS-mm, w=0,5) tren moi mat: min %.3e, max %.4f, so gia tri am (< -1e-9): %d' % (dC.min(), dC.max(), (dC < -1e-9).sum()))
    # Cac phuong phap min-max khac chenh "khong qua 10 diem %" so voi TOPSIS-mm (H tai moc lon nhat)
    dmax = 0; where = None
    for pp in ['VIKOR', 'Ly tuong', 'Diem gay']:
        for m in FR:
            Fref = FR[m]; xr_p = Fref[pick(Fref, w, pp)]; xr_t = Fref[pick(Fref, w, 'TOPSIS-mm')]
            for c in sorted({x['cfg'] for x in rows if x['mat'] == m}):
                g = sel(m, c, fmax[m])
                hp = 100 * np.mean([len(x['F']) > 0 and same(x['F'][pick(x['F'], w, pp)], xr_p) for x in g])
                ht = 100 * np.mean([x['c_tr'] for x in g])
                if abs(hp - ht) > dmax:
                    dmax = abs(hp - ht); where = (pp, m, c, ht, hp)
    p('Chenh lech H lon nhat giua phuong phap min-max khac va TOPSIS-mm tai moc lon nhat: %.1f diem %% tai %s' % (dmax, where))
    # Chenh lech tren moi moc
    dmax2 = 0; where2 = None
    for pp in ['VIKOR', 'Ly tuong', 'Diem gay']:
        for m in FR:
            Fref = FR[m]; xr_p = Fref[pick(Fref, w, pp)]
            for c in sorted({x['cfg'] for x in rows if x['mat'] == m}):
                for fe in sorted({x['FE'] for x in rows if x['mat'] == m}):
                    g = sel(m, c, fe)
                    hp = 100 * np.mean([len(x['F']) > 0 and same(x['F'][pick(x['F'], w, pp)], xr_p) for x in g])
                    ht = 100 * np.mean([x['c_tr'] for x in g])
                    if abs(hp - ht) > dmax2:
                        dmax2 = abs(hp - ht); where2 = (pp, m, c, fe, ht, hp)
    p('   ... tren moi moc: %.1f diem %% tai %s' % (dmax2, where2))

    # ------------------------------------------------ (E) Spearman theo moc + bootstrap theo luot
    p('\n=== (E) SPEARMAN IGD ~ dC THEO MOC, BOOTSTRAP THEO LUOT (2.000 lan)')

    def igd(Fr, Fref):
        lo, rg = scale_mm(Fref)
        A = (Fref - lo) / rg; B = (Fr - lo) / rg
        return float(np.sqrt(((A[:, None] - B[None]) ** 2).sum(2)).min(1).mean())
    rng = np.random.default_rng(20261222)
    for m in FR:
        for fe in sorted({x['FE'] for x in rows if x['mat'] == m}):
            g = [x for x in rows if x['mat'] == m and x['FE'] == fe and len(x['F']) > 0]
            xg = np.array([igd(x['F'], FR[m]) for x in g]); y = np.array([x['c_dC'] for x in g])
            y = np.where(np.abs(y) < 1e-5, 0.0, y)
            nruns = len({x['run'] for x in g})
            if np.ptp(y) == 0:
                p('%-5s FE=%5d n=%3d (luot doc lap %3d) rho = khong xac dinh (moi dC = 0)' % (m, fe, len(g), nruns)); continue
            rho = stats.spearmanr(xg, y).statistic
            bs = []
            for _ in range(2000):
                i = rng.integers(0, len(g), len(g))
                if np.ptp(y[i]) > 0 and np.ptp(xg[i]) > 0:
                    bs.append(stats.spearmanr(xg[i], y[i]).statistic)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            p('%-5s FE=%5d n=%3d (luot doc lap %3d) rho=%.2f [%.2f; %.2f]  dC=0: %.0f %%' % (m, fe, len(g), nruns, rho, lo, hi, 100 * np.mean(y == 0)))

    # ------------------------------------------------ (D) muc 3: lua chon, trong so, Bang 3
    p('\n=== (D) MUC 3 - LUA CHON TREN MAT THAM CHIEU, TRONG SO, BANG 3')
    for m, F in FR.items():
        ks = {pp: pick(F, w, pp) + 1 for pp in SC}
        p('%-5s w=0,5: %s  | PA (TOPSIS-mm) = %s' % (m, ks, F[ks['TOPSIS-mm'] - 1].round(3).tolist()))
        rg = (F.max(0) - F.min(0)) / F.min(0)
        p('      pham vi tuong doi f1 %.1f %%, f2 %.1f %%; ty so %.2f' % (100 * rg[0], 100 * rg[1], rg[0] / rg[1]))
        # entropy tren loi ich min-max
        lo_, rg_ = scale_mm(F); B = 1 - (F - lo_) / rg_; P = B / B.sum(0)
        E = -np.where(P > 0, P * np.log(np.where(P > 0, P, 1)), 0).sum(0) / np.log(len(F)); we = (1 - E) / (1 - E).sum()
        Z = (F - lo_) / rg_; sd = Z.std(0, ddof=1); rho = np.corrcoef(Z.T)[0, 1]
        C = sd * (1 - np.corrcoef(Z.T)).sum(1); wc = C / C.sum()
        p('      entropy(loi ich mm) %.3f/%.3f | CRITIC %.3f/%.3f (ddof=1) | Pearson %.2f | mcdm.w_entropy (sau sua 22/12) %.3f/%.3f'
          % (*we, *wc, rho, *mcdm.w_entropy(F)))
        Zs = Z.std(0, ddof=0); C0 = Zs * (1 - np.corrcoef(Z.T)).sum(1)
        p('      CRITIC voi ddof=0: %.3f/%.3f' % tuple(C0 / C0.sum()))
        for nm, ww in (('entropy', we), ('CRITIC', wc)):
            p('      %s -> %s' % (nm, {pp: pick(F, ww, pp) + 1 for pp in ['TOPSIS-mm', 'VIKOR', 'Ly tuong', 'TOPSIS-vec']}))
    # Bang 3: Monte Carlo voi cung seed/thu tu ch2_on_dinh.py
    RNG = np.random.default_rng(20261217)
    W1mc = RNG.random(10000)
    g = np.round(np.arange(0, 1.0001, 0.001), 3)
    for m, F in FR.items():
        n = len(F)
        C = {}
        for pp in ['TOPSIS-vec', 'TOPSIS-mm', 'VIKOR', 'Ly tuong']:
            C[pp] = np.array([pick(F, [a, 1 - a], pp) for a in W1mc])
        for pp in ['TOPSIS-mm', 'VIKOR', 'Ly tuong']:
            cnt = np.bincount(C[pp], minlength=n) / 10000; k0 = pick(F, w, pp)
            s = np.array([pick(F, [a, 1 - a], pp) for a in g])
            lo = 500
            while lo > 0 and s[lo - 1] == k0:
                lo -= 1
            hi = 500
            while hi < len(g) - 1 and s[hi + 1] == k0:
                hi += 1
            # khoang roi rac: co w1 nao NGOAI khoang lien tuc ma van chon k0?
            ngoai = int(np.sum((s == k0) & ((np.arange(len(g)) < lo) | (np.arange(len(g)) > hi))))
            p('%-5s %-9s so PA P>5%%: %2d | P(PA chon) %.2f | khoang %.3f-%.3f (rong %.3f) | so diem luoi ngoai khoang van chon PA: %d'
              % (m, pp, (cnt > 0.05).sum(), cnt[k0], g[lo], g[hi], g[hi] - g[lo], ngoai))
        for a_, b_ in (('TOPSIS-mm', 'VIKOR'), ('TOPSIS-mm', 'Ly tuong')):
            p('      dong thuan %s-%s: %.0f %%' % (a_, b_, 100 * np.mean(C[a_] == C[b_])))
    # dao hang: doc lai ch2_dao_hang.csv (cung RNG tuan tu) -> mau so cua "them 1 PA bi troi"
    p('ch2_dao_hang.csv (mau so phep them PA bi troi):')
    for r in csv.DictReader(open(os.path.join(HERE, '..', 'ket_qua', 'ch2_dao_hang.csv'), encoding='utf-8')):
        p('   %-5s %-10s bo: %s/%s | them: %s/%s = %s' % (r['mat'], r['phuong_phap'], r['so_lan_doi'], r['so_lan_bo'],
                                                       r['so_lan_doi_them'], r['so_lan_them_troi'], r['ti_le_them']))
    # Bo 1 PA: kiem doc lap
    for m, F in FR.items():
        for pp in ['TOPSIS-mm', 'VIKOR', 'Ly tuong']:
            k0 = pick(F, w, pp); doi = []
            for j in range(len(F)):
                if j == k0:
                    continue
                Gm = np.delete(F, j, 0)
                if not same(Gm[pick(Gm, w, pp)], F[k0]):
                    doi.append(j + 1)
            p('   bo 1 PA %-5s %-9s doi lua chon khi bo PA %s (n=%d)' % (m, pp, doi, len(F)))

    # ------------------------------------------------ (W100) thu nghiem tu nhien 58 -> 75
    p('\n=== THU NGHIEM TU NHIEN W100 (mat 58 cu la F_r)')
    Wr = np.random.default_rng(1).uniform(0, 1, 10000)
    Wn = FR['W100']
    for pp in ['TOPSIS-mm', 'VIKOR', 'Ly tuong', 'TOPSIS-vec']:
        sm = cnd = cok = 0
        for a in Wr:
            ww = [a, 1 - a]; xs = Wn[pick(Wn, ww, pp)]; xr_ = Fc[pick(Fc, ww, pp)]
            s_ = same(xs, xr_); sm += s_
            if has(Fc, xs):
                cnd += 1; cok += s_
        p('%-10s giu nguyen %.1f %% ; khi chua x*: %d/%d' % (pp, sm / 100, cok, cnd))
    p('Diem gay: %s' % same(Wn[pick(Wn, w, 'Diem gay')], Fc[pick(Fc, w, 'Diem gay')]))

    open(os.path.join(OUT, 'log_kiem_toan_V3.txt'), 'w', encoding='utf-8').write('\n'.join(LOG))
    with open(os.path.join(OUT, 'menh_de_1_mau_so.csv'), 'w', newline='', encoding='utf-8') as fo:
        cw = csv.writer(fo); cw.writerow(['phuong_phap', 'mat', 'w1', 'x_ref*_PA', 'n_du_dieu_kien', 'n_chon_dung'])
        cw.writerows(rows_md)


if __name__ == '__main__':
    main()
