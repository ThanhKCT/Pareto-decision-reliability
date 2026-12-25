# -*- coding: utf-8 -*-
"""kiem_V5_so_lieu.py - Doi chieu tung con so cua Bang 1, Bang 2, Bang 3 (ban V5; = Bang 3, 4, 5 cua V4) va cac ket qua thong ke trong ban thao V5
voi gia tri TINH LAI tu du lieu nguon (23/12/2026, vong sua V5).

- Du lieu: doc qua du_lieu.py (tep goc cua [24], [25], [27]); khong sua du lieu.
- Phuong phap MCDM, Wilson, Spearman, bootstrap: cai dat doc lap trong kiem_toan_V3.py (khong goi mcdm.py).
- Moi con so trong ban thao duoc ghi lai NGUYEN VAN (chuoi, dau cham thap phan) trong cac bang CLAIM duoi day;
  KHOP neu |gia tri tinh lai - so trong bai| <= nua don vi cua chu so cuoi cung duoc viet.
- Them: doi chieu Bang 3 (V5) voi tep ket qua cua quy trinh goc (ket_qua/ch3_tong_hop.csv, tinh bang mcdm.py).
Dau ra: ../ket_qua/kiem_V5/doi_chieu_so_lieu.csv, log_kiem_V5_so_lieu.txt
"""
import csv
import os
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kiem_toan_V3 as kt  # noqa: E402

OUT = os.path.join(HERE, '..', 'ket_qua', 'kiem_V5')
os.makedirs(OUT, exist_ok=True)
LOG, ROWS = [], []


def p(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    LOG.append(s)


def khop(muc, claim, val):
    """claim: chuoi so nhu trong bai (dau cham); val: so tinh lai."""
    if isinstance(claim, str) and '/' in claim:
        ok = claim == val
        ROWS.append([muc, claim, val, 'KHOP' if ok else 'LECH'])
        return ok
    c = str(claim)
    d = len(c.split('.')[1]) if '.' in c else 0
    ok = val is not None and np.isfinite(val) and abs(val - float(c)) <= 0.5 * 10 ** (-d) + 1e-9
    ROWS.append([muc, c, ('%.6g' % val) if val is not None else 'NA', 'KHOP' if ok else 'LECH'])
    return ok


# ----------------------------------------------------------------------------- so trong ban thao V5 (bien T3/T4/T5 giu ten theo so bang cu V4)
T4 = {'SS70': ['182/182', '41/206', '0/6', '0/206'],
      'W100': ['140/140', '61/61', '0/2', '0/37'],
      'P2': ['185/185', '156/171', '0/32', '0/252']}
# H, lo, hi, Hbar, A, H|A, thieu, chuan, |df1|TB, |df1|max
T5 = {('SS70', 'E-MOSFOA'): ('100', '88.6', '100', '100', '100', '30/30', '0', '0', '0', '0'),
      ('SS70', 'E-MOSFOA-DE'): ('96.7', '83.3', '99.4', '99.3', '100', '29/30', '0', '3.3', '0.03', '1.05'),
      ('SS70', 'B-MOSFOA'): ('73.3', '55.6', '85.8', '93.0', '100', '22/30', '0', '26.7', '0.28', '1.05'),
      ('SS70', 'NSGA-II'): ('33.3', '19.2', '51.2', '85.2', '100', '10/30', '0', '66.7', '0.70', '1.05'),
      ('SS70', 'RS'): ('13.3', '5.3', '29.7', '10.7', '13.3', '4/4', '86.7', '0', '2.81', '8.75'),
      ('W100', 'E-MOSFOA'): ('100', '88.6', '100', '100', '100', '30/30', '0', '0', '0', '0'),
      ('W100', 'MOFDA'): ('100', '88.6', '100', '96.3', '100', '30/30', '0', '0', '0', '0'),
      ('P2', 'B-MOSFOA-N10'): ('80', '58.4', '91.9', '57.8', '85', '16/17', '15', '5', '1.49', '11.9'),
      ('P2', 'E-MOSFOA-N10'): ('100', '83.9', '100', '81.1', '100', '20/20', '0', '0', '0', '0'),
      ('P2', 'NSGA-II-N10'): ('65', '43.3', '81.9', '57.2', '65', '13/13', '35', '0', '3.01', '28.5'),
      ('P2', 'GDE3-N10'): ('60', '38.7', '78.1', '53.3', '60', '12/12', '40', '0', '3.14', '21.6'),
      ('P2', 'B-MOSFOA-N20'): ('80', '58.4', '91.9', '47.8', '80', '16/16', '20', '0', '0.86', '5.96'),
      ('P2', 'E-MOSFOA-N20'): ('100', '83.9', '100', '61.7', '100', '20/20', '0', '0', '0', '0'),
      ('P2', 'NSGA-II-N20'): ('95', '76.4', '99.1', '78.9', '95', '19/19', '5', '0', '0.30', '5.96'),
      ('P2', 'GDE3-N20'): ('75', '53.1', '88.8', '79.4', '75', '15/15', '25', '0', '1.67', '17.6')}
TEN5 = ['H', 'KTC duoi', 'KTC tren', 'Hbar', 'A', 'H|A', 'thieu diem', 'chuan hoa', '|df1| TB', '|df1| max']
# Bang 3: so PA P>5%, P(PA chon), khoang duoi, khoang tren, bo 1 PA, them 1 PA bi troi (%)
T3 = {('SS70', 'TOPSIS-mm'): ('5', '0.08', '0.430', '0.513', '1/16', '26.9'),
      ('SS70', 'VIKOR'): ('5', '0.10', '0.403', '0.508', '1/16', '34.7'),
      ('SS70', 'Ly tuong'): ('7', '0.11', '0.399', '0.514', '1/16', '30.3'),
      ('W100', 'TOPSIS-mm'): ('6', '0.26', '0.451', '0.703', '0/74', '7.8'),
      ('W100', 'VIKOR'): ('5', '0.34', '0.428', '0.771', '0/74', '18.7'),
      ('W100', 'Ly tuong'): ('4', '0.30', '0.446', '0.742', '0/74', '14.9'),
      ('P2', 'TOPSIS-mm'): ('11', '0.12', '0.483', '0.602', '1/33', '24.6'),
      ('P2', 'VIKOR'): ('9', '0.13', '0.488', '0.619', '1/33', '28.4'),
      ('P2', 'Ly tuong'): ('11', '0.14', '0.481', '0.623', '1/33', '24.7')}
FMAX = {'SS70': 4000, 'W100': 12550, 'P2': 1000}
W = np.array([.5, .5])
G9 = np.linspace(0.1, 0.9, 9)


def main():
    refs, rec = kt.nap()
    FR = {k: v['F'] for k, v in refs.items()}
    pick, has, same = kt.pick, kt.has, kt.same

    # ---------------------------------------------------------------- chi tiet tung mat (TOPSIS-mm, w = 0,5)
    for r in rec:
        Fref = FR[r['mat']]; F = r['F']
        a, b = Fref[np.argmin(Fref[:, 0])], Fref[np.argmin(Fref[:, 1])]
        xr = Fref[pick(Fref, W, 'TOPSIS-mm')]
        r['cd'] = has(F, xr); r['bien'] = has(F, a) and has(F, b)
        if len(F) == 0:
            r.update(tr=False, src='thieu_diem', df1=np.nan, df2=np.nan, dC=np.nan, hbar=0.0, xfix_ok=False); continue
        x = F[pick(F, W, 'TOPSIS-mm')]; xfix = F[pick(F, W, 'TOPSIS-mm', Fm=Fref)]
        r['tr'] = same(x, xr); r['xfix_ok'] = same(xfix, xr)
        r['src'] = '' if r['tr'] else ('thieu_diem' if not r['xfix_ok'] else 'chuan_hoa')
        s = kt.s_topsis_mm(np.vstack([xr, x]), W, Fref)
        r['dC'] = s[0] - s[1]
        r['df1'] = 100 * (x[0] - xr[0]) / xr[0]; r['df2'] = 100 * (x[1] - xr[1]) / xr[1]
        r['hbar'] = np.mean([same(F[pick(F, [g, 1 - g], 'TOPSIS-mm')], Fref[pick(Fref, [g, 1 - g], 'TOPSIS-mm')]) for g in G9])

    def sel(m, c=None, fe=None):
        return [x for x in rec if x['mat'] == m and (c is None or x['cfg'] == c) and (fe is None or x['FE'] == fe)]

    # ---------------------------------------------------------------- Bang 2 (V5)
    p('=== BANG 2')
    for m, cl in T4.items():
        R = sel(m)
        khop('Bang 2 %s so mat' % m, {'SS70': '600', 'W100': '240', 'P2': '640'}[m], len(R))
        for j, (cd, bi) in enumerate(((True, True), (True, False), (False, True), (False, False))):
            g = [x for x in R if x['cd'] == cd and x['bien'] == bi]
            v = '%d/%d' % (sum(x['tr'] for x in g), len(g))
            khop('Bang 2 %s cot %d' % (m, j + 1), cl[j], v)
            p('%-5s cot %d: bai %-8s tinh lai %-8s' % (m, j + 1, cl[j], v))
    khop('Muc 4.1: du hai dieu kien', '507/507', '%d/%d' % (
        sum(x['tr'] for x in rec if x['cd'] and x['bien']), sum(x['cd'] and x['bien'] for x in rec)))

    # ---------------------------------------------------------------- Bang 3 (V5)
    p('\n=== BANG 3 (moc lon nhat)')
    goc = {}
    for rr in csv.DictReader(open(os.path.join(HERE, '..', 'ket_qua', 'ch3_tong_hop.csv'), encoding='utf-8')):
        if rr['pp'] == 'TOPSIS-mm':
            goc[(rr['mat'], rr['alg'], int(rr['FE']))] = rr
    for (m, c), cl in T5.items():
        g = sel(m, c, FMAX[m]); n = len(g)
        k = sum(x['tr'] for x in g); na = sum(x['cd'] for x in g); ka = sum(x['tr'] for x in g if x['cd'])
        lo, hi = kt.wilson(k, n)
        d1 = np.abs([x['df1'] for x in g])
        val = [100 * k / n, lo, hi, 100 * np.mean([x['hbar'] for x in g]), 100 * na / n, '%d/%d' % (ka, na),
               100 * np.mean([x['src'] == 'thieu_diem' for x in g]), 100 * np.mean([x['src'] == 'chuan_hoa' for x in g]),
               float(np.nanmean(d1)), float(np.nanmax(d1))]
        bad = [TEN5[i] for i in range(10) if not khop('Bang 3 %s %s %s' % (m, c, TEN5[i]), cl[i], val[i])]
        # doi chieu voi quy trinh goc (mcdm.py)
        q = goc.get((m, c, FMAX[m]))
        lech_goc = []
        if q is not None:
            for nm, v_goc, v_new in (('H', float(q['trung_%']), val[0]), ('Hbar', float(q['trung_luoiw_%']), val[3]),
                                     ('A', float(q['co_PA_dung_%']), val[4]), ('thieu', float(q['sai_thieu_diem_%']), val[6]),
                                     ('chuan', float(q['sai_chuan_hoa_%']), val[7]), ('|df1|TB', float(q['|df1|_TB_%']), val[8]),
                                     ('|df1|max', float(q['|df1|_max_%']), val[9])):
                if abs(v_goc - v_new) > 0.01 + 1e-3 * abs(v_new):
                    lech_goc.append((nm, v_goc, v_new))
        p('%-5s %-13s n=%2d  %s | lech voi bai: %s | lech voi ch3_tong_hop.csv: %s'
          % (m, c, n, ' '.join(str(round(v, 2)) if not isinstance(v, str) else v for v in val), bad or 'khong',
             lech_goc or ('khong' if q else 'KHONG TIM THAY')))

    # ---------------------------------------------------------------- so trong muc 4.2-4.3
    p('\n=== SO TRONG VAN BAN MUC 4.2-4.4')
    mof = [100 * np.mean([x['tr'] for x in sel('W100', 'MOFDA', fe)]) for fe in (1000, 2500, 5000, 12550)]
    for cl, v in zip(('13', '63', '93', '100'), mof):
        khop('4.2 MOFDA H theo moc', cl, v)
    khop('4.2 E-MOSFOA W100 H moc 1000', '100', 100 * np.mean([x['tr'] for x in sel('W100', 'E-MOSFOA', 1000)]))
    p('MOFDA H theo moc:', np.round(mof, 1).tolist())
    # sai lech do khong co PA dung: SS70 RS, P2 NSGA-II, W100 MOFDA 1000
    khop('4.3 W100 MOFDA moc 1000 |df1| max (%)', '24.3', np.nanmax(np.abs([x['df1'] for x in sel('W100', 'MOFDA', 1000)])))
    # SS70 NSGA-II
    for fe in (1000, 2000, 4000):
        khop('4.3 SS70 NSGA-II A moc %d' % fe, '30/30', '%d/30' % sum(x['cd'] for x in sel('SS70', 'NSGA-II', fe)))
    hN = [100 * np.mean([x['tr'] for x in sel('SS70', 'NSGA-II', fe)]) for fe in (2000, 4000)]
    khop('4.3 NSGA-II H moc 2000 (13)', '13', hN[0]); khop('4.3 NSGA-II H moc 4000 (33)', '33', hN[1])
    g = sel('SS70', 'NSGA-II', 4000)
    khop('4.3 NSGA-II moc 4000: so luot du 2 diem bien', '10/30', '%d/30' % sum(x['bien'] for x in g))
    khop('4.3 NSGA-II moc 4000: luot du bien = luot chon dung', '10/10',
         '%d/%d' % (sum(x['bien'] and x['tr'] for x in g), max(sum(x['bien'] for x in g), sum(x['tr'] for x in g))))
    gs = [x for x in sel('SS70', fe=4000) if x['src'] == 'chuan_hoa']
    khop('4.3 SS70 moc 4000 sai do chuan hoa |df1| max', '1.05', np.max(np.abs([x['df1'] for x in gs])))
    khop('4.3 SS70 moc 4000 sai do chuan hoa |df2| max', '0.29', np.max(np.abs([x['df2'] for x in gs])))
    for c, cl in (('NSGA-II', '20'), ('B-MOSFOA', '8'), ('E-MOSFOA-DE', '1')):
        g = sel('SS70', c, 4000)
        khop('4.2 SS70 %s so luot chon sai du A=100%%' % c, cl, sum((not x['tr']) and x['cd'] for x in g))
    n100 = sum(all(x['tr'] for x in sel('P2', c, 1000) if x['cd']) for c in sorted({x['cfg'] for x in sel('P2')}))
    khop('4.2 P2 so cau hinh co H|A = 100%', '7', n100)
    # thieu diem = 100 - A o MOI o (moi cau hinh, moi moc)?
    sai_dd = 0; tong_o = 0; ca_co_x_nhung_fix_sai = 0
    for m in FR:
        for c in sorted({x['cfg'] for x in sel(m)}):
            for fe in sorted({x['FE'] for x in sel(m)}):
                gg = sel(m, c, fe); tong_o += 1
                if abs(np.mean([x['src'] == 'thieu_diem' for x in gg]) - (1 - np.mean([x['cd'] for x in gg]))) > 1e-12:
                    sai_dd += 1
    ca_co_x_nhung_fix_sai = sum(1 for x in rec if x['cd'] and not x['xfix_ok'])
    p('"thieu diem = 100 - A": dung o %d/%d o (cau hinh x moc); so mat co x* nhung x_fix != x*: %d'
      % (tong_o - sai_dd, tong_o, ca_co_x_nhung_fix_sai))
    khop('Ghi chu Bang 3: "thieu diem" = 100 - A (so o sai)', '0', sai_dd)
    # Cac phuong phap min-max khac chenh khong qua 10 diem % (moc lon nhat)
    dmax = 0
    for pp in ['VIKOR', 'Ly tuong', 'Diem gay']:
        for m in FR:
            Fref = FR[m]; xr_p = Fref[pick(Fref, W, pp)]
            for c in sorted({x['cfg'] for x in sel(m)}):
                gg = sel(m, c, FMAX[m])
                hp = 100 * np.mean([len(x['F']) > 0 and same(x['F'][pick(x['F'], W, pp)], xr_p) for x in gg])
                ht = 100 * np.mean([x['tr'] for x in gg])
                dmax = max(dmax, abs(hp - ht))
    p('Chenh lech H lon nhat (VIKOR/ly tuong/diem gay so voi TOPSIS-mm, moc lon nhat): %.1f diem %%' % dmax)
    ROWS.append(['4.2 phuong phap min-max khac chenh <= 5 diem % (moc lon nhat)', '<= 5', '%.1f' % dmax, 'KHOP' if dmax <= 5 + 1e-9 else 'LECH'])
    # Hoi tiec
    dC = np.array([x['dC'] for x in rec if np.isfinite(x['dC'])])
    dC0 = np.where(np.abs(dC) < 1e-5, 0, dC)
    p('dC: min %.3e max %.4f; so gia tri am truoc khi lam tron %d; sau khi dat |dC|<1e-5 = 0: min %.3g max %.4f'
      % (dC.min(), dC.max(), int((dC < 0).sum()), dC0.min(), dC0.max()))
    khop('2.3 dC >= 0 (min sau lam tron)', '0', dC0.min()); khop('2.3 dC max', '0.31', dC0.max())

    # ---------------------------------------------------------------- Spearman + bootstrap (seed 20261218 nhu ban thao)
    p('\n=== SPEARMAN IGD ~ dC (bootstrap theo luot, 2.000 lan, seed 20261218)')

    def igd(Fr, Fref):
        lo, rg = kt.scale_mm(Fref)
        A = (Fref - lo) / rg; B = (Fr - lo) / rg
        return float(np.sqrt(((A[:, None] - B[None]) ** 2).sum(2)).min(1).mean())
    rng = np.random.default_rng(20261218)
    SP = {}
    for m in FR:
        for fe in sorted({x['FE'] for x in sel(m)}):
            g = [x for x in sel(m, fe=fe) if len(x['F']) > 0]
            xg = np.array([igd(x['F'], FR[m]) for x in g]); y = np.array([x['dC'] for x in g]); y = np.where(np.abs(y) < 1e-5, 0, y)
            if np.ptp(y) == 0:
                SP[(m, fe)] = None; p('%-5s FE=%5d n=%3d rho khong xac dinh (moi dC = 0)' % (m, fe, len(g))); continue
            rho = stats.spearmanr(xg, y).statistic
            bs = []
            for _ in range(2000):
                i = rng.integers(0, len(g), len(g))
                if np.ptp(y[i]) > 0 and np.ptp(xg[i]) > 0:
                    bs.append(stats.spearmanr(xg[i], y[i]).statistic)
            lo, hi = np.percentile(bs, [2.5, 97.5]); SP[(m, fe)] = (rho, lo, hi, len(g))
            p('%-5s FE=%5d n=%3d rho=%.2f [%.2f; %.2f]' % (m, fe, len(g), rho, lo, hi))
    khop('4.4 so luot SS70 moi moc', '150', SP[('SS70', 500)][3]); khop('4.4 so luot W100', '60', SP[('W100', 1000)][3])
    khop('4.4 so luot P2', '160', SP[('P2', 250)][3])
    rs = [SP[('SS70', fe)][0] for fe in (500, 1000, 2000, 4000)]
    khop('4.4 SS70 rho min', '0.69', min(rs)); khop('4.4 SS70 rho max', '0.89', max(rs))
    khop('4.4 SS70 can duoi KTC thap nhat', '0.57', min(SP[('SS70', fe)][1] for fe in (500, 1000, 2000, 4000)))
    for (m, fe), cl in (((('W100', 1000)), ('0.76', '0.62', '0.86')), (('W100', 5000), ('0.25', '0.15', '0.41')),
                        (('P2', 250), ('0.59', '0.46', '0.69')), (('P2', 1000), ('0.37', '0.20', '0.51'))):
        for nm, c_, v in zip(('rho', 'lo', 'hi'), cl, SP[(m, fe)][:3]):
            if nm == 'rho':
                khop('4.4 %s FE%d %s' % (m, fe, nm), c_, v)
            else:  # can KTC bootstrap: chap nhan sai so Monte Carlo 0,01 (luong so ngau nhien khac quy trinh goc)
                ok = abs(v - float(c_)) <= 0.015
                ROWS.append(['4.4 %s FE%d %s (bootstrap, dung sai 0,01)' % (m, fe, nm), c_, '%.4g' % v, 'KHOP' if ok else 'LECH'])
    khop('4.4 W100 moc 12550 moi dC = 0', '1', float(SP[('W100', 12550)] is None))

    # Fisher: E-MOSFOA 20/20 vs GDE3 15/20 (P2, N = 20)
    pF = stats.fisher_exact([[20, 0], [15, 5]]).pvalue
    p('Fisher chinh xac (hai phia) 20/20 vs 15/20: p = %.4f' % pF)
    khop('4.4 Fisher p ~ 0,05', '0.05', pF)
    for c, cl in (('E-MOSFOA-N20', '20/20'), ('NSGA-II-N20', '19/20'), ('B-MOSFOA-N20', '16/20'), ('GDE3-N20', '15/20')):
        khop('4.4 P2 N20 H %s' % c, cl, '%d/20' % sum(x['tr'] for x in sel('P2', c, 1000)))

    # ---------------------------------------------------------------- Bang 3 + muc 3
    p('\n=== BANG 1 VA MUC 3')
    RNG = np.random.default_rng(20261217); W1mc = RNG.random(10000)
    g = np.round(np.arange(0, 1.0001, 0.001), 3)
    dao = {(r_['mat'], r_['phuong_phap']): r_ for r_ in csv.DictReader(open(os.path.join(HERE, '..', 'ket_qua', 'ch2_dao_hang.csv'), encoding='utf-8'))}
    mau_them = []
    for m, F in FR.items():
        C = {pp: np.array([pick(F, [a_, 1 - a_], pp) for a_ in W1mc]) for pp in ['TOPSIS-mm', 'VIKOR', 'Ly tuong']}
        for pp in ['TOPSIS-mm', 'VIKOR', 'Ly tuong']:
            cnt = np.bincount(C[pp], minlength=len(F)) / 10000; k0 = pick(F, W, pp)
            s = np.array([pick(F, [a_, 1 - a_], pp) for a_ in g])
            lo = 500
            while lo > 0 and s[lo - 1] == k0:
                lo -= 1
            hi = 500
            while hi < len(g) - 1 and s[hi + 1] == k0:
                hi += 1
            doi = sum(1 for j in range(len(F)) if j != k0 and not same(np.delete(F, j, 0)[pick(np.delete(F, j, 0), W, pp)], F[k0]))
            dr = dao[(m, pp)]
            them = 100 * float(dr['so_lan_doi_them']) / float(dr['so_lan_them_troi']); mau_them.append(int(dr['so_lan_them_troi']))
            val = [int((cnt > 0.05).sum()), cnt[k0], g[lo], g[hi], '%d/%d' % (doi, len(F) - 1), them]
            cl = T3[(m, pp)]
            bad = [i for i in range(6) if not khop('Bang 1 %s %s cot %d' % (m, pp, i + 1), cl[i], val[i])]
            p('%-5s %-9s %s | lech: %s' % (m, pp, [round(v, 3) if not isinstance(v, str) else v for v in val], bad or 'khong'))
        for (a_, b_), cl in zip((('TOPSIS-mm', 'VIKOR'), ('TOPSIS-mm', 'Ly tuong')),
                                ({'SS70': ('86', '69'), 'W100': ('68', '59'), 'P2': ('51', '65')}[m])):
            khop('3 dong thuan %s-%s %s' % (a_, b_, m), cl, 100 * np.mean(C[a_] == C[b_]))
    khop('2.2 mau so them PA bi troi min', '790', min(mau_them)); khop('2.2 mau so them PA bi troi max', '874', max(mau_them))
    # lua chon w = 0,5 va trong so
    sel_cl = {'SS70': (9, '886.65', '94.91'), 'W100': (25, '3691.2', '12.08'), 'P2': (17, '18.88', '13.65')}
    for m, F in FR.items():
        ks = {pp: pick(F, W, pp) + 1 for pp in ['TOPSIS-mm', 'VIKOR', 'Ly tuong', 'Diem gay']}
        khop('3 bon phuong phap cung chon PA %s' % m, '1', float(len(set(ks.values())) == 1))
        k = ks['TOPSIS-mm']; khop('3 PA chon %s' % m, str(sel_cl[m][0]), k)
        khop('3 PA chon %s f1' % m, sel_cl[m][1], F[k - 1, 0]); khop('3 PA chon %s f2' % m, sel_cl[m][2], F[k - 1, 1])
        rg = 100 * (F.max(0) - F.min(0)) / F.min(0)
        cl = {'SS70': ('31.4', '7.1'), 'W100': ('52.7', '43.4'), 'P2': ('171', '153')}[m]
        khop('3 pham vi tuong doi f1 %s' % m, cl[0], rg[0]); khop('3 pham vi tuong doi f2 %s' % m, cl[1], rg[1])
        lo_, rg_ = kt.scale_mm(F); B = 1 - (F - lo_) / rg_; P = B / B.sum(0)
        E = -np.where(P > 0, P * np.log(np.where(P > 0, P, 1)), 0).sum(0) / np.log(len(F)); we = (1 - E) / (1 - E).sum()
        Z = (F - lo_) / rg_; Cc = Z.std(0, ddof=1) * (1 - np.corrcoef(Z.T)).sum(1); wc = Cc / Cc.sum()
        cl = {'SS70': ('0.332', '0.433', '-0.93'), 'W100': ('0.580', '0.528', '-0.98'), 'P2': ('0.434', '0.476', '-0.93')}[m]
        khop('3 entropy w1 %s' % m, cl[0], we[0]); khop('3 CRITIC w1 %s' % m, cl[1], wc[0])
        khop('3 Pearson %s' % m, cl[2], np.corrcoef(Z.T)[0, 1])
    khop('3 SS70 TOPSIS-vec chon PA 1', '1', pick(FR['SS70'], W, 'TOPSIS-vec') + 1)
    rg = (FR['SS70'].max(0) - FR['SS70'].min(0)) / FR['SS70'].min(0)
    khop('3 ty so pham vi SS70 (4,4 lan)', '4.4', rg[0] / rg[1])
    Wd = FR['W100']; k = pick(Wd, W, 'TOPSIS-mm')
    khop('3 W100 PA26/PA25 khoi luong (+13,5 %)', '13.5', 100 * (Wd[k + 1, 0] / Wd[k, 0] - 1))
    khop('3 W100 PA26 chuyen vi (12,06 mm)', '12.06', Wd[k + 1, 1])
    khop('5 W100 PA24 nhe hon (1,5 %)', '1.5', 100 * (1 - Wd[k - 1, 0] / Wd[k, 0]))
    khop('5 W100 PA24 chuyen vi lon hon (2,4 %)', '2.4', 100 * (Wd[k - 1, 1] / Wd[k, 1] - 1))
    khop('5 W100 PA26 chuyen vi giam (0,02 mm)', '0.02', Wd[k, 1] - Wd[k + 1, 1])

    # ---------------------------------------------------------------- tong ket
    with open(os.path.join(OUT, 'doi_chieu_so_lieu.csv'), 'w', newline='', encoding='utf-8') as fo:
        cw = csv.writer(fo); cw.writerow(['muc', 'so_trong_bai', 'tinh_lai', 'ket_qua']); cw.writerows(ROWS)
    nl = sum(r_[3] == 'LECH' for r_ in ROWS)
    p('\n=== TONG KET: %d so duoc doi chieu, %d KHOP, %d LECH' % (len(ROWS), len(ROWS) - nl, nl))
    for r_ in ROWS:
        if r_[3] == 'LECH':
            p('   LECH: %s | bai %s | tinh lai %s' % tuple(r_[:3]))
    open(os.path.join(OUT, 'log_kiem_V5_so_lieu.txt'), 'w', encoding='utf-8').write('\n'.join(LOG))


if __name__ == '__main__':
    main()
