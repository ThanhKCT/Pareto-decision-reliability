# -*- coding: utf-8 -*-
"""mcdm.py - Cac phuong phap chon nghiem tren tap Pareto 2 muc tieu (ca hai cuc tieu).

Ky hieu: F (n x 2) ma tran quyet dinh; w (2,) trong so, tong = 1.
Chuan hoa:
  'vec'   : r_ij = f_ij / sqrt(sum_i f_ij^2)  (TOPSIS kinh dien, Hwang & Yoon 1981)
  'minmax': r_ij = (f_ij - min_j) / (max_j - min_j)
Tham so 'ref' (tuy chon): dict(norm=..., lo, hi, den) lay tu MAT THAM CHIEU -> dung de danh gia
mot nghiem bat ky (ke ca nghiem bi troi) theo thang do cua mat tham chieu (tinh hoi tiec CH3).
"""
import numpy as np


# ---------------------------------------------------------------- chuan hoa
def thang_do(F, norm):
    F = np.asarray(F, float)
    if norm == 'vec':
        return dict(norm='vec', den=np.sqrt((F ** 2).sum(axis=0)))
    lo, hi = F.min(axis=0), F.max(axis=0)
    return dict(norm='minmax', lo=lo, rng=np.where(hi - lo > 0, hi - lo, 1.0))


def ap_thang_do(F, td):
    F = np.asarray(F, float)
    if td['norm'] == 'vec':
        return F / td['den']
    return (F - td['lo']) / td['rng']


# ---------------------------------------------------------------- trong so khach quan
def w_entropy(F):
    """Trong so entropy dung trong ban thao V3, PT (4): tinh tren gia tri loi ich chuan hoa min-max
    b_ij = 1 - r_ij^mm in [0, 1]; p_ij = b_ij / sum_i b_ij; quy uoc 0 ln 0 = 0. Bat bien voi phep cong hang so
    va doi don vi. (Kiem toan 22/12/2026: ham cu dung p = f / sum f, phu thuoc goc do -> doi ten w_entropy_goc.)
    Tieu chi khong bien thien (fmax = fmin): b khong xac dinh -> bao loi (khong xay ra tren 3 mat tham chieu)."""
    F = np.asarray(F, float)
    lo, hi = F.min(axis=0), F.max(axis=0)
    if np.any(hi - lo <= 0):
        raise ValueError('w_entropy: co tieu chi khong bien thien (fmax = fmin), entropy min-max khong xac dinh')
    B = (hi - F) / (hi - lo)
    P = B / B.sum(axis=0)
    E = -(np.where(P > 0, P * np.log(np.where(P > 0, P, 1)), 0)).sum(axis=0) / np.log(len(F))
    d = 1 - E
    return d / d.sum()


def w_entropy_goc(F):
    """(CU, khong dung trong V3) Trong so entropy tren ma tran duong p_ij = f_ij / sum_i f_ij - phu thuoc goc do."""
    F = np.asarray(F, float)
    P = F / F.sum(axis=0)
    n = len(F)
    E = -(P * np.log(np.where(P > 0, P, 1))).sum(axis=0) / np.log(n)
    d = 1 - E
    return d / d.sum()


def w_critic(F):
    """CRITIC (Diakoulaki 1995): C_j = sigma_j * sum_k (1 - r_jk), chuan hoa min-max, sigma voi ddof = 1
    (ket qua 3 mat khong doi voi ddof = 0). Phuong sai bang 0 -> tuong quan khong xac dinh -> bao loi."""
    if np.any(np.ptp(np.asarray(F, float), axis=0) <= 0):
        raise ValueError('w_critic: co tieu chi khong bien thien')
    Z = ap_thang_do(F, thang_do(F, 'minmax'))
    s = Z.std(axis=0, ddof=1)
    R = np.corrcoef(Z.T)
    C = s * (1 - R).sum(axis=1)
    return C / C.sum()


# ---------------------------------------------------------------- phuong phap
def topsis_diem(F, w, norm='vec', td=None, Fmoc=None):
    """He so gan gui C_i = d-/(d+ + d-). td, Fmoc: thang do + mat dung xac dinh A+/A- (mac dinh = chinh F)."""
    F = np.asarray(F, float)
    Fmoc = F if Fmoc is None else np.asarray(Fmoc, float)
    td = thang_do(Fmoc, norm) if td is None else td
    V = ap_thang_do(F, td) * w
    Vm = ap_thang_do(Fmoc, td) * w
    Ap, Am = Vm.min(axis=0), Vm.max(axis=0)          # ca hai tieu chi la chi phi
    dp = np.sqrt(((V - Ap) ** 2).sum(axis=1))
    dm = np.sqrt(((V - Am) ** 2).sum(axis=1))
    return dm / np.maximum(dp + dm, 1e-300)


def ly_tuong_diem(F, w, td=None, Fmoc=None, p=2):
    """Khoang cach L_p co trong so den diem ly tuong (lap trinh thoa hiep, Zeleny 1982):
    L = (sum_j w_j^p |z_j - z_j*|^p)^(1/p), chuan min-max -> nho tot; tra ve -L de 'lon tot'.
    (B11-22, 18/12/2026: doi tu w_j sang w_j^p cho dung tai lieu goc va thong nhat voi TOPSIS.)"""
    F = np.asarray(F, float)
    Fmoc = F if Fmoc is None else np.asarray(Fmoc, float)
    td = thang_do(Fmoc, 'minmax') if td is None else td
    Z = ap_thang_do(F, td)
    Zi = ap_thang_do(Fmoc, td).min(axis=0)
    return -(((w * np.abs(Z - Zi)) ** p).sum(axis=1)) ** (1 / p)


def vikor_diem(F, w, v=0.5, td=None, Fmoc=None):
    """VIKOR (Opricovic & Tzeng 2004): Q nho tot; tra ve -Q. S, R tinh voi f*, f- cua Fmoc."""
    F = np.asarray(F, float)
    Fmoc = F if Fmoc is None else np.asarray(Fmoc, float)
    fs, fm = Fmoc.min(axis=0), Fmoc.max(axis=0)
    rng = np.where(fm - fs > 0, fm - fs, 1.0)
    T = w * (F - fs) / rng
    S, R = T.sum(axis=1), T.max(axis=1)
    Tm = w * (Fmoc - fs) / rng
    Sm, Rm = Tm.sum(axis=1), Tm.max(axis=1)
    s0, s1, r0, r1 = Sm.min(), Sm.max(), Rm.min(), Rm.max()
    Q = v * (S - s0) / max(s1 - s0, 1e-300) + (1 - v) * (R - r0) / max(r1 - r0, 1e-300)
    return -Q


def diem_gay(F, td=None, Fmoc=None):
    """Diem gay: khoang cach (chuan min-max) LON NHAT tu diem den duong noi 2 diem bien cua Fmoc,
    dau duong cho diem nam duoi (phia goc toa do) duong noi. Khong dung trong so."""
    F = np.asarray(F, float)
    Fmoc = F if Fmoc is None else np.asarray(Fmoc, float)
    td = thang_do(Fmoc, 'minmax') if td is None else td
    Z = ap_thang_do(F, td)
    Zm = ap_thang_do(Fmoc, td)
    a = Zm[np.argmin(Zm[:, 0])]
    b = Zm[np.argmin(Zm[:, 1])]
    d = b - a
    nrm = np.hypot(*d)
    if nrm == 0:
        return np.zeros(len(F))
    # khoang cach co dau: duong <=> nam ve phia goc (0,0) so voi duong a-b
    cross = d[0] * (Z[:, 1] - a[1]) - d[1] * (Z[:, 0] - a[0])
    goc = d[0] * (0 - a[1]) - d[1] * (0 - a[0])
    return np.sign(goc) * cross / nrm


PHUONG_PHAP = {
    'TOPSIS-vec': lambda F, w, **k: topsis_diem(F, w, 'vec', **k),
    'TOPSIS-mm': lambda F, w, **k: topsis_diem(F, w, 'minmax', **k),
    'VIKOR': lambda F, w, **k: vikor_diem(F, w, **k),
    'Ly tuong': lambda F, w, **k: ly_tuong_diem(F, w, **k),
}


def chon(F, w, pp):
    """Chi so phuong an duoc chon (diem lon nhat; hoa thi lay f1 nho hon)."""
    F = np.asarray(F, float)
    if pp == 'Diem gay':
        s = diem_gay(F)
    else:
        s = PHUONG_PHAP[pp](F, np.asarray(w, float))
    best = np.flatnonzero(np.isclose(s, s.max(), rtol=0, atol=1e-12))
    return int(best[np.argmin(F[best, 0])])


def diem_theo_tham_chieu(Fx, Fref, w, pp):
    """Diem cua cac nghiem Fx tinh theo thang do + A+/A- cua mat tham chieu Fref (de do hoi tiec)."""
    w = np.asarray(w, float)
    if pp == 'Diem gay':
        return diem_gay(Fx, Fmoc=Fref)
    if pp == 'TOPSIS-vec':
        return topsis_diem(Fx, w, 'vec', td=thang_do(Fref, 'vec'), Fmoc=Fref)
    if pp == 'TOPSIS-mm':
        return topsis_diem(Fx, w, 'minmax', td=thang_do(Fref, 'minmax'), Fmoc=Fref)
    if pp == 'VIKOR':
        return vikor_diem(Fx, w, Fmoc=Fref)
    if pp == 'Ly tuong':
        return ly_tuong_diem(Fx, w, Fmoc=Fref)
    raise KeyError(pp)
