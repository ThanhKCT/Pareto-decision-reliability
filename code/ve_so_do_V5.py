# -*- coding: utf-8 -*-
"""Hinh 1 (V5) - so do: du lieu ke thua -> hai phan tich -> quy trinh 6 buoc.
Ve dung kho in (13,5 cm) nen co chu tren ban in = co chu dat o day (9 pt). Khoi nen trang, vien/tieu de theo mau nhom.
Hinh nho trong o du lieu = hinh dang THAT cua ba mat tham chieu (chuan hoa min-max).
Thanh trong so o Muc 3 = phuong an TOPSIS-mm chon THAT tren SS70 khi w1 chay 0..1 (mcdm.chon).
So do o Muc 2.4, 4 la minh hoa khai niem (so lieu that: Hinh 2, ve_hinh_bo_de.py)."""
import os, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import du_lieu as dl, mcdm

FS, FS_TD, LS = 9, 9.5, 1.35          # co chu than, co chu tieu de, gian dong (dung chung moi khoi)
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': FS, 'mathtext.fontset': 'stix'})
W_, H_ = 13.5, 7.77
fig, ax = plt.subplots(figsize=(W_ / 2.54, H_ / 2.54)); ax.set_xlim(0, W_); ax.set_ylim(0, H_); ax.axis('off')
fig.subplots_adjust(0, 0, 1, 1)
XAM, DEN = '#555555', '#222222'
XANH, LUC, TIM, CAM, DO, VANG = '#1f6fb4', '#2e8b57', '#7b3fa0', '#d9822b', '#c62828', '#f2b200'
DONG = FS * LS / 72 * 2.54            # chieu cao mot dong (cm)
HE_GIUA = 0.82                         # hai khoi giua: gian dong hep hon


def khung(x, y, w, h, tieu_de, mau=DEN):
    """Khoi nen trang (khong to), vien va tieu de theo mau nhom."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=0.1', fc='white', ec=mau, lw=1.1))
    ax.text(x + w / 2, y + h - 0.27, tieu_de, ha='center', va='center', fontsize=FS_TD, weight='bold', color=mau)
    ax.plot([x + 0.12, x + w - 0.12], [y + h - 0.52, y + h - 0.52], color=mau, lw=0.6, alpha=0.6)


def chu(x, y_tren, dong, ha='left', he=1.0):
    """Cac dong chu, moi dong cach deu he*DONG; y_tren = mep tren dong dau."""
    for i, s in enumerate(dong):
        ax.text(x, y_tren - (i + 0.5) * he * DONG, s, ha=ha, va='center', fontsize=FS)


def mui(x1, y1, x2, y2, mau=DEN):
    ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='-|>,head_width=0.15,head_length=0.25',
                                                        color=mau, lw=0.7, shrinkA=0, shrinkB=0))


def truc(x, y, w, h):
    ax.plot([x, x], [y, y + h], color=XAM, lw=0.5); ax.plot([x, x + w], [y, y], color=XAM, lw=0.5)
    ax.text(x + w, y - 0.04, '$f_1$', ha='right', va='top', fontsize=7.5, color=XAM)
    ax.text(x - 0.05, y + h, '$f_2$', ha='right', va='top', fontsize=7.5, color=XAM)


# ---------------------------------------------------------------- hang 1: du lieu ke thua
ss, w1, p2 = dl.ss70_tham_chieu(), dl.w100_tham_chieu(), dl.p2_tham_chieu()
the = [('[24]  SS70', ss['F'], ['Mặt chính xác', '17 nghiệm', '600 lượt']),
       ('[25]  W100', w1['F'], ['Mặt chính xác', '75 nghiệm*', '60 lượt × 4 mốc']),
       ('[27]  P2', p2['F'], ['Mặt tốt nhất đã biết', '34 nghiệm', '160 lượt × 4 mốc'])]
gap = 0.2; w0 = (W_ - 0.1 - 2 * gap) / 3; h0 = 2.05; y0 = H_ - 0.05 - h0
for k, (td, F, dong) in enumerate(the):
    x = 0.05 + k * (w0 + gap)
    khung(x, y0, w0, h0, td, XANH)
    F = np.asarray(F, float); F = F[np.argsort(F[:, 0])]; r = (F - F.min(0)) / (F.max(0) - F.min(0))
    gx, gy, gw, gh = x + 0.35, y0 + 0.25, 1.05, 1.0
    truc(gx, gy, gw, gh)
    ax.plot(gx + 0.08 * gw + 0.88 * gw * r[:, 0], gy + 0.08 * gh + 0.88 * gh * r[:, 1], '-o', color=XANH, lw=0.5, ms=1.5)
    chu(x + 1.6, y0 + h0 - 0.62, dong)

# dai noi
yp = y0 - 0.62
ax.add_patch(FancyBboxPatch((1.0, yp), W_ - 2.0, 0.42, boxstyle='round,pad=0,rounding_size=0.21', fc='white', ec=XANH, lw=1.0))
ax.text(W_ / 2, yp + 0.21, '820 lượt → 1.480 mặt xấp xỉ $F_r$  ·  3 mặt tham chiếu $F_{ref}$  (*W100: tính lại 823 tổ hợp)',
        ha='center', va='center', fontsize=FS)
for k in range(3):
    mui(0.05 + k * (w0 + gap) + w0 / 2, y0, 0.05 + k * (w0 + gap) + w0 / 2, yp + 0.42, XANH)

# ---------------------------------------------------------------- hang 2
h2 = 2.95; y2 = yp - 0.25 - h2; w2 = (W_ - 0.1 - gap) / 2
x3, x4 = 0.05, 0.05 + w2 + gap
for xx, mm in ((x3 + w2 / 2, LUC), (x4 + w2 / 2, TIM)):
    mui(xx, yp, xx, y2 + h2, mm)

# Muc 3 (du lieu that SS70)
khung(x3, y2, w2, h2, 'Mục 3 · Độ ổn định trên mặt tham chiếu', LUC)
chu(x3 + 0.2, y2 + h2 - 0.6, he=HE_GIUA, dong=['5 phương pháp × 3 cách gán trọng số;', '10.000 bộ trọng số ngẫu nhiên; đảo hạng;', 'ví dụ PA do TOPSIS-mm chọn trên SS70:'])
Fs = np.asarray(ss['F'], float); thu_tu = np.argsort(Fs[:, 0]); hang = {i: r + 1 for r, i in enumerate(thu_tu)}
lu = np.linspace(0.001, 0.999, 999)
pa = np.array([hang[mcdm.chon(Fs, np.array([a, 1 - a]), 'TOPSIS-mm')] for a in lu])
bx, by, bw, bh = x3 + 0.45, y2 + 0.38, w2 - 0.7, 0.36
bien = np.r_[0, np.flatnonzero(np.diff(pa)) + 1, len(pa)]
for a, b in zip(bien[:-1], bien[1:]):
    xa, xb = bx + bw * (lu[a] - 0.0005), bx + bw * min(lu[b - 1] + 0.0005, 1)
    ax.add_patch(Rectangle((xa, by), xb - xa, bh, fc=plt.get_cmap('YlGn')(0.25 + 0.65 * (17 - pa[a]) / 16), ec='white', lw=0.6))
    if xb - xa > 0.3:
        ax.text((xa + xb) / 2, by + bh / 2, 'PA %d' % pa[a] if xb - xa > 0.6 else '%d' % pa[a],
                ha='center', va='center', fontsize=7.5, color='white' if pa[a] < 10 else DEN)
i5 = j5 = int(np.argmin(abs(lu - 0.5))); p5 = pa[i5]
while i5 > 0 and pa[i5 - 1] == p5: i5 -= 1
while j5 < len(lu) - 1 and pa[j5 + 1] == p5: j5 += 1
xa, xb = bx + bw * lu[i5], bx + bw * lu[j5]
ax.add_patch(Rectangle((xa, by), xb - xa, bh, fc='none', ec=DO, lw=1.5, zorder=5))
ax.plot([bx + bw * 0.5] * 2, [by - 0.03, by + bh + 0.03], color=DEN, lw=0.7, ls=(0, (2, 1.5)))
ax.text(xb + 0.08, by + bh + 0.04, '← khoảng ổn định', ha='left', va='bottom', fontsize=7.5, style='italic', color=DO)
ax.text(bx - 0.08, by + bh / 2, '$w_1$', ha='right', va='center', fontsize=FS)
for t in (0, 0.5, 1):
    ax.text(bx + bw * t, by - 0.04, ('%g' % t).replace('.', ','), ha='center', va='top', fontsize=7.5, color=XAM)

# Muc 2.4, 4 (minh hoa khai niem)
khung(x4, y2, w2, h2, 'Mục 2.4, 4 · Độ tin cậy trên mặt xấp xỉ', TIM)
t = np.linspace(0, 1, 11); fr = np.c_[t, (1 - t) ** 2.2]
gx, gy, gw, gh = x4 + 0.35, y2 + 0.3, 2.2, 1.95
X, Y = gx + 0.08 * gw + 0.88 * gw * fr[:, 0], gy + 0.08 * gh + 0.88 * gh * fr[:, 1]
truc(gx, gy, gw, gh)
ax.plot(X, Y, color='#999999', lw=0.5, zorder=1)
ax.scatter(X, Y, s=9, fc='white', ec=XAM, lw=0.6, zorder=2)
giu = [0, 1, 2, 3, 6, 7, 9, 10]
ax.scatter(X[giu], Y[giu], s=11, color=TIM, zorder=3)
k_ref, k_r = 4, 6
ax.scatter([X[k_ref]], [Y[k_ref]], s=40, marker='*', fc=VANG, ec=DEN, lw=0.4, zorder=4)
ax.scatter([X[k_r]], [Y[k_r]], s=30, marker='s', fc='none', ec=DO, lw=1.0, zorder=4)
ax.annotate('$x_{ref}^{*}$', (X[k_ref], Y[k_ref]), (X[k_ref] - 0.45, Y[k_ref] - 0.5), fontsize=FS, ha='center', va='center',
            arrowprops=dict(arrowstyle='-', color=XAM, lw=0.4, shrinkB=3))
ax.annotate('$x_{r}^{*}$', (X[k_r], Y[k_r]), (X[k_r] + 0.5, Y[k_r] + 0.3), fontsize=FS, ha='center', va='center',
            arrowprops=dict(arrowstyle='-', color=XAM, lw=0.4, shrinkB=3))
ax.scatter([gx + 1.55], [gy + gh - 0.08], s=9, fc='white', ec=XAM, lw=0.6)
ax.text(gx + 1.65, gy + gh - 0.08, '$F_{ref}$', va='center', fontsize=7.5)
ax.scatter([gx + 1.55], [gy + gh - 0.38], s=11, color=TIM)
ax.text(gx + 1.65, gy + gh - 0.38, '$F_r$', va='center', fontsize=7.5)
chu(x4 + 2.75, y2 + h2 - 0.65, he=HE_GIUA, dong=['• Mệnh đề 1: điều kiện', '   đủ để $x_{r}^{*} = x_{ref}^{*}$', '• $H$, $A$, $H|A$;', '• tổn thất điểm số $\\Delta C$',
                                 '• Thiếu điểm / chuẩn hoá', '• So với IGD, HV'])

# ---------------------------------------------------------------- hang 3: quy trinh
h5 = 1.55; y5 = y2 - 0.25 - h5
for xx, mm in ((x3 + w2 / 2, LUC), (x4 + w2 / 2, TIM)):
    mui(xx, y2, xx, y5 + h5, mm)
khung(0.05, y5, W_ - 0.1, h5, 'Mục 5 · Quy trình chọn phương án đề xuất', CAM)
buoc = ['Lọc tập không trội', 'Bổ sung hai điểm biên', 'Kiểm tra mật độ vùng chọn',
        'Chuẩn hoá min–max', 'Dùng ≥ 2 phương pháp', 'Khoảng hẹp: nêu 2–3 PA']
cw = (W_ - 0.3) / 3
for i, s in enumerate(buoc):
    c, r = i % 3, i // 3
    xc = 0.2 + c * cw; yc = y5 + h5 - 0.6 - (r + 0.5) * DONG * 1.15
    ax.add_patch(plt.Circle((xc + 0.15, yc), 0.15, fc=CAM, ec='none'))
    ax.text(xc + 0.15, yc, str(i + 1), ha='center', va='center', fontsize=8, weight='bold', color='white')
    ax.text(xc + 0.4, yc, s, ha='left', va='center', fontsize=FS)
    if c < 2:
        mui(xc + cw - 0.4, yc, xc + cw - 0.06, yc, CAM)

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'hinh', 'Hinh1_so_do_quy_trinh_V5.png')
fig.savefig(out, dpi=400)
print(out, 'SS70 TOPSIS-mm w1=0,5: PA', p5, 'khoang on dinh %.3f-%.3f' % (lu[i5], lu[j5]), 'y5=%.2f' % y5)
