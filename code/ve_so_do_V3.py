# -*- coding: utf-8 -*-
"""Hinh 1 (V3) - nguon du lieu -> phan tich moi -> quy trinh; ve o kich thuoc in that (16 x 8,6 cm) de chu doc duoc."""
import os, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 8.5, 'mathtext.fontset': 'stix'})
fig, ax = plt.subplots(figsize=(16 / 2.54, 8.6 / 2.54)); ax.set_xlim(0, 16); ax.set_ylim(0, 8.6); ax.axis('off')
def hop(x, y, w, h, t, fc='#ffffff', ec='#555555', fs=8.5, ha='center'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.12', fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2 if ha == 'center' else x + 0.15, y + h / 2, t, ha=ha, va='center', fontsize=fs, linespacing=1.3)
def mui(x1, y1, x2, y2):
    ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='-|>', color='#555555', lw=0.7, shrinkA=0, shrinkB=0))
B = '#eef4fc'; E = '#257de0'
hop(0.1, 7.0, 5.1, 1.45, 'Nghiên cứu [24] → SS70\nmặt chính xác 17 nghiệm\n600 lượt (5 thuật toán)', B, E)
hop(5.45, 7.0, 5.1, 1.45, 'Nghiên cứu [25] → W100\nmặt chính xác 75 nghiệm*\n60 lượt × 4 mốc', B, E)
hop(10.8, 7.0, 5.1, 1.45, 'Nghiên cứu [27] → P2\nmặt tốt nhất đã biết 34 nghiệm\n160 lượt × 4 mốc', B, E)
ax.text(8.0, 6.62, 'Dữ liệu kế thừa: mặt tham chiếu + tập nghiệm của 820 lượt (1.480 mặt xấp xỉ); *tính lại 823 tổ hợp W100',
        ha='center', va='center', fontsize=8, style='italic')
hop(0.1, 3.05, 7.75, 3.15, 'Mục 3 – Độ ổn định trên mặt tham chiếu\n\n• TOPSIS (véc-tơ, min–max), VIKOR,\n  điểm lý tưởng, điểm gãy\n'
    '• Trọng số bằng nhau, entropy, CRITIC;\n  10.000 bộ trọng số ngẫu nhiên\n• Khoảng ổn định $w_1$; đảo hạng')
hop(8.15, 3.05, 7.75, 3.15, 'Mục 2.4, 4 – Độ tin cậy trên mặt xấp xỉ\n\n• Mệnh đề 1: điều kiện đủ để $x_r^* = x_{ref}^*$\n'
    '• Chỉ số $H$, $A$, $H|A$, hối tiếc $\\Delta C$\n• Hai nguồn sai lệch: thiếu điểm /\n  chuẩn hoá (thiếu điểm biên); so với IGD, HV')
hop(0.1, 0.1, 15.8, 2.35, 'Mục 5 – Quy trình chọn phương án (6 bước)\n'
    '(1) Lọc tập không trội → (2) kiểm tra, bổ sung hai điểm biên → (3) kiểm tra mật độ vùng chọn\n'
    '(4) Chuẩn hoá min–max theo mặt → (5) chọn bằng ≥ 2 phương pháp, quét trọng số\n'
    '(6) Khoảng ổn định hẹp: trình bày 2–3 phương án lân cận', '#fff6e6', '#f2a600', fs=8)
mui(4.0, 6.42, 4.0, 6.2); mui(12.0, 6.42, 12.0, 6.2); mui(4.0, 3.05, 4.0, 2.45); mui(12.0, 3.05, 12.0, 2.45)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'hinh', 'Hinh1_so_do_quy_trinh_V3.png')
fig.savefig(out, dpi=300, bbox_inches='tight', pad_inches=0.02); print(out)
