# -*- coding: utf-8 -*-
"""Chay lai toan bo phan tich cua bai bao theo dung thu tu; ket qua ghi vao ../ket_qua, hinh vao ../hinh.
Run every analysis of the paper in order; results go to ../ket_qua, figures to ../hinh.

    python chay_tat_ca.py           # tat ca (khoang 10-20 phut)
    python chay_tat_ca.py --nhanh   # bo kiem tra 20.000 mat ngau nhien
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BUOC = [
    ('du_lieu.py', 'Doc va kiem dem du lieu nguon / load and count source data'),
    ('ch2_on_dinh.py', 'Muc 3: on dinh lua chon tren mat tham chieu (Bang 1 trong ban V5, trong so, Monte Carlo, dao hang)'),
    ('ch3_sai_so_quyet_dinh.py', 'Muc 4: H, A, H|A, hoi tiec, Spearman (Bang 3 trong ban V5, Hinh 4-5)'),
    ('ch3_diem_bien.py', 'Muc 4.1/4.3: phan loai theo dieu kien Menh de 1 (Bang 2 trong ban V5)'),
    ('ch3_bo_sung.py', 'Muc 4: khoang tin cay Wilson, Spearman theo moc, thu nghiem tu nhien W100'),
    ('kiem_menh_de.py', 'Muc 4.1: kiem tra so Menh de 1 tren 1.480 mat'),
    ('kiem_phan_bien.py', 'Mau so theo bai toan x trong so; entropy theo PT (4)'),
    ('kiem_E1_W100.py', 'W100: kiem tra 743 to hop SAP2000 loi ban dau'),
    ('kiem_toan_V3.py', 'Kiem toan doc lap: tai lap moi so trong bai bang ma viet lai'),
    ('kiem_menh_de_ngau_nhien.py', 'Tim phan vi du Menh de 1 tren 20.000 mat ngau nhien'),
    ('kiem_V5_menh_de.py', 'Ban V5: kiem chung tung buoc chung minh Menh de 1 (Bo de 1 tren du lieu, don dieu, mat so nguyen co hoa diem)'),
    ('kiem_V5_so_lieu.py', 'Ban V5: doi chieu tung so cua Bang 1-3 va so thong ke voi gia tri tinh lai'),
    ('ve_hinh.py', 'Hinh 3-5 cua ban V5'),
    ('ve_so_do_V5.py', 'Hinh 1 (so do)'),
    ('ve_hinh_bo_de.py', 'Hinh 2 (Bo de 1, SS70)'),
]

if __name__ == '__main__':
    nhanh = '--nhanh' in sys.argv
    os.makedirs(os.path.join(HERE, '..', 'ket_qua', 'kiem_toan_V3'), exist_ok=True)
    os.makedirs(os.path.join(HERE, '..', 'ket_qua', 'kiem_V5'), exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING='utf-8', MPLBACKEND='Agg')
    for fn, mo_ta in BUOC:
        if nhanh and fn in ('kiem_menh_de_ngau_nhien.py', 'kiem_V5_menh_de.py'):
            continue
        t0 = time.time()
        print('==> %s : %s' % (fn, mo_ta), flush=True)
        log = os.path.join(HERE, '..', 'ket_qua', 'stdout_' + fn.replace('.py', '.txt'))
        with open(log, 'w', encoding='utf-8') as fo:
            r = subprocess.run([sys.executable, fn], cwd=HERE, env=env, stdout=fo, stderr=subprocess.STDOUT)
        print('    %s (%.0f s), log: %s' % ('OK' if r.returncode == 0 else 'LOI %d' % r.returncode,
                                           time.time() - t0, os.path.relpath(log, HERE)), flush=True)
        if r.returncode != 0:
            sys.exit(r.returncode)
