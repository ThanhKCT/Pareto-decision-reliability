# Dữ liệu và mã tái lập – Độ tin cậy của quyết định lựa chọn phương án thiết kế từ mặt Pareto xấp xỉ

*Data and code to reproduce: "Reliability of design decisions from approximate Pareto fronts: preservation conditions and error analysis" (manuscript submitted to the Journal of Science and Technology in Civil Engineering, HUCE). English summary below.*

Gói này dành cho Ban Biên tập và phản biện. Gói có đủ dữ liệu đầu vào, mã Python và kết quả để chạy lại mọi bảng, hình và con số trong bài báo trên một máy tính thông thường, **không cần SAP2000 hay MATLAB**.

**Truy cập:** https://github.com/ThanhKCT/Pareto-decision-reliability (công khai, không cần tài khoản). Phiên bản ứng với bản thảo nộp: thẻ [`v1.0-submission`](https://github.com/ThanhKCT/Pareto-decision-reliability/tree/v1.0-submission). Tải toàn bộ: nút **Code → Download ZIP**, hoặc `git clone https://github.com/ThanhKCT/Pareto-decision-reliability.git`.

## 1. Chạy lại

```
pip install -r requirements.txt
cd code
python chay_tat_ca.py            # toàn bộ, khoảng 10–20 phút
python chay_tat_ca.py --nhanh    # bỏ phép thử 20.000 mặt ngẫu nhiên
```

Kết quả được ghi đè vào `ket_qua/` (kèm log `stdout_*.txt` của từng bước), hình vào `hinh/`. Thư mục `ket_qua/` trong gói là kết quả đúng như khi viết bài, nên chạy lại rồi so (`git diff` hoặc so tệp) là kiểm tra được ngay. Các phép ngẫu nhiên đều cố định seed: 10.000 bộ trọng số và phép thử đảo hạng dùng seed 20261217, bootstrap dùng 20261218, thử nghiệm mặt W100 cũ dùng 1.

Đã thử trên Python 3.11.6, NumPy 2.4.6, SciPy 1.17.1, h5py 3.16.0, Matplotlib 3.11.1 (Windows 10).

## 2. Nội dung

| Thư mục | Nội dung |
|---|---|
| `data/SS70/` | `true_pareto_v2.csv`: mặt Pareto chính xác 17 nghiệm (khảo sát toàn bộ 24.960 phương án). `compare_algorithms_v2.mat`: tập nghiệm của 600 lượt (5 thuật toán × 4 ngân sách 500/1.000/2.000/4.000 lần đánh giá × 30 lượt) |
| `data/W100/` | `Wharf100DWT_BRUTEFORCE_FINAL.mat`: bảng khảo sát toàn bộ 4.080 tổ hợp (bản đầu). `W100_gop.npz`: bảng 4.080 tổ hợp sau khi tính lại 743 tổ hợp lỗi SAP2000 và 80 tổ hợp đối chứng (mục 2.1 của bài). `danh_sach_chay_lai.csv`: danh sách 823 tổ hợp được tính lại. 60 tệp `Wharf100DWT_*_run*_FINAL.mat`: 30 lượt E-MOSFOA và 30 lượt MOFDA, kèm kho lưu trữ theo từng vòng |
| `data/P2/` | `phan_tich/p2_mat_pareto_hop.csv`: mặt tốt nhất đã biết, 34 nghiệm. `luot/`: 160 lượt (4 thuật toán × N = 10, 20 × 20 lượt), mỗi tệp chứa nhật ký mọi nghiệm đã đánh giá (`Flog`, `feasLog`) |
| `code/` | Mã phân tích (bảng dưới) |
| `ket_qua/` | Kết quả dùng trong bài |
| `hinh/` | Hình 1–5 của bài (bản V5) |

Các tệp trong `data/` được giữ **nguyên như trong ba nghiên cứu nguồn** [24, 25, 27] của bài, không chỉnh sửa. Một số trường cấu hình trong tệp .mat (đường dẫn mô hình SAP2000, tên máy chạy) chỉ ghi lại môi trường lúc chạy và không dùng trong phân tích.

Cả hai mục tiêu đều cực tiểu:

| Bài toán | $f_1$ | $f_2$ |
|---|---|---|
| SS70 | thể tích bê tông (m³) | khối lượng cốt thép (t) |
| W100 | khối lượng cọc (t) | chuyển vị ngang lớn nhất (mm, tệp gốc ghi m) |
| P2 | chi phí vật liệu cọc (tỷ đồng) | chuyển vị (mm) |

## 3. Mã ứng với các phần của bài

| Tệp | Phần trong bài | Tệp kết quả chính |
|---|---|---|
| `du_lieu.py` | Đọc dữ liệu; lọc tập không trội; quy tắc lấy mặt theo mốc ngân sách (W100: kho lưu trữ, chỉ giữ nghiệm khả thi; P2: mọi nghiệm khả thi đã đánh giá tới mốc) | – |
| `mcdm.py` | TOPSIS (véc-tơ, min–max), VIKOR, điểm lý tưởng, điểm gãy; trọng số entropy theo PT (4), CRITIC | – |
| `ch2_on_dinh.py` | Mục 3: lựa chọn, trọng số, Bảng 1 (bản V5; Bảng 3 ở V4), Monte Carlo, đảo hạng | `ch2_*.csv`, `ch2_quet_w1.json`, `log_ch2_on_dinh.txt` |
| `ch3_sai_so_quyet_dinh.py` | Mục 4.2–4.4: $H$, $A$, $H|A$, tổn thất điểm số $\Delta C$, Spearman, Bảng 3 (bản V5; Bảng 5 ở V4) | `ch3_luot.csv`, `ch3_tong_hop.csv`, `ch3_spearman.csv` |
| `ch3_diem_bien.py` | Bảng 2 (bản V5; Bảng 4 ở V4); mục 4.3 | `ch3_diem_bien.csv` |
| `ch3_bo_sung.py` | Khoảng tin cậy Wilson; Spearman theo mốc kèm bootstrap; thử nghiệm tự nhiên W100 | `ch3_wilson.csv`, `ch3_spearman_moc.csv`, `ch3_bo_sung.txt` |
| `kiem_menh_de.py` | Mục 4.1: kiểm tra số Mệnh đề 1 | `log_kiem_menh_de.txt` |
| `kiem_phan_bien.py` | Mẫu số theo bài toán × trọng số | `log_kiem_phan_bien.txt` |
| `kiem_E1_W100.py` | W100: 743 tổ hợp lỗi SAP2000 ban đầu | (in ra màn hình) |
| `kiem_toan_V3.py` | Kiểm toán độc lập: viết lại các phương pháp và chỉ số, tính lại mọi số trong bài, đối chiếu với `mcdm.py` | `kiem_toan_V3/log_kiem_toan_V3.txt` |
| `kiem_menh_de_ngau_nhien.py` | Tìm phản ví dụ của Mệnh đề 1 trên 20.000 mặt ngẫu nhiên | `kiem_toan_V3/menh_de_ngau_nhien.txt` |
| `kiem_V5_menh_de.py` | Bản V5: kiểm từng bước chứng minh Mệnh đề 1 (Bổ đề 1 trên 1.480 mặt thật; đơn điệu chặt trên 10⁶ cặp; 60.000 mặt toạ độ nguyên có hoà điểm chính xác; bỏ từng giả thiết) | `kiem_V5/log_kiem_V5_menh_de.txt` |
| `kiem_V5_so_lieu.py` | Bản V5: đối chiếu từng số của Bảng 1–3 và các kết quả thống kê trong bài với giá trị tính lại | `kiem_V5/doi_chieu_so_lieu.csv`, `kiem_V5/log_kiem_V5_so_lieu.txt` |
| `ve_hinh.py`, `ve_so_do_V5.py`, `ve_hinh_bo_de.py` | Hình 3–5 (tệp Hinh2–4_*.png), Hình 1, Hình 2 | `hinh/*.png` |

Tên biến và chú thích trong mã viết bằng tiếng Việt không dấu.

## 4. Giới hạn

- Gói chỉ có dữ liệu cần cho bài báo này. Mô hình SAP2000 và mã tối ưu MATLAB thuộc các nghiên cứu nguồn và không có trong gói.
- Seed của 60 lượt W100 không được ghi lại trong tệp gốc. Các lượt khác nhau (có thể kiểm tra trong tệp), nhưng không chạy lại được từng lượt. Seed của SS70 và P2 có trong mã và tệp gốc.
- Mặt tham chiếu của P2 là mặt tốt nhất đã biết, không phải mặt chính xác.

## 5. Điều khoản sử dụng

Dữ liệu và mã được công bố để thẩm định và tái lập kết quả của bài báo. Muốn dùng lại cho mục đích khác, xin liên hệ nhóm tác giả và trích dẫn bài báo cùng các nghiên cứu nguồn [24, 25, 27].

---

## English summary

Repository: https://github.com/ThanhKCT/Pareto-decision-reliability (public; the submitted version is tag `v1.0-submission`). This package contains the input data, Python code and outputs needed to reproduce every table, figure and number in the manuscript without SAP2000 or MATLAB. Run `pip install -r requirements.txt`, then `python chay_tat_ca.py` in `code/` (10–20 min; add `--nhanh` to skip the 20,000 random-front search). Outputs overwrite `ket_qua/` and `hinh/`; the shipped `ket_qua/` holds the results reported in the paper, so a diff shows whether the run reproduces them. All random steps use fixed seeds.

`data/` holds the unmodified source files from the three companion studies [24, 25, 27]:

- **SS70:** exact front of 17 solutions, and 600 runs.
- **W100:** the exhaustive table of 4,080 combinations, its corrected version after re-analysing 823 combinations, and 30 E-MOSFOA plus 30 MOFDA runs with archives per iteration.
- **P2:** best-known front of 34 solutions, and 160 runs with the log of every evaluated solution.

Both objectives are minimised. The code-to-section map is in Section 3 above; `kiem_toan_V3.py` is an independent re-implementation that recomputes all reported numbers. Limitations: the seeds of the 60 W100 runs were not recorded, and the P2 reference front is best-known, not exact.
