# Tách Γ của chứng chỉ C0 theo khối: S1 Fashion, 5060 Ti

- Code: nhánh `s1-gamma-blocks`, commit 0a5a137, file `mammoth_files/gamma_blocks.py`.
- Dữ liệu: checkpoint `s1_t1.pt` (S1 ER sau task 1), panel probe 6.000 ảnh (5.037 ảnh đúng), các bước Adam 1–4 dựng lại trên CPU. Chạy ngày 18–19/12/2026.
- Các file:
  - `summary_step_{1..4}.json`: tóm tắt và meta cho từng bước Adam (bước 1 đến 4).
  - `quick200_summary_step_1.json`: bản thử 200 ảnh.
  - `full_summary.log`: các dòng tóm tắt trong log.
- Các file npz theo từng ảnh vẫn để ở máy chạy, thư mục `D:\workspaceq\gamma_blocks\runs\full`.

Số ảnh được chứng nhận ở bước 1 / 2 / 3 / 4:

| Mức Γ | Bước 1 | Bước 2 | Bước 3 | Bước 4 |
|---|---:|---:|---:|---:|
| L0 (cận đều) | 0 | 0 | 0 | 0 |
| L2 (encoder thật) | 1.115 | 638 | 1.461 | 884 |
| L3 (sau cây thật) | 4.076 | 4.094 | 4.341 | 4.051 |
| L4 (gốc thật) | 4.823 | 4.823 | 4.863 | 4.824 |

Ở nhóm 1/5 margin thấp nhất (1.008 ảnh, chứa mọi ảnh bị lật), L2 chứng nhận 0 ảnh ở cả 4 bước. Cây chiếm khoảng 50–60% Γ L2 và lỏng khoảng 400 lần.
