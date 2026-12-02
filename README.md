# mammoth-full-package

Goi Mammoth rot-mnist (domain-IL 20 task, ER buffer 5120): setup.ps1 + run_all.ps1 cai dat va chay hang doi CNN/MLP/QCNN.

**Ket qua:** qcnn-fusion-level32-qconv4x3: val sau task 20 93,92 (test final 93,89).

- Folder goc: `mammoth_full_package`

- Mo ta chi tiet: `README_CHI_TIET.md`

MNIST 16x16, seed 0, split-seed 20260911, aug (xoay +-5, dich +-0,05), `--dropout 0`. So tham so bao theo FREE (unitary 2 qubit 16, 1 qubit 4).
## S1 và CNN cùng cỡ trên Rotated MNIST

Chạy từ gốc nhánh `mammoth-s1-er` trên máy Windows có CUDA và Python 3.11 hoặc 3.12 sẵn.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_s1_er.ps1
```

Có thể truyền `-BasePython` với đường dẫn đầy đủ tới Python gốc. Script tạo `.venv` trong repo, kiểm tra CUDA, chạy `cnn-14-20` rồi `qcnn-s1` trên `cuda:0`. Cả hai chạy đủ 20 task, mỗi task một epoch. Cấu hình dùng ER buffer 5.120, batch và replay batch đều 32, Adam `1e-3`, seed 0, validation 10% chế độ `complete`, không thêm augmentation ngoài phép xoay của dataset.

S1 dùng snapshot `qcnn/` từ commit `cc96832`, với encoder `qconv4x3`, ba cây quét hàng, cột và Morton, head `samebasis` và router lượng tử. S1 có 9.389 tham số FREE (9.135 khi bỏ pha toàn cục), CNN có 9.378 tham số học được. `er-s1` dùng lại bước cập nhật ER của Mammoth và giữ loss cân bằng router hệ số 0,01 cho S1. CNN dùng cross-entropy.

Trạng thái và log launcher nằm trong `logs/`. Log mỗi run nằm trong `mammoth/logs/` và có mã thời gian trong tên. Sau mỗi run, script xuất `mammoth/mammoth_mean.csv` và `mammoth/mammoth_tasks.csv`. Đọc validation sau task 20 ở dòng `20` và official test ở dòng `final`.
