# Split CIFAR-100, chuỗi task dài: QNN không head, QNN có head, MLP

Làm theo thí nghiệm 2 của Chen & Zhang (arXiv 2511.17228), viết lại bằng PyTorch. Mỗi task phân biệt 2 lớp ngẫu nhiên của CIFAR-100, học tiếp từ task trước, không ảnh cũ, đo accuracy trên 200 ảnh test của task vừa học.

| Nhóm | Model | Số tham số |
|---|---|---|
| `qnn` | `qnn`: 10 qubit, 30 lớp SU(4), đọc ⟨Z⟩ qubit cuối (như bài) | 4.050 |
| `qnn` | `qnn_head`: cùng mạch, ⟨Z⟩ của 10 qubit qua một lớp tuyến tính (thêm của mình) | 4.072 |
| `free` | `free`, `free_norm`: cùng mạch và khởi tạo với `qnn` nhưng cổng là ma trận phức 4×4 tự do, không unitary; `free_norm` chuẩn hóa trạng thái trước khi đọc | 8.640 |
| `uni` | tách vai trò của unitary, cùng mạch, cùng khởi tạo, cùng số tham số: `free_norm` không ràng buộc; `free_proj` kéo cổng về unitary sau mỗi bước Adam; `free_fro` giữ cố định độ lớn từng cổng | 8.640 |
| `cnn` | CNN 3 lớp conv (8-16-16 kênh) + tuyến tính, ngang cỡ QNN | 4.082 |
| `mlp` | MLP 1024-256-256-2 (như bài) | 328.706 |
| `mlp4` | MLP 1024-4-2, ngang cỡ QNN | 4.110 |

Cổng là `exp(-i Σ θ P)` như code của tác giả; công thức A1 trong bài có thêm hệ số 1/2.

```powershell
git clone -b plasticity-cifar100 https://github.com/nguyenhongkhoi/full_quantum_16x16_mlp_aug.git plasticity_cifar100
# Hình 11 của bài: lr 0,005, 500 task
powershell -ExecutionPolicy Bypass -File plasticity_cifar100\start.ps1 -Out D:\workspaceq\plasticity_out\lr5e-3 -Tasks 500 -Lr 0.005
# Hình 2 của bài: lr 0,001, 3.000 task
powershell -ExecutionPolicy Bypass -File plasticity_cifar100\start.ps1 -Out D:\workspaceq\plasticity_out\lr1e-3 -Tasks 3000 -Lr 0.001
```

Tách vai trò của unitary (5 seed; chạy 3 lệnh song song trên 4090):

```powershell
git clone -b plasticity-unitary https://github.com/nguyenhongkhoi/full_quantum_16x16_mlp_aug.git plasticity_unitary
powershell -ExecutionPolicy Bypass -File plasticity_unitary\start.ps1 -Out D:\workspaceq\plasticity_out\uni_lr1e-3 -Tasks 3000 -Lr 0.001 -Groups 'uni,cnn' -Seeds '42 43 44 45 46'
powershell -ExecutionPolicy Bypass -File plasticity_unitary\start.ps1 -Out D:\workspaceq\plasticity_out\uni_lr3e-4 -Tasks 3000 -Lr 0.0003 -Groups uni -Kinds 'free_norm,free_proj' -Seeds '42 43 44 45 46'
powershell -ExecutionPolicy Bypass -File plasticity_unitary\start.ps1 -Out D:\workspaceq\plasticity_out\uni_lr1e-4 -Tasks 3000 -Lr 0.0001 -Groups uni -Kinds 'free_norm,free_proj' -Seeds '42 43 44 45 46'
powershell -ExecutionPolicy Bypass -File plasticity_unitary\start.ps1 -Out D:\workspaceq\plasticity_out\cnn_lr5e-3 -Tasks 3000 -Lr 0.005 -Groups cnn -Seeds '42 43 44 45 46'
```

Chạy lại đúng lệnh cũ thì tiếp tục từ `last.pt`. `acc.csv`: accuracy test từng task. `diag.csv` (mỗi 5 task): Fisher, hạng hiệu dụng, chuẩn gradient, chuẩn trọng số thân và head. Cột `norm_head` của model `qnn` không có nghĩa vì model này không dùng head.
