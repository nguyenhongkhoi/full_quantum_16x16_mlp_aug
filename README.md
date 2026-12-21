# S1 và SmallCNN

Hai mô hình phân loại MNIST và Fashion-MNIST trên ảnh xám 16×16.

| Mô hình | Cấu hình mặc định | Tham số |
|---|---|---:|
| [S1](qcnn/moe/model.py) | Encoder qconv4x3, ba cây row, column, Morton, head samebasis và router lượng tử | 9.389 FREE |
| [SmallCNN](classical_cnn/models.py) | Hai khối tích chập, độ rộng 14 và 20 | 9.378 |

S1 lưu 12.109 số thực. Quy ước [FREE](qcnn/layers/counting.py) tính d² bậc tự do cho mỗi cổng U(d).

## Huấn luyện

Chạy từ thư mục gốc trong venv của dự án. Tệp requirements.txt dùng PyTorch CUDA 12.6.

```powershell
python -m pip install -r requirements.txt
python train.py --dataset fashion --data-root ./mnist_data --device cuda --batch-size 64 --epochs 50 --lr 0.001 --patience 10 --seed 0 --split-seed 20260911 --aug-degrees 5 --aug-translate 0.05 --balance-weight 0.01 --entropy-weight 0 --out-dir ./runs/s1_fashion
python classical_cnn/run_cnn.py --dataset fashion --data-root ./mnist_data --device cuda --widths 14 20 --dropout 0 --batch-size 64 --epochs 50 --lr 0.001 --patience 10 --seed 0 --split-seed 20260911 --aug-degrees 5 --aug-translate 0.05 --out-dir ./runs/cnn_fashion
```

Để dùng MNIST, đổi `--dataset fashion` thành `--dataset mnist` và đặt thư mục đầu ra mới. Hai chương trình dùng cùng cách chia 50.000 ảnh train và 10.000 ảnh validation.

## Kiểm tra và đánh giá

- [test_model.py](test_model.py) và [classical_cnn/test_model.py](classical_cnn/test_model.py) kiểm tra mô hình bằng đầu vào giả lập.
- Theo dõi `history.csv` và `summary.json`. Chọn checkpoint theo validation. Tệp `model_best_val_acc.pt` lưu mốc accuracy cao nhất, còn `model_best_val_loss.pt` lưu mốc loss thấp nhất.
- Chỉ đánh giá tập test chính thức một lần cho bản chốt. Dùng [evaluate_test.py](evaluate_test.py) cho S1 hoặc [classical_cnn/evaluate_test.py](classical_cnn/evaluate_test.py) cho SmallCNN, truyền `--checkpoint` và `--data-root`.
