# S1 Optimise · Phân tích nút thắt và các lượt tối ưu

## 1. Chẩn đoán nút thắt từ Baseline & Profile
- **Baseline (`bench_baseline.json`):**
  - Train: `758 img/s` (`13.2s / epoch`)
  - Infer: `1,790 img/s` (`p50 = 3.49 ms`, `p95 = 3.72 ms`, `cold = 0.2s`, `agreement = 1.000`)
- **Profile (`profile_baseline_summary.json`):**
  - `waiting for data`: `6.3 ms` / step (DataLoader `num_workers=0`, `PIL.Image.resize` trên CPU từng ảnh).
  - `move + compute`: `17.4 ms` / step (`batch_size = 16` quá nhỏ làm GPU T4 chạy nhiều kernel nhỏ lẻ ở FP32, không tận dụng được Tensor Core).

## 2. Bảng tổng hợp các lượt đo

| Tag | Thay đổi chính (1 yếu tố / lượt) | Train (`img/s`) | Speed-up Train | Infer (`img/s`) | Speed-up Infer | `p95` (ms) | `cold` (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | Mặc định (`batch=16`, `workers=0`, PIL CPU, FP32) | 758 | 1.00× | 1,790 | 1.00× | 3.72 | 0.2 |
| `batch128` | Tăng `BATCH_SIZE=128`, `INFER_BATCH=256`, `lr=0.1` | 1,462 | 1.93× | 2,242 | 1.25× | 27.67 | 0.3 |
| `workers2-pin` | Bật `num_workers=2`, `pin_memory=True`, `persistent_workers=True`, `non_blocking=True` | **2,588** | **3.41×** | 4,301 | 2.40× | 23.40 | 0.5 |
| `gpu-preproc-amp` | Chuyển resize/normalize (`uint8` → `F.interpolate`) lên GPU + `autocast("cuda")` FP16 + `cudnn.benchmark` | 2,383 | 3.14× | **21,642** | **12.09×** | 9.41 | 0.4 |
| `workers8-nohelp` | *(Không giúp ích)* Tăng `num_workers=8` trên bản `gpu-preproc-amp` | 2,331 | 3.07× | 19,394 | 10.84× | 9.53 | 0.5 |

- **Lượt được export (`results/s1.json`):** `gpu-preproc-amp` (`X_gpu_img_s = 21,642.5`, `p95 = 9.41 ms`, `T_cold_s = 0.40s`, `valid: true`).

## 3. Giải thích thay đổi không giúp ích (`workers8-nohelp`)
- Khi đã chuyển tiền xử lý ảnh (`resize` + `normalize`) lên GPU, DataLoader chỉ còn việc đẩy tensor `uint8` 32×32 từ RAM lên GPU nên CPU không còn là nút thắt.
- Việc tăng `num_workers` từ `2` lên `8` trên VM Colab làm tăng chi phí fork/IPC, tranh chấp CPU scheduling và làm chậm cả train (`2,383 → 2,331 img/s`) lẫn infer (`21,642 → 19,394 img/s`), đồng thời tăng `cold` từ `0.4s` lên `0.5s`.
