# Parcel Vision Classifier (100x Scale)

> Số liệu S1 (`X_gpu_img_s = 21642.5 img/s`, `p95 = 9.41 ms`, `T_cold_s = 0.40s`) lấy trực tiếp từ `results/s1.json` (Tesla T4 Colab, `gpu-preproc-amp`). Số liệu S2 (`queue_policy_p95_wait_s = 4.0s`, `cpu_policy_p95_wait_s = 114.0s`) lấy trực tiếp từ `results/s2.json`.

## 1. Ứng dụng và tải
- **Ứng dụng:** Phân loại ảnh kiện hàng theo thời gian thực cho 100 trạm phân loại LogiX-VN.
- **Tải giả định:** Giờ cao điểm mỗi trạm xử lý 20 kiện/giây → `peak_rps = 2000` RPS; trung bình `500` RPS (`peak_to_avg = 4.0`). SLO `p95 <= 250 ms`.

## 2. Nút thắt nằm ở đâu, và bạn biết bằng cách nào
- Ở tầng **Gateway**, công việc chủ yếu là IO (nhận ảnh, validate, đẩy vào hàng đợi/gọi inference) — tương ứng `w3_remote_call` trong S2 (IO-bound, `threads` đạt `8.17×` và `async` đạt `7.94×` trên 8 worker).
- Ở tầng **Inference**, sau khi chuyển resize/normalize lên GPU và bật AMP (`gpu-preproc-amp` trong S1), throughput đạt `21642.5 img/s`, `p95 = 9.41 ms`, `T_cold = 0.40s`. Nút thắt chính khi tải vượt ngưỡng là hàng đợi trước GPU và thời gian mở thêm replica.

## 3. Sizing
- **Tầng `api-gateway` (IO):** `X = 250 RPS`, `ρ = 0.7` → `replicas_peak = ceil(2000 / (250 * 0.7)) = 12`, `replicas_min = 3`. Theo Little's Law: `L = λW = 2000 * 0.02 = 40` requests in-flight.
- **Tầng `gpu-classifier` (GPU):** `X = 21642.5 RPS` (từ S1), `ρ = 0.7` → `replicas_peak = ceil(2000 / (21642.5 * 0.7)) = 1`, `replicas_min = 1`. Theo Little's Law: `L = λW = 2000 * 0.0094 = 18.8` requests in-flight.

## 4. Kiến trúc
```text
[100 Sorting Hubs] --HTTPS--> [api-gateway (3..12 pods, IO/async)] --gRPC/Queue--> [gpu-classifier (1+ T4 pods)]
                                                                                           ^
                                                         [Queue-depth Autoscaler (KEDA)] --+
```

## 5. GPU: loại nào, bao nhiêu, chia sẻ thế nào
- Dùng **NVIDIA T4 (16 GB VRAM)**, **1 GPU dedicated** cho mỗi replica `gpu-classifier` (`replicas_peak = 1` ở tải 2000 RPS, có thể scale thêm replica dự phòng khi burst). Chọn `dedicated` để giữ `p95 = 9.41 ms` ổn định với `batch = 256`.
- Tín hiệu scale chọn **`queue_depth`** thay vì `cpu`, vì kết quả S2 cho thấy `policy=queue` giảm `p95 wait` từ `114.0s` (CPU) xuống còn `4.0s`.

## 6. Manifest
Đặt trong `submission/s3/manifests/`:
- `01-gateway-deployment.yaml`: Deployment + HPA cho `api-gateway`.
- `02-gpu-inference-and-hpa.yaml`: Deployment GPU T4 (readinessProbe `/healthz`, `nvidia.com/gpu: 1`) + ScaledObject scale theo `queue_depth`.

## 7. Khi nó hỏng
1. **Traffic spike vượt dung lượng 1 T4 khi pod khởi động lại:** Giám sát `queue_depth > 5000` / `p95 wait > 5s`; scale thêm replica T4 thứ 2 theo `queue_depth` và trả `429 Retry-After` khi quá tải.
2. **Ảnh lỗi/quá lớn làm crash worker:** Validate kích thước (`<= 5 MB`) và MIME tại `api-gateway` trước khi đưa vào queue, đẩy payload lỗi vào DLQ.
3. **Treo CUDA / lỗi ECC trên node GPU:** `readinessProbe` (`/healthz`) cắt traffic khỏi pod lỗi, node problem detector cordon và thay node.

## 8. Chi phí và một phương án rẻ hơn
- **Chi phí:** 1 T4 on-demand (`$0.526/h`), `24 GPU-h/ngày` (`~$12.62/ngày`) phục vụ trung bình `43.2M requests/ngày` → `~$0.00029 / 1k requests`.
- **Phương án rẻ hơn:** Dùng **Spot/Preemptible T4** (~`$0.16/h`, giảm ~70% chi phí) cho các replica burst hoặc chuyển sang GPU nhỏ hơn / CPU inference nếu lưu lượng ban đêm thấp.
