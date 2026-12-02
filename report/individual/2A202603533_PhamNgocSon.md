# Báo cáo cá nhân · Lab 17

## 1. Thông tin học viên

- **Họ và tên:** Phạm Ngọc Sơn
- **MSSV:** `2A202603533` (khai báo trong [`submission/student.txt`](../../submission/student.txt))
- **Lớp:** K5-L3 · G01
- **Link repo bài nộp:** `K5-L3L4-Track2-DAY17-PhamNgocSon-2A202603533-GPU-Platform`
- **Môi trường S1 và laptop S2:**
  - **S1:** Google Colab **Tesla T4** (15,360 MiB VRAM, CUDA `13.0`, PyTorch `2.14.1+cu130`).
  - **S2/S3:** Laptop Windows 10 AMD64, Python `3.13.17`, `numpy 2.5.4`, `PyYAML 6.0.3`.
- **Nguồn S1:** Số đo GPU thật trên Google Colab Tesla T4 ([`results/s1.json`](../../results/s1.json), `valid: true`).

## 2. Tóm tắt cách làm

1. **CP1:** Khai báo `submission/student.txt` (`2A202603533`), chạy `check local` trên laptop và `check env` + `s1 data` trên Colab Tesla T4.
2. **S1 (1 GPU):** Chạy `baseline` + `profile` để xác định nút thắt (`waiting for data = 6.3 ms`, `move+compute = 17.4 ms` với `batch=16`), sau đó tối ưu từng bước trên `lab/s1/pipeline.py` (`batch128` → `workers2-pin` → `gpu-preproc-amp` → `workers8-nohelp`), đạt `21,642 img/s` infer (`12.09×` baseline).
3. **S2 (Cụm trên laptop):** Ghi và lưu `submission/s2/predictions.yaml` (`n_workers = 8`) **trước** khi đo `matrix`; sửa `demo_spawn.py`, `executors.py` (`_apply`, `run_async`), `shard.py` (`parcel_id` + `blake2b`), `policy.py` (`policy_queue`); chạy đủ `spawn`, `matrix`, `scale`, `shard`, `autoscale` (`cpu` vs `queue`) và `export`.
4. **S3 (Scale 100×):** Thiết kế hệ thống `Parcel Vision Classifier (100x Scale)` dẫn số liệu thật từ `results/s1.json` và `results/s2.json`, đạt `19/19 checks pass` trên `s3 check`.

## 3. Kết quả và bằng chứng

### S1 — GPU

- Tài liệu: [`STACK.md`](../../submission/s1/STACK.md) · [`OPTIMISE.md`](../../submission/s1/OPTIMISE.md) · [`results/s1.json`](../../results/s1.json)
- Raw benchmarks: [`bench_baseline.json`](../../results/s1/bench_baseline.json), [`profile_baseline_summary.json`](../../results/s1/profile_baseline_summary.json), [`bench_batch128.json`](../../results/s1/bench_batch128.json), [`bench_workers2-pin.json`](../../results/s1/bench_workers2-pin.json), [`bench_gpu-preproc-amp.json`](../../results/s1/bench_gpu-preproc-amp.json), [`bench_workers8-nohelp.json`](../../results/s1/bench_workers8-nohelp.json).
- Tag được export: `gpu-preproc-amp` (`2,383 img/s` train = `3.14×`; `21,642 img/s` infer = `12.09×`, `p95 = 9.41 ms`, `T_cold = 0.40s`).
- Thay đổi không giúp ích: `workers8-nohelp` (tăng `num_workers` từ `2` lên `8` khi tiền xử lý đã ở trên GPU làm giảm train từ `2,383 → 2,331 img/s` và infer từ `21,642 → 19,394 img/s` do overhead fork/IPC).

### S2 — Cụm worker

- Tài liệu: [`predictions.yaml`](../../submission/s2/predictions.yaml) · [`FINDINGS.md`](../../submission/s2/FINDINGS.md) · [`results/s2.json`](../../results/s2.json)
- `spawn`: [`demo_spawn.py`](../../lab/s2/demo_spawn.py) chạy sạch trên Windows `spawn`.
- `matrix` (`n = 8`): `w1` `processes` đạt `4.06×` (`threads 1.00×` do GIL); `w2` `threads` đạt `7.68×` (`hashlib` nhả GIL); `w3` `threads` đạt `8.17×`, `async` đạt `7.94×`.
- `scale` (`w1`, `processes`): `1→2→4→8` đạt `1.00× → 1.72× → 2.79× → 4.25×` (Amdahl $s \approx 12.6\%$).
- `shard`: `6,000` kiện qua `4` processes không mất/trùng, `imbalance = 1.03×`.
- `autoscale` (với `T_cold = 0.40s` từ S1): `policy=cpu` có `p95 wait = 114.0s` (`196` worker-s) so với `policy=queue` có `p95 wait = 4.0s` (`245` worker-s).

### S3 — Thiết kế scale

- Tài liệu: [`design.yaml`](../../submission/s3/design.yaml) · [`DESIGN.md`](../../submission/s3/DESIGN.md) · Manifests: [`01-gateway-deployment.yaml`](../../submission/s3/manifests/01-gateway-deployment.yaml), [`02-gpu-inference-and-hpa.yaml`](../../submission/s3/manifests/02-gpu-inference-and-hpa.yaml).
- Ứng dụng: `Parcel Vision Classifier (100x Scale)` (`2,000` RPS peak, SLO `p95 <= 250 ms`), trả lời đủ 8 câu hỏi trong `DESIGN.md` và đạt `19/19 checks` ở `python run.py s3 check`.

## 4. Quyết định kỹ thuật

- **Chuyển resize/normalize từ CPU PIL sang GPU (`F.interpolate` + AMP FP16):** Kết hợp với `BATCH_SIZE=128`, `INFER_BATCH=256`, đưa tốc độ inference từ `1,790` lên `21,642 img/s` (`12.09×`) trong khi giữ nguyên `agreement >= 0.98`.
- **Con số bảo vệ trong vấn đáp:** `X_gpu_img_s = 21,642.5 img/s` (đo trực tiếp từ `bench_gpu-preproc-amp.json` trên Tesla T4 với `INFER_BATCH = 256`, đơn vị ảnh/giây). Nếu `peak_rps` tăng từ `2,000` lên `20,000` RPS (10×), số replica GPU cần thiết theo công thức $\lceil \lambda / (X \cdot \rho) \rceil$ với $\rho = 0.7$ sẽ tăng từ `1` lên $\lceil 20000 / (21642.5 \times 0.7) \rceil = 2$ T4 GPUs.

## 5. Khó khăn và cách xử lý

- Khi kết nối Colab từ extension VS Code ban đầu gặp runtime CPU-only (`nvidia-smi: command not found`) và giới hạn số server đồng thời; đã gỡ bớt server cũ, kết nối lại runtime **Tesla T4** và chạy lại đầy đủ.
- Khi chạy lại Cell 4 sau khi đã ghi đè `pipeline.py` sang `gpu-preproc-amp`, `profile` báo lỗi `ByteTensor` vs `FloatTensor` do `profile` gọi thẳng `model(x)` ở FP32; đã giữ nguyên `bench_baseline.json` và `profile_baseline_summary.json` từ lượt chạy baseline sạch ban đầu.

## 6. Tự đánh giá

- `python run.py status`: `14/14` mục hoàn thành.
- `python run.py s3 check`: `19/19 checks pass`.
- `python run.py grade`: điểm script ước tính là phần tự kiểm công khai (điểm chính thức gồm seed ẩn và 33 điểm TA + vấn đáp 2 phút).
- **Công cụ AI đã dùng:** Sử dụng trợ lý AI trong VS Code để hỗ trợ kiểm tra lỗi môi trường Windows/Colab, viết khung script tối ưu và tổng hợp số liệu từ JSON kết quả; toàn bộ phép đo S1 (Colab Tesla T4) và S2 (laptop CPU) đều được chạy và xác minh thực tế.

## 7. Tài liệu tham khảo

- Tài liệu hướng dẫn chính thức trong repo: `docs/setup.md`, `docs/s1-gpu.md`, `docs/s2-cluster.md`, `docs/s3-design.md`, `CHECKPOINTS.md`, `RUBRIC.md`, `RULES.md`.
