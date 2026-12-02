# S2 Findings · Song song, Sharding và Autoscale

Nguồn số liệu: [`results/s2.json`](../../results/s2.json), dự đoán ban đầu: [`predictions.yaml`](./predictions.yaml) (`n_workers = 8`).

## 1. Dự đoán vs Thực đo (Matrix 12 ô, `n = 8`)

| Workload | Bản chất | Threads (dự đoán / đo) | Processes (dự đoán / đo) | Async (dự đoán / đo) | Giải thích |
| --- | --- | --- | --- | --- | --- |
| `w1_route_cost` | Python thuần, giữ GIL | `0.9×` / `1.00×` (4.98s) | `5.5×` / `4.06×` (1.23s) | `1.0×` / `1.10×` (4.52s) | Khớp xu hướng: GIL khóa threads và async; processes vượt GIL nhưng thực tế chỉ đạt `4.06×` (thấp hơn `5.5×` dự đoán) do chi phí `spawn` trên Windows và phần tuần tự. |
| `w2_checksum` | `hashlib.sha256` C nhả GIL | `5.5×` / `7.68×` (1.20s) | `5.0×` / `5.51×` (1.67s) | `1.0×` / `1.01×` (9.14s) | Threads đạt `7.68×` (cao hơn `5.5×` dự đoán) vì thư viện C nhả GIL hoàn toàn và không tốn chi phí spawn process; processes chậm hơn threads vì tốn khởi tạo process. |
| `w3_remote_call` | Socket IO (~60 ms) | `7.5×` / `8.17×` (0.90s) | `4.0×` / `5.71×` (1.29s) | `7.8×` / `7.94×` (0.93s) | Khớp rất sát: `threads` (`8.17×`) và `async` (`7.94×`) đều tận dụng tốt 8 tác vụ chờ IO đồng thời với overhead rất thấp. |

## 2. Scaling `w1` theo số process và Định luật Amdahl
Số đo `scale_w1_processes.json`:
- `n = 1`: `5.28s` (`S = 1.00×`, `eff = 100%`)
- `n = 2`: `3.08s` (`S = 1.72×`, `eff = 86%`)
- `n = 4`: `1.89s` (`S = 2.79×`, `eff = 70%`)
- `n = 8`: `1.24s` (`S = 4.25×`, `eff = 53%`)

Áp dụng công thức Amdahl $S(n) = \frac{1}{s + \frac{1 - s}{n}}$ tại `n = 8` (`S = 4.25`):
$$s = \frac{\frac{1}{4.25} - \frac{1}{8}}{1 - \frac{1}{8}} \approx 0.126 \text{ (khoảng } 12.6\% \text{ phần không song song được / overhead spawn & IPC)}.$$

## 3. Sharding (`lab/s2/shard.py`)
- Dùng toàn bộ `parcel_id` làm `shard_key` (thay vì tiền tố depot) và `hashlib.blake2b` xác định (thay vì `hash()` ngẫu nhiên theo `PYTHONHASHSEED` giữa các process `spawn`).
- Kết quả trên `6,000` kiện / `4` processes: `processed once = 6000`, `duplicates = 0`, `missing = 0`, `imbalance = 1.03×` (`≤ 1.25×`).

## 4. So sánh Autoscale: `policy=cpu` vs `policy=queue`
Với `T_cold = 0.40s` lấy từ `results/s1.json` (trace seed `1815`):

| Policy | `p95 wait` (s) | `worker-seconds` | Nhận xét |
| --- | ---: | ---: | --- |
| `cpu` (HPA theo CPU) | `114.0s` | `196` | CPU worker trong mô phỏng chỉ quanh 9–15% khi chờ IO nên `policy_cpu` không scale lên, dẫn đến hàng đợi ứ đọng tới `946` task và `p95 wait = 114.0s`. |
| `queue` (`policy_queue`) | **`4.0s`** | `245` | Scale trực tiếp theo `waiting + running` trên chu kỳ `DECIDE_EVERY = 5s`, bỏ qua micro-burst ngắn hơn `cold_s` và giữ hysteresis `10s`, giảm `p95 wait` **28.5×** (`114.0s → 4.0s`) chỉ với thêm `49` worker-seconds. |
