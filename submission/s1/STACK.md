# S1 Stack · Môi trường GPU thực thi

Nguồn: [`results/env.json`](../../results/env.json) (Google Colab runtime).

| Tầng | Thông số thực đo |
| --- | --- |
| **Phần cứng GPU** | NVIDIA **Tesla T4** (15,360 MiB VRAM, Compute Capability `7.5`, kiến trúc Turing) |
| **CPU & OS Host** | `x86_64`, 8 vCPU, `Linux 6.6.159+` |
| **NVIDIA Driver** | `580.82.07` |
| **CUDA / cuDNN** | CUDA `13.0` · cuDNN `92800` |
| **Python & PyTorch** | Python `3.13.16` · PyTorch `2.14.1+cu130` (`cuda_available: true`) |
| **Mạng & Data** | `data/cifar10k.npz` (10,000 ảnh 32×32, resize lên 64×64 trong pipeline) |
