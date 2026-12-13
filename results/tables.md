## E1 — NLL test

| Mô hình | Cỡ | Tham số | FLOPs | NLL test (bit/ký tự) |
|---|---|---|---|---|
| ARM | xs | 1.0M | 3.10e+14 | 1.865 |
| MDM (LLaDA) ≤ | xs | 1.0M | 3.10e+14 | 2.436 ± 0.008 |
| ARM | s | 2.7M | 7.83e+14 | 1.795 |
| MDM (LLaDA) ≤ | s | 2.7M | 7.83e+14 | 2.381 ± 0.005 |
| ARM | m | 6.4M | 1.90e+15 | 1.742 |
| MDM (LLaDA) ≤ | m | 6.4M | 1.90e+15 | 2.366 ± 0.010 |
| ARM | l | 17.7M | 3.48e+15 | 1.746 |
| MDM (LLaDA) ≤ | l | 17.7M | 3.48e+15 | 2.373 ± 0.006 |

## E2 — Lời nguyền đảo ngược (cặp test; bài gốc đo độ chính xác trên 496 cặp thơ)

| Thiết lập | Mô hình | Cách hỏi | Xuôi: khớp / ký tự (%) | Ngược: khớp / ký tự (%) |
|---|---|---|---|---|
| Kiều-400, 20k bước MDM | MDM (LLaDA) | câu lệnh | 21.1 / 74.9 | 0.0 / 23.2 |
| Kiều-400, 20k bước MDM | MDM (LLaDA) | điền chỗ trống (tự do) | 82.2 / 94.3 | 92.7 / 97.3 |
| Kiều-400, 20k bước MDM | MDM (LLaDA) | điền chỗ trống (biết độ dài) | 86.5 / 96.2 | 91.5 / 97.0 |
| Kiều-400, 20k bước MDM | ARM | câu lệnh | 100.0 / 100.0 | 0.0 / 17.7 |
| Kiều-400, 20k bước MDM | ARM | điền chỗ trống (tự do) | 100.0 / 100.0 | — |
| Kiều đầy đủ, 20k bước MDM | MDM (LLaDA) | câu lệnh | 0.0 / 26.3 | 0.0 / 25.8 |
| Kiều đầy đủ, 20k bước MDM | MDM (LLaDA) | điền chỗ trống (tự do) | 0.0 / 6.8 | 0.0 / 27.8 |
| Kiều đầy đủ, 20k bước MDM | MDM (LLaDA) | điền chỗ trống (biết độ dài) | 0.0 / 25.3 | 0.0 / 27.9 |
| Kiều đầy đủ, 20k bước MDM | ARM | câu lệnh | 99.6 / 99.8 | 0.0 / 18.6 |
| Kiều đầy đủ, 20k bước MDM | ARM | điền chỗ trống (tự do) | 99.4 / 99.6 | — |
| Kiều đầy đủ, 4k bước MDM | MDM (LLaDA) | câu lệnh | 0.0 / 21.8 | 0.0 / 23.0 |
| Kiều đầy đủ, 4k bước MDM | ARM | câu lệnh | 99.6 / 99.8 | 0.0 / 18.6 |
| Bài gốc, Bảng 4 | LLaDA 8B Instruct | câu lệnh | 51.8 | 45.6 |
| Bài gốc, Bảng 4 | GPT-4o | câu lệnh | 82.7 | 34.3 |
| Bài gốc, Bảng 4 | Qwen2.5-7B Instruct | câu lệnh | 75.9 | 38.0 |

## E3 — Chiến lược lấy mẫu

| Cách sinh | NFE | NLL dưới ARM ↓ | Âm tiết hợp lệ % ↑ | distinct-2 % ↑ |
|---|---|---|---|---|
| văn bản thật (test) | 0 | 1.736 | 98.1 | 99.3 |
| ARM tham lam | 64 | 0.722 | 99.9 | 84.5 |
| MDM random 1 khối 8 bước | 8 | 3.014 | 92.0 | 99.5 |
| MDM random 1 khối 16 bước | 16 | 2.484 | 96.7 | 99.1 |
| MDM random 1 khối 32 bước | 32 | 2.204 | 98.6 | 99.2 |
| MDM random 1 khối 64 bước | 64 | 2.016 | 99.9 | 98.9 |
| MDM random khối 16 8 bước | 8 | 5.663 | 85.6 | 88.1 |
| MDM random khối 16 16 bước | 16 | 3.653 | 89.8 | 98.6 |
| MDM random khối 16 32 bước | 32 | 2.574 | 95.0 | 99.5 |
| MDM random khối 16 64 bước | 64 | 2.102 | 99.8 | 99.1 |
| MDM low_confidence 1 khối 8 bước | 8 | 4.711 | 85.0 | 95.8 |
| MDM low_confidence 1 khối 16 bước | 16 | 4.112 | 87.1 | 89.6 |
| MDM low_confidence 1 khối 32 bước | 32 | 3.185 | 90.4 | 88.6 |
| MDM low_confidence 1 khối 64 bước | 64 | 1.975 | 100.0 | 45.1 |
| MDM low_confidence khối 16 8 bước | 8 | 5.882 | 81.7 | 78.6 |
| MDM low_confidence khối 16 16 bước | 16 | 4.74 | 85.2 | 96.2 |
| MDM low_confidence khối 16 32 bước | 32 | 3.313 | 86.0 | 94.3 |
| MDM low_confidence khối 16 64 bước | 64 | 1.987 | 99.9 | 75.1 |
