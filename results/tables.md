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

## E3b — Điền câu Kiều với random/low-confidence remasking

| Hướng | Chế độ | Bước | NFE | Cách che | Exact match % ↑ | Char accuracy % ↑ |
|---|---|---|---|---|---|---|
| ngược | tự do | 5 | 5.0 | low_confidence | 28.1 | 81.2 |
| ngược | tự do | 5 | 5.0 | random | 1.0 | 55.3 |
| ngược | tự do | 10 | 10.0 | low_confidence | 68.9 | 92.2 |
| ngược | tự do | 10 | 10.0 | random | 3.3 | 56.2 |
| ngược | tự do | 20 | 20.0 | low_confidence | 88.0 | 96.5 |
| ngược | tự do | 20 | 20.0 | random | 4.3 | 55.8 |
| ngược | tự do | 40 | 40.0 | low_confidence | 92.7 | 97.3 |
| ngược | tự do | 40 | 40.0 | random | 6.3 | 55.8 |
| ngược | biết độ dài | 5 | 5.0 | low_confidence | 35.6 | 84.6 |
| ngược | biết độ dài | 5 | 5.0 | random | 1.3 | 58.7 |
| ngược | biết độ dài | 10 | 10.0 | low_confidence | 67.9 | 92.6 |
| ngược | biết độ dài | 10 | 10.0 | random | 2.5 | 58.4 |
| ngược | biết độ dài | 20 | 20.0 | low_confidence | 84.5 | 95.2 |
| ngược | biết độ dài | 20 | 20.0 | random | 3.9 | 60.1 |
| ngược | biết độ dài | 40 | 30.0 | low_confidence | 91.5 | 97.0 |
| ngược | biết độ dài | 40 | 30.0 | random | 5.9 | 60.6 |
| xuôi | tự do | 5 | 5.0 | low_confidence | 38.3 | 83.3 |
| xuôi | tự do | 5 | 5.0 | random | 4.6 | 58.5 |
| xuôi | tự do | 10 | 10.0 | low_confidence | 61.7 | 90.2 |
| xuôi | tự do | 10 | 10.0 | random | 7.3 | 60.6 |
| xuôi | tự do | 20 | 20.0 | low_confidence | 75.7 | 91.6 |
| xuôi | tự do | 20 | 20.0 | random | 11.0 | 61.9 |
| xuôi | tự do | 40 | 40.0 | low_confidence | 82.2 | 94.3 |
| xuôi | tự do | 40 | 40.0 | random | 10.8 | 62.2 |
| xuôi | biết độ dài | 5 | 5.0 | low_confidence | 55.1 | 90.8 |
| xuôi | biết độ dài | 5 | 5.0 | random | 10.7 | 76.0 |
| xuôi | biết độ dài | 10 | 10.0 | low_confidence | 75.2 | 94.5 |
| xuôi | biết độ dài | 10 | 10.0 | random | 19.2 | 78.3 |
| xuôi | biết độ dài | 20 | 20.0 | low_confidence | 83.2 | 95.7 |
| xuôi | biết độ dài | 20 | 20.0 | random | 23.0 | 78.3 |
| xuôi | biết độ dài | 40 | 29.9 | low_confidence | 86.5 | 96.2 |
| xuôi | biết độ dài | 40 | 29.9 | random | 26.7 | 79.1 |
