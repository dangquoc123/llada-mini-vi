# llada-mini-vi — Tái lập thu nhỏ LLaDA trên tiếng Việt

| | |
|---|---|
| **Học phần** | Các hệ thống thông minh |
| **Lớp học phần** | 102410026102210 |
| **Nhóm** | 19 |
| **Đề tài (bài báo nâng cao)** | Nie et al., *Large Language Diffusion Models* (LLaDA), 2025 — [arXiv:2502.09992](https://arxiv.org/abs/2502.09992) |
| **Bài báo cơ sở** | Austin et al., *Structured Denoising Diffusion Models in Discrete State-Spaces* (D3PM), NeurIPS 2021 — [arXiv:2107.03006](https://arxiv.org/abs/2107.03006) |

**Thành viên nhóm**

| STT | Họ tên | MSSV | id |
|---|---|---|---|
| 1 | Đặng Toàn Quốc | 102220080 | dangquoc123 |
| 2 | Lê Anh Vũ | 102220134 | anhvu2704 |
| 3 | Lê Thanh Khiêm | 102220111 | LionKK020204 |

Cài đặt lại MDM theo LLaDA cùng một ARM đối chứng (cùng kiến trúc, chỉ khác mặt nạ chú ý), chạy ở cỡ
1–18 triệu tham số trên tiếng Việt mức ký tự, huấn luyện trên Mac M4 (PyTorch MPS).

| Thí nghiệm | Ứng với LLaDA | Thiết lập của nhóm |
|---|---|---|
| E1 — mở rộng quy mô | Hình 3 | 4 cỡ MDM/ARM trên Wikipedia, đo NLL (bit/ký tự) |
| E2 — lời nguyền đảo ngược | Bảng 4 | Truyện Kiều, hỏi câu sau / câu trước |
| E3 — lấy mẫu | Bảng 9, Hình 5 | viết tiếp Wikipedia; E3b: điền câu Kiều |

## Cài đặt

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_core.py
```

## Dữ liệu và checkpoint

Repo chỉ chứa mã, kết quả và phần dữ liệu Truyện Kiều. Corpus Wikipedia và checkpoint để ở mục
**Releases** của repo; tải về rồi giải nén ngay tại thư mục gốc:

| Tệp | Nội dung | Cần cho |
|---|---|---|
| `llada-mini-vi-data.zip` (11 MB) | `data/wiki_vi_clean.txt.gz` + dữ liệu Kiều | E1, E3 |
| `llada-mini-vi-ckpt-kieu400.zip` (142 MB) | `ckpt/kieu400_{mdm,arm}_m.pt` | demo web, E2b, E3b |
| `llada-mini-vi-ckpt-wiki-l.zip` (391 MB) | `ckpt/wiki_{mdm,arm}_l.pt` | demo `--wiki`, E3 |

```bash
unzip llada-mini-vi-data.zip
python scripts/prepare_wiki.py --from_gz data/wiki_vi_clean.txt.gz
```

Nguồn gốc:

- **Wikipedia tiếng Việt** (CC BY-SA 4.0): dump [dumps.wikimedia.org/viwiki](https://dumps.wikimedia.org/viwiki/)
  ([viwiki-latest-pages-articles.xml.bz2](https://dumps.wikimedia.org/viwiki/latest/viwiki-latest-pages-articles.xml.bz2)),
  tải tháng 8/2026. Lấy 30 triệu ký tự, làm sạch kiểu text8. Dump "latest" thay đổi theo thời gian, các số
  liệu trong báo cáo dùng bản đã làm sạch ở trên.
- **Truyện Kiều** (Nguyễn Du, phạm vi công cộng): [vi.wikisource.org](https://vi.wikisource.org/wiki/Truy%E1%BB%87n_Ki%E1%BB%81u),
  tải 02/12/2026, 3.254 câu trong `data/kieu_raw.txt`.

## Chạy thí nghiệm

```bash
python scripts/launch.py scripts/run_e1.sh           # E1 + E3, chạy nền, log ở results/run_e1.log
python scripts/prepare_kieu.py data/kieu_raw.txt --n_lines 800 --out kieu400
python scripts/launch.py scripts/run_e2_kieu400.sh   # E2 (Kiều-400)
python scripts/exp_infill.py --data kieu400           # E2b
python scripts/exp_reverse_errors.py --data kieu400   # E2c
python scripts/exp_infill_remask.py                   # E3b
python scripts/make_figures.py                        # figures/, results/tables.md
```

Đã có checkpoint thì bỏ qua bước huấn luyện, chạy thẳng `eval_nll.py`, `exp_sampling.py`,
`exp_reversal.py --data kieu400` và các lệnh còn lại.

Huấn luyện riêng một mô hình:

```bash
python scripts/train.py --kind mdm --size m --task wiki --steps 6000
python scripts/train.py --kind arm --size m --task wiki --steps 6000
```

## Demo

```bash
python demo_web/server.py      # http://localhost:8765
```

- **Thí nghiệm**: chọn cặp câu, che câu trên hoặc dưới, xem MDM mở từng ô; so với ARM và với hỏi bằng câu lệnh.
- **Tự điền**: gõ một câu, MDM đoán câu đứng trước hoặc sau.

Bản dòng lệnh:

```bash
python scripts/demo.py --pair 0 --trace --every 8
python scripts/demo.py --wiki "việt nam là một quốc gia nằm ở" --remasking low_confidence
```

## Kết quả chính

| | Kết quả |
|---|---|
| E1 | MDM kém ARM khoảng 0,6 bit/ký tự ở cả 4 cỡ |
| E2 | hỏi ngược bằng câu lệnh: MDM 0%, ARM 0% |
| E2b | điền chỗ trống: MDM khôi phục câu trước 92,7% |
| E3 | viết tự do: che lại ngẫu nhiên tốt hơn độ tin thấp ở 8–32 bước |
| E3b | điền câu Kiều: độ tin thấp 92,7%, ngẫu nhiên 6,3% |

Bảng đầy đủ ở `results/tables.md`, hình ở `figures/`.

## Cấu trúc

| Tệp | Nội dung |
|---|---|
| `lladamini/vocab.py` | bảng ký hiệu mức ký tự |
| `lladamini/model.py` | Transformer dùng chung cho MDM và ARM |
| `lladamini/mdm.py` | mất mát, cận NLL, lấy mẫu của LLaDA |
| `lladamini/arm.py` | ARM đối chứng |
| `lladamini/data.py` | lô dữ liệu Wikipedia và Truyện Kiều |
| `scripts/` | chuẩn bị dữ liệu, huấn luyện, thí nghiệm, vẽ hình |
| `demo_web/` | giao diện demo |
| `tests/test_core.py` | kiểm tra lõi |

## Trích dẫn

```
@article{nie2025llada, title={Large Language Diffusion Models}, author={Nie, Shen and Zhu, Fengqi and You, Zebin and
  Zhang, Xiaolu and Ou, Jingyang and Hu, Jun and Zhou, Jun and Lin, Yankai and Wen, Ji-Rong and Li, Chongxuan},
  journal={arXiv preprint arXiv:2502.09992}, year={2025}}
```

Thuật toán lấy mẫu tham khảo `generate.py` của [ML-GSAI/LLaDA](https://github.com/ML-GSAI/LLaDA) (MIT).
