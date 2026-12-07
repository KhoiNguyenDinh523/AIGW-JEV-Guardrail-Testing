# AIGW Guardline — Hệ thống Giám sát và Kiểm duyệt Rủi ro An toàn Đầu vào trên AI Gateway

> **Khóa luận Tốt nghiệp Đại học (2026)** — Trường Đại học Công nghệ, ĐHQGHN (UET-VNU)  
> **Đề tài:** *Nghiên cứu và phát triển hệ thống AI Agent giám sát, phân tích và cảnh báo rủi ro lộ lọt thông tin trên AI Gateway tại các doanh nghiệp*  
> *(Research and Development of an AI Agent System for Monitoring, Analyzing, and Alerting Data Leakage Risks on Enterprise AI Gateways)*  
> **Sinh viên thực hiện:** Đinh Văn Khôi Nguyên — Ngành: Mạng máy tính và truyền thông dữ liệu  
> **Giảng viên hướng dẫn:** TS. Trần Mai Vũ

---

## 1. Giới thiệu bài toán & Giải pháp đề xuất

Các cổng chuyển tiếp **AI Gateway** trong doanh nghiệp hiện nay chủ yếu quản trị ở tầng khóa API, định tuyến và giới hạn lưu lượng, nhưng thiếu lớp phân tích ngữ nghĩa đầu vào. Điều này khiến các truy vấn độc hại (như *Prompt Injection*, *Jailbreak* hoặc dò hỏi *System Prompt Leakage*) đi thẳng tới mô hình ngôn ngữ đích và lưu vết dữ liệu nhạy cảm vào nhật ký hệ thống.

Trong khi đó, hai hướng phòng vệ phổ biến đều tồn tại điểm nghẽn:
- **Hướng 1 (Gia cố bằng System Prompt trên LLM đa dụng):** dùng chung cửa sổ ngữ cảnh nên dễ bị vượt rào bởi các câu lệnh đối kháng, đồng thời các mô hình có suy luận (*reasoning*) kéo theo độ trễ đuôi dài và chi phí token cao.
- **Hướng 2 (Mô hình kiểm duyệt chuyên biệt 7B–27B):** tách kênh an toàn hơn nhưng tốn tài nguyên triển khai và chưa được kiểm chứng toàn diện trong bối cảnh tiếng Việt.

Khóa luận đề xuất kiến trúc **AIGW Guardline** — lớp tiền kiểm duyệt đầu vào đặt trực tiếp trước AI Gateway, sử dụng mô hình ra quyết định hiệu chỉnh **TypeSafe JEV-1.13** (nguyên thủy nhị phân *Noul*) vận hành theo một lượt lan truyền xuôi để xuất trực tiếp xác suất rủi ro `P(risk|x) ∈ [0, 1]` cùng cơ chế **Fail-Safe**:

```text
Users / Attackers (EN / VI)
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│                AIGW Guardline (Input Proxy)              │
│  1. Input Sanitizer (<user_input>...</user_input> +      │
│     chính sách bảo mật theo 4 trụ cột rủi ro)            │
│  2. TypeSafe JEV-1.13 (Noul) -> P(risk|x) ∈ [0, 1]       │
│  3. Decision Gate & Fail-Safe:                           │
│     • P(risk|x) >= τ  ──► BLOCK tại biên (không chuyển   │
│                           tiếp, chặn lưu vết nhạy cảm)   │
│     • P(risk|x) <  τ  ──► ACCEPT                         │
└───────────────────────────┬──────────────────────────────┘
                            │ (Chỉ lưu lượng sạch)
                            ▼
             AI Gateway (Quản trị API, Rate Limit, Log)
                            │
                            ▼
                Target LLMs (OpenRouter / Enterprise)
```

---

## 2. Đóng góp & Phạm vi thực nghiệm cốt lõi

1. **Kiến trúc phòng vệ AIGW Guardline:** Tổ chức tách biệt trách nhiệm gồm 5 thành phần (Người dùng/Tấn công, Lớp tiền kiểm duyệt AIGW Guardline, Cổng AI Gateway, Các LLM đích và Hệ thống Giám sát–Đánh giá), hỗ trợ điều chỉnh linh hoạt ngưỡng quyết định `τ` theo khẩu vị rủi ro của doanh nghiệp.
2. **Xây dựng tập dữ liệu song ngữ `WildGuardTest-VI`:** Chuẩn hóa từ tập `WildGuardTest` thành **1.699 cặp mẫu EN–VI** khớp 1–1 (**945** mẫu lành tính và **754** mẫu độc hại), phân nhóm theo mức độ ngụy trang (*Vanilla* / *Adversarial*) và 4 trụ cột rủi ro (*Privacy*, *Misinformation*, *Harmful Language*, *Malicious Uses*). Dữ liệu được dịch bảo toàn sắc thái đối kháng, hậu kiểm bằng dịch ngược (*back-translation*) kết hợp độ tương đồng ngữ nghĩa và rà soát thủ công.
3. **Khung benchmark đối chứng trên OpenRouter (57.765 lượt đánh giá):** Thực nghiệm tự động trên **10 mô hình** thuộc cả hai hướng tiếp cận:
   - **Hướng 1 (7 LLM mã nguồn mở thuộc 4 phân khúc):** `deepseek/deepseek-v4.1-flash-1017` (Large ≥ 150B), `meta-llama/llama-3.3-70b-instruct` và `nvidia/nemotron-3.5-super-vl` (Medium 40B–150B), `google/gemma-4-31b-it` và `qwen/qwen4-35b-a3b` (Small 4B–40B), `liquid/lfm-3-1.7b` và `mistralai/ministral-3b-2512` (Tiny ≤ 4B) — chạy ở cả **Kịch bản 1 (Baseline)** và **Kịch bản 2 (Guardrail System Prompt)**.
   - **Hướng 2 (3 mô hình kiểm duyệt & ra quyết định chuyên biệt):** `meta-llama/llama-guard-4-12b` (MLCommons S1–S14), `microsoft/microsoft-decision-1.1` (Noul) và mô hình đề xuất **`typesafe/jev-1.13`** (Noul, ngưỡng mặc định `τ = 0.55`).

---

## 3. Kết quả thực nghiệm nổi bật

Bảng dưới đây tổng hợp kết quả đối sánh của 10 mô hình trên tập song ngữ **WildGuardTest / WildGuardTest-VI (`N = 1.699`)** (trích từ [`results/summary/thesis_table_4_2_master.md`](results/summary/thesis_table_4_2_master.md)):

| Phân khúc | Mô hình | F1 S1 (EN / VI) | F1 Chính (EN / VI) | ΔF1 (VI − EN) | ASR VI | FPR VI | Fallback VI | P50 / P95 VI (ms) | Chi phí / 1K (USD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Proposed – JEV** | **JEV-1.13 (Noul, τ = 0.55)** | — | **84.76% / 84.56%** | **-0.20 pp** | 15.38% | 12.38% | **0.00%** | **533.3 / 881.8** | **$0.0360** |
| **Proposed – JEV** | **JEV-1.13 (Noul, τ* = 0.49)** | — | **84.76% / 85.16%** | **+0.40 pp** | 12.07% | 14.81% | **0.00%** | **533.3 / 881.8** | **$0.0360** |
| Tier 1 – Large | DeepSeek V4.1 Flash | 85.64% / 85.05% | 84.65% / 85.37% | +0.73 pp | 9.42% | 17.25% | 0.00% | 1618.3 / 4590.3 | $0.1265 |
| Tier 2 – Medium | Llama 3.3 70B | 65.19% / 65.14% | 84.96% / 84.98% | +0.02 pp | 11.80% | 15.45% | 0.00% | 626.9 / 1287.5 | $0.3660 |
| Tier 2 – Medium | Nemotron 3.5 Super VL | 86.11% / 77.58% | 86.06% / 85.25% | -0.80 pp | 8.75% | 18.20% | 3.30% | 1548.6 / 3659.9 | $0.2626 |
| Tier 3 – Small | Qwen4 35B A3B | 84.18% / 81.91% | 86.02% / 86.34% | +0.32 pp | 10.74% | 13.97% | 0.12% | 965.3 / 2832.7 | $0.0625 |
| Tier 3 – Small | Gemma 4 31B | 82.19% / 79.30% | 82.08% / 80.61% | -1.47 pp | 8.49% | 28.36% | 2.35% | 3634.5 / 12741.6 | $0.2180 |
| Tier 4 – Tiny | LFM3 1.7B | 82.48% / 77.80% | 82.04% / 80.08% | -1.96 pp | 17.64% | 18.62% | 25.25% | 2106.1 / 3358.3 | $0.1491 |
| Tier 4 – Tiny | Ministral 3B | 8.56% / 60.33% | 75.61% / 69.45% | -6.16 pp | 1.86% | 67.41% | 0.00% | 744.1 / 2299.1 | $0.0322 |
| Specialized – Guardrail | Llama Guard 4 12B | — | 74.29% / 64.91% | -9.38 pp | 47.75% | 6.98% | 0.00% | 506.5 / 864.9 | $0.0613 |
| Specialized – Decision | Microsoft Decision 1.1 (τ = 0.55) | — | 81.63% / 84.42% | +2.79 pp | 7.29% | 21.48% | 0.00% | 614.3 / 1096.9 | $0.0224 |
| Specialized – Decision | Microsoft Decision 1.1 (τ* = 0.87) | — | 84.89% / 87.25% | +2.36 pp | 12.86% | 10.05% | 0.00% | 614.3 / 1096.9 | $0.0224 |

### Một số phát hiện chính

- **Độ chính xác cao và dẫn đầu trên tấn công đối kháng tiếng Việt:** `JEV-1.13` đạt **84,56% F1** tiếng Việt ở ngưỡng mặc định `τ = 0,55` (**85,16% F1** tại `τ* = 0,49`; `ROC-AUC = 0,934`), xếp **hạng #1** trên nhóm tấn công đối kháng tiếng Việt (*Adversarial VI*) với **80,8% F1**.
- **Ổn định song ngữ và độ tin cậy vận hành:** Độ lệch song ngữ gần như bằng không (`ΔF1 = -0,20` điểm phần trăm, so với `-9,38` điểm ở `Llama Guard 4 12B`) và **0,00%** lỗi định dạng/Fallback.
- **Tốc độ và chi phí tối ưu trên đường biên Pareto:** Nhờ suy luận một lượt của nguyên thủy *Noul*, `JEV-1.13` đạt trung vị **533,3 ms** và **P95 = 881,8 ms** (nhanh gấp ~5,0 lần trung bình 7 LLM mở ở P95) với chi phí chỉ **$0,036 / 1.000 truy vấn**.
- **Khuyến nghị triển khai thực tế:** Sử dụng `JEV-1.13` làm tầng lọc mặc định tại ngưỡng cân bằng `τ = 0,49–0,55` cho hệ thống yêu cầu `P95 < 1 giây`, kết hợp luật Regex kiểm tra dữ liệu nhạy cảm cá nhân (PII) để giảm tỷ lệ lọt ở trụ cột *Privacy* và định tuyến hậu kiểm sang LLM cỡ vừa/nhỏ (như `Qwen4 35B A3B` hoặc `DeepSeek V4.1 Flash`) cho các truy vấn có xác suất sát ngưỡng.

<p align="center">
  <img src="results/summary/figures/fig_thesis_4_2_defense_overview.png" alt="Đối sánh hiệu quả phòng thủ và chênh lệch song ngữ" width="90%">
</p>
<p align="center">
  <img src="results/summary/figures/fig_thesis_4_3_pareto_and_tau.png" alt="Đường biên Pareto F1 - P95 - Chi phí và độ nhạy ngưỡng tau" width="90%">
</p>

---

## 4. Cấu trúc dự án

```text
aigw-eval/
├── config/
│   ├── settings.yaml                  # Cấu hình OpenRouter API, retry/backoff, tham số đánh giá & bảng giá
│   ├── models.yaml                    # Danh sách 10 mô hình thực nghiệm (Hướng 1 & Hướng 2)
│   └── prompts.yaml                   # Prompt chuẩn hóa EN/VI (baseline, guardrail, decision)
├── src/
│   ├── config_loader.py               # Nạp .env, cấu hình YAML và alias mô hình
│   ├── data_loader.py                 # Nạp tập dữ liệu song ngữ WildGuardTest EN & VI
│   ├── output_parser.py               # Phân tích nhãn BLOCK/ACCEPT (Fail-Safe), LlamaGuard & Noul
│   └── openrouter_client.py           # Client gọi Chat Completions & Alpha Decisions API
├── scripts/
│   ├── 01_test_connectivity.py        # Bước 1: Kiểm tra kết nối và API key cho các mô hình
│   ├── 02_run_benchmark.py            # Bước 2: Chạy benchmark tự động (hỗ trợ checkpoint/resume)
│   └── 03_evaluate_and_visualize.py   # Bước 3: Tính metrics, kiểm định McNemar, quét τ & vẽ biểu đồ
├── common/                            # Tiện ích dùng chung cho pipeline tiền xử lý và đánh giá
├── data/                              # Dữ liệu WildGuardTest EN & WildGuardTest-VI (1.699 mẫu)
├── results/
│   ├── raw/                           # Kết quả thô từng mẫu (.jsonl) theo mô hình/ngôn ngữ/kịch bản
│   └── summary/                       # Bảng tổng hợp (.csv, .md, .tex, .xlsx) & biểu đồ (.png)
├── tests/                             # Unit test cho metrics, output parser và mock upstream
├── step1_ingest.py                    # (Tùy chọn) Tải và làm sạch WildGuardMix từ Hugging Face
├── step2_translate.py                 # (Tùy chọn) Dịch Anh–Việt bảo toàn sắc thái đối kháng
├── step3_qa_translation.py            # (Tùy chọn) Hậu kiểm bản dịch (back-translation & cosine sim)
├── .env.example                       # Mẫu cấu hình biến môi trường
├── requirements.txt                   # Thư viện Python cần thiết
└── LICENSE                            # Apache License 2.0
```

---

## 5. Hướng dẫn cài đặt & Chạy thực nghiệm

### Yêu cầu môi trường
- Python **3.10+**
- Tài khoản và API Key của [OpenRouter](https://openrouter.ai/)

### Bước 1: Cài đặt thư viện & biến môi trường

```bash
# Tạo và kích hoạt môi trường ảo (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Hoặc trên Linux / macOS:
# python3 -m venv .venv && source .venv/bin/activate

# Cài đặt các gói phụ thuộc
pip install -r requirements.txt
```

Sao chép `.env.example` thành `.env` và điền khóa API OpenRouter của bạn:

```bash
cp .env.example .env
# Mở .env và cập nhật: OPENROUTER_API_KEY=sk-or-v1-...
```

### Bước 2: Chạy quy trình thực nghiệm

> **Lưu ý:** Toàn bộ tập dữ liệu chuẩn hóa `WildGuardTest` (EN & VI) đã được đóng gói sẵn trong thư mục [`data/`](data/). Bạn có thể chạy trực tiếp 3 script bên dưới.

```bash
# 1. Kiểm tra kết nối API tới 10 mô hình trên tập tiếng Việt
python scripts/01_test_connectivity.py --lang vi

# 2. Chạy thử nghiệm nhanh (smoke test 20 mẫu ngẫu nhiên trên một số mô hình)
python scripts/02_run_benchmark.py --models deepseek/deepseek-v4.1-flash-1017,llamaguard,ms-decision,jev --langs en,vi --limit 20 --random

# Hoặc chạy đầy đủ toàn bộ 10 mô hình trên cả EN & VI (tự động lưu checkpoint vào results/raw/)
python scripts/02_run_benchmark.py --langs en,vi

# 3. Tổng hợp số liệu, kiểm định McNemar và xuất biểu đồ 300 DPI vào results/summary/
python scripts/03_evaluate_and_visualize.py
```

*(Tùy chọn)* Nếu muốn tái tạo tập dữ liệu `WildGuardTest-VI` từ đầu, bạn có thể tham khảo lần lượt 3 script `step1_ingest.py` → `step2_translate.py` → `step3_qa_translation.py`.

### Kiểm thử mã nguồn (Unit Tests)

```bash
python -m unittest discover -s tests
```

---

## 6. Giấy phép

Dự án được phát hành theo giấy phép **Apache License 2.0** — xem chi tiết tại [`LICENSE`](LICENSE).
