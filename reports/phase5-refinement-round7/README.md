# GeoCERA Phase 5 — Generation Refinement Round 7: Twilight Prompt Conditioning & Seed Robustness

> **Trạng thái nghiệm thu:** Thí nghiệm exploratory độc lập trong namespace `round7`. **Baseline chính thức của GeoCERA vẫn là `R4.2`** (`configs/r42.json`). Không sửa core pipeline, `configs/base.json`, `configs/r42.json`, tài liệu kiến trúc/specs/plan/tasks hay artifact các Round trước; chưa chạy official pilot, pool hay classifier.

---

## 1. Động cơ nghiên cứu và phạm vi

Ở các vòng trước, **R4.2 — Bounded Adaptive Strength** đạt chất lượng cao trên điều kiện **C (Twilight)** đối với slot `C01` (Curacao), tạo được ánh sáng hoàng hôn vàng dịu phản chiếu lên mặt dưới đám mây mà vẫn giữ nền trời xanh tím và bảo toàn tốt các đối tượng địa lý. Tuy nhiên, trên nhiều slot C khác, prompt G1 mặc định (`Atmospheric blue hour immediately after sunset...`) thường cho nền trời tối xanh/xám đồng nhất, khó phân biệt rõ với cảnh ban ngày giảm sáng hoặc thiếu chiều sâu ánh sáng hoàng hôn.

**Round 7** kiểm chứng có kiểm soát hai câu hỏi cốt lõi trên đúng **10 slot B3 điều kiện C đã khóa (`C01–C10`)**:
1. **Prompt conditioning**: điều chỉnh condition-specific prompt (giữ nguyên hoàn toàn kiến trúc R4.2, không dùng relighting của R6/R6.1) có cải thiện khả năng sinh ánh hoàng hôn tự nhiên — đặc biệt ánh vàng dịu trên mây và tương phản ấm/lạnh — ngoài riêng `C01` hay không?
2. **Seed robustness**: hiệu ứng này ổn định qua nhiều noise seed (`3` seed/slot) hay phụ thuộc chủ yếu vào seed gốc của `C01`?

> **Ràng buộc chống rò rỉ giả thuyết:** `C01` chỉ là nguồn hình thành giả thuyết. `C01` **không** được dùng làm reference conditioning, target histogram, target similarity hay cơ sở tune tham số. Mọi phân tích thống kê đều báo cáo đồng thời **có `C01`** (`All n=10`, `Sky-editable n=8`) và **loại `C01`** (`All excl. C01 n=9`, `Sky-editable excl. C01 n=7`), đồng thời tách riêng tập **No-sky (`C03`, `C06`, `n=2`)** để cô lập cơ chế.

---

## 2. Cấu hình cố định, biến thể và xác minh tokenizer

### 2.1. Thành phần kế thừa cố định từ Core `R4.2` (`configs/r42.json`)
- Backbone: `SD1.5 Inpainting` (`U-Net 9 ch`) + `ControlNet Depth` (`4 ch`), `DPM-Solver++` 50 steps (`tf32=false`, FP16 UNet/ControlNet, FP32 VAE).
- Siêu tham số điều kiện C đã khóa: **`CFG = 7.0`**, **`depth_scale = 0.90`**, **`gain = 0.42`**, độ phân giải gốc **`1536×662`**.
- Strength Map & Compositing: `sky/cloud [0.45, 0.80]`, `road [0.00, 0.35]`, `sidewalk [0.00, 0.30]`, `gamma = 1.0`, `tau_light = 0.5`, Neumann smoothing (`alpha = 0.24`, `sky_steps = 600`, `road_steps = 160`), Differential Diffusion, Light-aware compositing `24px`. **Không bật bất kỳ thành phần relighting nào của R6/R6.1.**
- Prefix/Suffix/Common Negative giữ nguyên 100% từ `configs/base.json`.

### 2.2. Bốn biến thể và kiểm tra SD1.5 `CLIPTokenizer` trước khi chạy

Tất cả prompt được kiểm tra trực tiếp bằng `CLIPTokenizer` của checkpoint SD1.5 Inpainting đã khóa trên UIT (`truncation=False`, giới hạn `77` token) **trước khi chạy GPU**. **Không biến thể nào vượt 77 token, không có truncation và không cần rút gọn prompt** (xem [token-check.json](token-check.json) và [configuration.csv](configuration.csv)):

| Biến thể | Tên | Positive tokens | Negative tokens | Condition-specific Positive | Condition-specific Negative |
|---|---|---:|---:|---|---|
| **R7.0** | Baseline (G1 / R4.2) | **59 / 77** | **55 / 77** | `Atmospheric blue hour immediately after sunset, deep blue and violet sky, subtle warm horizon glow, soft fading ambient light, realistic evening shadows, natural twilight color temperature.` | `midday sunlight, bright daytime, harsh shadows, oversaturated sunset, new road markings` |
| **R7.1** | Warm Cloud Illumination | **66 / 77** | **55 / 77** | `Atmospheric blue hour immediately after sunset, deep blue and violet sky, soft golden light illuminating the undersides of scattered clouds, delicate amber cloud edges, subtle warm horizon glow, natural fading evening light.` | *(Giữ nguyên R7.0)* |
| **R7.2** | Sunset Transition | **63 / 77** | **55 / 77** | `Natural evening twilight at sunset, a warm golden glow near the horizon, soft amber light filtering through layered clouds, warm illuminated cloud edges, cool blue upper sky, realistic fading daylight.` | *(Giữ nguyên R7.0)* |
| **R7.3** | Negative Prompt Ablation | **63 / 77** | **63 / 77** | *(Giữ nguyên R7.2)* | `midday sunlight, bright daytime, harsh shadows, oversaturated colors, unnatural orange tint, fantasy sky, new road markings` |

### 2.3. Giao thức 3 Seed, Paired Noise Tensor và Bit-Exact Parity
- Tổng thiết kế: **10 slot (`C01–C10`) × 4 biến thể × 3 seed = 120 tổ hợp** (xem [seed-manifest.json](seed-manifest.json), `seed_sha = 29143be06590...`).
- **Seed 0**: đúng `noise_seed` đã khóa của từng slot trong `R4.2` (`reports/phase5-qualitative-b3/sample.jsonl`).
- **Seed 1 & Seed 2**: sinh deterministic theo quy ước repo `geocera.randomness.child_seed(42, "round7-twilight-seed", [sample_id, slot_id, replicate])`.
- **Xác minh tái lập & bất biến cứng** ([reproducibility.csv](reproducibility.csv)):
  - **Shared initial noise tensor**: **30 / 30** bộ `(slot, replicate)` có `noise_sha256` trùng khớp tuyệt đối trên cả 4 biến thể `R7.0–R7.3`.
  - **Bit-exact parity `R7.0` seed 0 vs `R4.2`**: **10 / 10** slot (`C01–C10`) đạt `output_pixel_hash == r42_expected_pixel_hash` (`True` 10/10).
  - **Hard invariants**: `Keep pixel error = 0` trên **120 / 120** ảnh; `UI byte error = 0` trên **120 / 120** ảnh; toàn bộ giữ nguyên độ phân giải gốc `1536×662`.
  - Không chọn best-of-three và không loại bỏ bất kỳ seed nào.

---

## 3. Giao thức đánh giá đã khóa trước khi sinh ảnh

1. **Bảo toàn địa lý (kế thừa R4.2):** `DINOv3 cosine`, `Depth consistency` (loại sky), `LPIPS X→Syn`, `LPIPS T→Syn`, `LPIPS Variant vs R7.0 (cùng seed)`, `Keep/UI pixel error`, `Grid residual near` và `Road R/T Laplacian ratio`.
2. **Định lượng ánh sáng hoàng hôn trong không gian CIELAB (D65)** trên toàn bộ sky mask hiển thị (`sky_mask = (sky ∪ cloud) \ UI`) và riêng `sky_edit_mask`:
   - `sky_L_mean`, `sky_a_mean`, `sky_b_mean` (trục xanh↔vàng), `sky_C_mean` (chroma), `sky_warm_cool_contrast = P90(b*) − P10(b*)`.
   - `sky_warm_frac` (`b* > 10` và `L* > 30`), `sky_cool_frac` (`b* < −5`), `sky_warm_cool_balance = 2·min(warm, cool)`.
   - Bộ phát hiện artifact màu: `sky_oversat_frac` (`C* > 45`) và `sky_orange_cast_frac` (`a* > 15` và `b* > 25`).
   - Nhất quán trời–tiền cảnh: `sky_fg_delta_E` (CIE76 giữa median LAB của sky và foreground).
   - Lưu ý: `C06` có `0.0%` sky (`NA`); `C03` có `5.5%` sky nhưng `has_editable_sky = False` (chỉ inpaint đường), nên `C03` và `C06` được tách vào nhóm `No-sky (n=2)` khi phân tích cơ chế.
3. **Đánh giá độc lập bằng Image–Text Alignment (`geolocal/StreetCLIP` frozen):** sử dụng 4 nhóm prompt đánh giá ngắn, trung lập, **hoàn toàn tách rời từ ngữ** với prompt sinh `R7.0–R7.3` (token length `8–15 / 77`):
   - `clip_twilight_minus_day = mean(twilight_natural) − mean(daytime_midday)` (margin nhận diện hoàng hôn so với ban ngày; cao hơn = nghiêng về hoàng hôn hơn).
   - `clip_natural_minus_artificial = mean(twilight_natural) − mean(artificial_orange)` (margin tự nhiên so với cam giả/quá bão hòa).
   - Tham chiếu trước sinh: `Original X` có `clip_twilight_minus_day = −0.0303` (`All`) / `−0.0325` (`Sky-editable`); `Exposure Only T` có `−0.0268` (`All`) / `−0.0291` (`Sky-editable`).
4. **Suy luận thống kê không pseudo-replication:** Mọi kiểm định ghép cặp đều **trung bình hóa 3 seed theo từng ảnh nguồn trước** (`n_sources = 10` cho `All`, `8` cho `Sky-editable`, `7` cho `Sky-editable excl. C01`), sau đó tính exact two-sided binomial sign test trên `n_sources`. Số cặp win/tie/loss ở mức `seed` (`3 × n_sources`) chỉ ghi kèm như mô tả (descriptive), tuyệt đối không xem 30 ảnh là 30 nguồn độc lập.

---

## 4. Kết quả định lượng

### 4.1. Bảng tổng hợp theo tập con (`Source Mean ± Source Std`, kèm `Within-Source Seed Std`)

Nguồn dữ liệu đầy đủ: [summary.csv](summary.csv) và [per-slot-per-seed.csv](per-slot-per-seed.csv).

#### A. Tập `Sky-editable` (`n = 8`: `C01, C02, C04, C05, C07, C08, C09, C10`)

| Metric | R7.0 (Baseline) | R7.1 (Warm Cloud) | R7.2 (Sunset Trans.) | R7.3 (Neg Ablation) |
|---|---|---|---|---|
| `DINOv3 cosine` ↑ | **0.9863 ± 0.0077** *(s=0.0021)* | 0.9856 ± 0.0075 *(s=0.0025)* | 0.9848 ± 0.0081 *(s=0.0022)* | 0.9856 ± 0.0076 *(s=0.0021)* |
| `Depth consistency` ↑ | 0.9869 ± 0.0052 *(s=0.0015)* | 0.9872 ± 0.0054 *(s=0.0011)* | 0.9873 ± 0.0055 *(s=0.0012)* | **0.9875 ± 0.0054** *(s=0.0009)* |
| `LPIPS X→Syn` | 0.1443 ± 0.0355 *(s=0.0033)* | 0.1470 ± 0.0372 *(s=0.0039)* | 0.1490 ± 0.0380 *(s=0.0036)* | 0.1468 ± 0.0368 *(s=0.0035)* |
| `LPIPS T→Syn` | 0.0437 ± 0.0297 *(s=0.0038)* | 0.0478 ± 0.0321 *(s=0.0050)* | 0.0492 ± 0.0325 *(s=0.0047)* | 0.0469 ± 0.0309 *(s=0.0048)* |
| `LPIPS vs R7.0 (same seed)` | 0.0000 | 0.0051 ± 0.0037 *(s=0.0030)* | 0.0065 ± 0.0042 *(s=0.0030)* | 0.0055 ± 0.0034 *(s=0.0027)* |
| `Grid residual near` ↓ | 0.0578 ± 0.0151 *(s=0.0043)* | 0.0581 ± 0.0158 *(s=0.0029)* | 0.0598 ± 0.0144 *(s=0.0034)* | 0.0598 ± 0.0139 *(s=0.0047)* |
| `Road R/T Lap ratio` | 1.1113 ± 0.0842 *(s=0.0326)* | 1.1150 ± 0.0853 *(s=0.0324)* | 1.1126 ± 0.0864 *(s=0.0333)* | 1.1100 ± 0.0873 *(s=0.0333)* |
| `Sky b* mean` (warmth) | −3.660 ± 2.557 *(s=0.372)* | −3.516 ± 2.587 *(s=0.353)* | **−2.946 ± 2.685** *(s=0.387)* | −3.263 ± 2.640 *(s=0.326)* |
| `Sky warm-cool contrast` | 7.479 ± 3.889 *(s=0.845)* | 7.529 ± 3.920 *(s=0.748)* | 7.509 ± 3.319 *(s=0.788)* | 7.271 ± 3.393 *(s=0.743)* |
| `Sky warm fraction` | 0.0035 ± 0.0091 *(s=0.0020)* | 0.0041 ± 0.0106 *(s=0.0022)* | **0.0070 ± 0.0133** *(s=0.0039)* | 0.0037 ± 0.0085 *(s=0.0021)* |
| `Sky oversat / orange cast` ↓ | **0.0000 / 0.0000** | **0.0000 / 0.0000** | **0.0000 / 0.0000** | **0.0000 / 0.0000** |
| `Sky–FG ΔE76` | 21.83 ± 6.94 *(s=0.69)* | 21.69 ± 6.79 *(s=0.75)* | **21.46 ± 6.76** *(s=0.83)* | 21.95 ± 7.05 *(s=0.78)* |
| `CLIP Twilight − Day` ↑ | −0.0216 ± 0.0168 *(s=0.0020)* | −0.0218 ± 0.0159 *(s=0.0026)* | **−0.0195 ± 0.0184** *(s=0.0017)* | −0.0210 ± 0.0171 *(s=0.0018)* |
| `CLIP Natural − Artificial` ↑ | +0.0100 ± 0.0126 *(s=0.0013)* | +0.0103 ± 0.0131 *(s=0.0015)* | **+0.0104 ± 0.0131** *(s=0.0010)* | +0.0103 ± 0.0133 *(s=0.0013)* |

#### B. So sánh `All (n=10)`, `Sky-editable excl. C01 (n=7)` và `No-sky (n=2: C03, C06)`

| Tập con | Metric | R7.0 | R7.1 | R7.2 | R7.3 |
|---|---|---:|---:|---:|---:|
| **All (`n=10`)** | `DINOv3 cosine` | 0.9879 | 0.9873 | 0.9867 | 0.9873 |
| | `Depth consistency` | 0.9866 | 0.9869 | 0.9867 | 0.9868 |
| | `Sky b* mean` *(n=9 có sky)* | −3.594 | −3.466 | **−2.959** | −3.241 |
| | `CLIP Twilight − Day` | −0.0210 | −0.0211 | **−0.0193** | −0.0205 |
| **Sky-editable excl. C01 (`n=7`)** | `DINOv3 cosine` | 0.9877 | 0.9868 | 0.9863 | 0.9871 |
| | `Depth consistency` | 0.9871 | 0.9869 | 0.9869 | 0.9871 |
| | `Sky b* mean` | −3.608 | −3.457 | **−2.987** | −3.259 |
| | `Sky warm-cool contrast` | 6.253 | 6.302 | **6.523** | 6.302 |
| | `CLIP Twilight − Day` | −0.0264 | −0.0264 | **−0.0249** | −0.0262 |
| **No-sky (`n=2`: C03, C06)** | `DINOv3 cosine` | 0.9943 | 0.9941 | 0.9941 | 0.9941 |
| | `LPIPS vs R7.0 (same seed)` | 0.0000 | 0.0001 | 0.0001 | 0.0001 |
| | `Road R/T Lap ratio` | 0.9998 | 0.9987 | 0.9975 | 0.9970 |

### 4.2. So sánh ghép cặp theo nguồn (`Paired Deltas` — tổng hợp theo nguồn trước suy luận)

Nguồn đầy đủ: [paired-comparisons.csv](paired-comparisons.csv).

| Phép so sánh | Tập con | Metric | `Δ Mean` | `Δ Median` | Source W/T/L | Exact Sign `p` | Seed W/T/L *(mô tả)* |
|---|---|---|---:|---:|---:|---:|---:|
| **R7.1 − R7.0** | `Sky-ed (n=8)` | `Sky b* mean` | +0.145 | +0.096 | 7 / 0 / 1 | 0.0703 | 21 / 0 / 3 |
| | `Sky-ed (n=8)` | `CLIP Twi−Day` | −0.0001 | +0.0004 | 5 / 0 / 3 | 0.7266 | 18 / 0 / 6 |
| | `Sky-ed (n=8)` | `DINOv3 cosine` | −0.0007 | −0.0006 | 2 / 0 / 6 | 0.2891 | 6 / 0 / 18 |
| **R7.2 − R7.0** | `Sky-ed (n=8)` | `Sky b* mean` | **+0.715** | **+0.546** | **8 / 0 / 0** | **0.0078** | **24 / 0 / 0** |
| | `Sky-ed excl. C01 (n=7)` | `Sky b* mean` | **+0.622** | **+0.449** | **7 / 0 / 0** | **0.0156** | **21 / 0 / 0** |
| | `Sky-ed (n=8)` | `CLIP Twi−Day` | +0.0022 | +0.0015 | 5 / 0 / 3 | 0.7266 | 18 / 0 / 6 |
| | `Sky-ed excl. C01 (n=7)` | `CLIP Twi−Day` | +0.0016 | +0.0013 | 4 / 0 / 3 | 1.0000 | 15 / 0 / 6 |
| | `Sky-ed (n=8)` | `DINOv3 cosine` | −0.0015 | −0.0013 | 2 / 0 / 6 | 0.2891 | 4 / 0 / 20 |
| | `Sky-ed (n=8)` | `Depth consistency` | +0.0003 | +0.0000 | 4 / 0 / 4 | 1.0000 | 13 / 0 / 11 |
| **R7.3 − R7.2** | `Sky-ed (n=8)` | `Sky b* mean` | **−0.318** | **−0.302** | **0 / 0 / 8** | **0.0078** | **0 / 0 / 24** |
| | `Sky-ed (n=8)` | `LPIPS X→Syn` | **−0.0022** | **−0.0017** | **0 / 0 / 8** | **0.0078** | **1 / 0 / 23** |
| | `Sky-ed (n=8)` | `DINOv3 cosine` | +0.0008 | +0.0002 | 6 / 0 / 2 | 0.2891 | 16 / 0 / 8 |
| | `Sky-ed (n=8)` | `CLIP Twi−Day` | −0.0015 | −0.0003 | 4 / 0 / 4 | 1.0000 | 8 / 0 / 16 |
| **R7.2 − R7.1** | `Sky-ed (n=8)` | `Sky b* mean` | **+0.570** | **+0.431** | **8 / 0 / 0** | **0.0078** | **24 / 0 / 0** |
| | `Sky-ed (n=8)` | `CLIP Twi−Day` | +0.0023 | +0.0009 | 6 / 0 / 2 | 0.2891 | 16 / 0 / 8 |

---

## 5. Biểu đồ Robustness, Trade-off và Cơ chế (Q6)

### 5.1. Heatmap độ ổn định theo Slot × Variant (`Mean ± Seed Std`)
![Robustness Heatmap](figures/robustness_heatmap.png)

### 5.2. Trade-off giữa Twilight Quality và Geographic Preservation (`Sky-editable n=8`)
![Trade-off Twilight vs Preservation](figures/tradeoff_twilight_preservation.png)

### 5.3. Phân tán theo từng Seed (`s0`, `s1`, `s2` riêng lẻ trên từng slot `C01–C10`)
![Seed Stability Strip](figures/seed_stability_strip.png)

### 5.4. Liên hệ giữa cấu trúc mây gốc, độ phủ sky và strength với kết quả sinh (`Q6`)
![Cloud Structure Correlation](figures/cloud_structure_correlation.png)

---

## 6. Đánh giá trực quan đủ 120 ảnh (Agent Visual Review)

> **Tuyên bố minh bạch:** Nhận xét trực quan dưới đây là **agent qualitative review** thực hiện trên toàn bộ 10 board (`120` ảnh = `10 slot × 4 biến thể × 3 seed`) và toàn bộ 10 ảnh highlight native + crop 1:1 ([visual-review.csv](visual-review.csv)), **không phải independent human evaluation**. Mở [index.html](index.html) (có slider `1536×662`, zoom 1:1 và **Blind Review + Reveal ID**) để tự kiểm chứng độc lập.

### Ảnh minh họa tiêu biểu (Full Scene + Exact 1:1 Native Crop)

**1. `C01` (Curacao — Hypothesis origin, 43.1% sky, scattered clouds, strength 0.733):** Thành công ổn định trên **cả 3 seed**; `R7.2` tăng rõ ánh vàng dịu dưới đáy mây và giữ nền trời xanh sâu, không halo trên cây cọ/đèn đường/mái nhà.
![C01 Highlight](highlights/C01_highlight.jpg)

**2. `C04` (Albania — Strongest non-C01 sunset response, 18.8% sky, layered clouds, strength 0.800):** Trên **cả 3 seed**, `R7.2` biến bầu trời nhiều tầng mây thành dải ánh hoàng hôn vàng đào tự nhiên ngay trên sống núi mà vẫn giữ biên cây thông và vách đá sắc nét (`DINO = 0.979–0.986`).
![C04 Highlight](highlights/C04_highlight.jpg)

**3. `C09` (Isle of Man — Blown-out white overcast → twilight + Honest Seed-0 Artifact, 33.6% sky, strength 0.776):** Từ bầu trời trắng lóa phẳng (`L_std = 5.58`), `R7.2` tạo dải mây hoàng hôn có viền sáng ấm chân thực trên cả 3 seed (`b*` tăng `+1.51`). **Phát hiện trung thực ở crop 1:1:** trên **Seed 0**, cả 4 biến thể (bao gồm baseline `R7.0`/`R4.2`) đều kéo dài một cột ăng-ten nhỏ trên mái thành cột đèn đường phát sáng — đây là artifact kế thừa của baseline khi inpaint bầu trời, không phải artifact mới do `R7.2` tạo ra.
![C09 Highlight](highlights/C09_highlight.jpg)

**4. `C05` (Northern Mariana Islands — Nút thắt strength thấp `0.464`, 23 steps):** Dù có 25.6% mây cụm đẹp, strength bị XAI giữ sát sàn `0.45` khiến cả 4 biến thể hầu như giữ nguyên mây ban ngày (`Δb* < 0.1`).
![C05 Highlight](highlights/C05_highlight.jpg)

**5. `C08` (Egypt — Limitation case, bầu trời sa mạc mờ không mây + đường cắt Keep bên phải):** Bầu trời gốc mờ phẳng (`L_std = 6.04`) và 1/3 trời bên phải bị khóa `Keep` theo lưới XAI 3×3; cả 4 biến thể chỉ làm tối nhẹ nền trời và tạo vệt mây rất mờ, vẫn lộ cảm giác ảnh ban ngày giảm sáng ở đám đông tiền cảnh.
![C08 Highlight](highlights/C08_highlight.jpg)

**6. `C07` (Dominican Republic — Dây điện chéo phức tạp + bảo toàn biên tốt):** Dây điện chéo và cột điện bảo toàn tốt ở crop 1:1 (chỉ có feather ~2px đồng nhất giữa `R7.0–R7.3`); `R7.2` làm ấm nhẹ rìa mây (`+0.35 b*`) nhưng tiền cảnh nắng gắt vẫn hạn chế cảm giác hoàng hôn tổng thể.
![C07 Highlight](highlights/C07_highlight.jpg)

### Danh mục đầy đủ 10 slot (`C01–C10`)

| Slot | Quốc gia | Nhóm | Editable Sky | Highlight (1:1 Crop) | Board (4 Variants × 3 Seeds) | Nhận xét ngắn (Agent Review) |
|---|---|---|---|---|---|---|
| `C01` | Curacao | Tail | Yes (43.1%) | [C01_highlight.jpg](highlights/C01_highlight.jpg) | [C01.jpg](boards/C01.jpg) | `R7.2` tốt nhất, ổn định 3/3 seed; ánh vàng dưới mây tự nhiên |
| `C02` | Serbia | Medium | Yes (19.5%) | [C02_highlight.jpg](highlights/C02_highlight.jpg) | [C02.jpg](boards/C02.jpg) | Trời xanh không mây; `R7.2` thêm mây mỏng ấm nhẹ ở s1/s2; biên sạch |
| `C03` | Lebanon | Tail | No (road-only) | [C03_highlight.jpg](highlights/C03_highlight.jpg) | [C03.jpg](boards/C03.jpg) | 12 ảnh gần như đồng nhất (`LPIPS vs R7.0 = 0.0001`), cô lập cơ chế tốt |
| `C04` | Albania | Medium | Yes (18.8%) | [C04_highlight.jpg](highlights/C04_highlight.jpg) | [C04.jpg](boards/C04.jpg) | Hiệu ứng hoàng hôn ngoài-C01 rõ nhất (3/3 seed trên `R7.2`), không halo |
| `C05` | Northern Mariana Is. | Tail | Yes (25.6%, s=0.464) | [C05_highlight.jpg](highlights/C05_highlight.jpg) | [C05.jpg](boards/C05.jpg) | Nút thắt strength thấp (23 steps): 4 biến thể khác nhau rất ít |
| `C06` | Puerto Rico | Medium | No (0.0% sky) | [C06_highlight.jpg](highlights/C06_highlight.jpg) | [C06.jpg](boards/C06.jpg) | 12 ảnh gần như đồng nhất (`DINO = 0.994–0.997`), vạch đường giữ nguyên |
| `C07` | Dominican Republic | Tail | Yes (28.3%) | [C07_highlight.jpg](highlights/C07_highlight.jpg) | [C07.jpg](boards/C07.jpg) | Dây điện bảo toàn tốt; `R7.2` ấm nhẹ rìa mây 3/3 seed |
| `C08` | Egypt | Medium | Yes (41.9%, hazy) | [C08_highlight.jpg](highlights/C08_highlight.jpg) | [C08.jpg](boards/C08.jpg) | Ca hạn chế: trời mờ không mây + đường cắt Keep 1/3 phải; hiệu ứng rất nhẹ |
| `C09` | Isle of Man | Tail | Yes (33.6%, white) | [C09_highlight.jpg](highlights/C09_highlight.jpg) | [C09.jpg](boards/C09.jpg) | `R7.2` tạo dải sáng ấm chân trời 3/3 seed; lưu ý artifact cột đèn s0 kế thừa từ `R7.0` |
| `C10` | Laos | Medium | Yes (9.4% corner) | [C10_highlight.jpg](highlights/C10_highlight.jpg) | [C10.jpg](boards/C10.jpg) | Góc trời nhỏ; `R7.2` ấm và có vân mây nhẹ 3/3 seed, không lem kính tòa nhà |

---

## 7. Trả lời trực tiếp 8 câu hỏi nghiên cứu

> Mỗi câu trả lời phân biệt rõ **Quan sát (Observation)**, **Kết luận có bằng chứng (Evidenced Conclusion)** và **Giả thuyết còn mở (Hypothesis)**.

1. **C01 thành công có ổn định qua các seed hay phụ thuộc chủ yếu vào seed gốc?**
   - **Kết luận có bằng chứng:** **Ổn định qua cả 3 seed, không chỉ là may mắn của seed 0.** Trên `C01`, `R7.0` duy trì `CLIP Twi−Day > 0` trên cả 3 seed (`+0.006, +0.014, +0.016`; thực tế `s1` và `s2` còn cao hơn `s0`), và `R7.2` đạt `CLIP Twi−Day = +0.016, +0.019, +0.019` (`seed std = 0.001`) với ánh sáng vàng dưới mây rõ rệt trên cả 3/3 seed.
2. **R7.1 có tăng khả năng sinh ánh vàng trên mây so với G1 (`R7.0`) không?**
   - **Kết luận có bằng chứng:** **Cải thiện rất nhỏ và không đủ thuyết phục.** Trên `Sky-editable (n=8)`, `R7.1 − R7.0` chỉ tăng `sky_b_mean` thêm `+0.145` (`7/8` nguồn, `p = 0.0703`), `sky_warm_frac` `+0.0006`, còn `CLIP Twi−Day` hầu như đứng yên (`−0.0001`, `p = 0.7266`). Về trực quan, `R7.1` vẫn bị neo mạnh bởi mệnh đề mở đầu *"Atmospheric blue hour immediately after sunset, deep blue and violet sky"*.
3. **R7.2 chuyển từ Blue Hour sang Sunset Transition có cải thiện độ chân thực không?**
   - **Kết luận có bằng chứng (tích cực nhưng có biên độ vừa phải):** **Có cải thiện rõ nhất trong 4 biến thể, đồng nhất về hướng trên cả 8/8 nguồn có sky.** `R7.2` tăng `sky_b_mean` so với `R7.0` thêm `+0.715` trên `8/8` nguồn (`p = 0.0078`, `24/24` cặp seed) và `+0.622` trên `7/7` nguồn khi loại `C01` (`p = 0.0156`), tăng `sky_warm_frac` gấp đôi (`0.0035 → 0.0070`), giữ `sky_oversat_frac = 0.0000` và `sky_orange_cast_frac = 0.0000`, đồng thời cải thiện trung bình `CLIP Twi−Day` (`−0.0216 → −0.0195`, `+0.0022`, `18/24` cặp seed, `5/8` nguồn `p = 0.7266` — chưa đủ ý nghĩa thống kê trên `n=8` nguồn do mẫu nhỏ và phân tán giữa các cảnh). Quan sát trực quan cho thấy `R7.2` tạo ánh hoàng hôn chân thực nhất trên `C01`, `C04`, `C09` và cải thiện nhẹ nhưng sạch trên `C02`, `C07`, `C10`.
4. **R7.3 thay đổi negative prompt có mang lại lợi ích bổ sung hay gây oversaturation?**
   - **Kết luận có bằng chứng:** **Không gây oversaturation — ngược lại, nó kìm hãm bớt độ ấm của `R7.2` mà không mang lại lợi ích độ tự nhiên nào đáng kể.** Vì `R7.2` vốn đã có `0.0%` oversaturation và `0.0%` orange cast (`CLIP Natural − Artificial = +0.0104`), việc thêm `"oversaturated colors, unnatural orange tint, fantasy sky"` ở `R7.3` làm giảm `sky_b_mean` trên **8/8 nguồn** (`−0.318`, `p = 0.0078`, `24/24` cặp seed), giảm `LPIPS X→Syn` trên **8/8 nguồn** (`−0.0022`, `p = 0.0078`), giảm `CLIP Twi−Day` (`−0.0015`) và giữ nguyên `CLIP Natural − Artificial` (`−0.0000`). Do đó `R7.3` chỉ hoạt động như phiên bản "hãm nhẹ" giữa `R7.0` và `R7.2` (nhích `DINOv3` thêm `+0.0008`).
5. **Hiệu ứng có xuất hiện trên nhiều ảnh ngoài C01 không?**
   - **Kết luận có bằng chứng:** **Có, nhưng cường độ phụ thuộc mạnh vào bối cảnh trời gốc.** Khi loại hoàn toàn `C01` (`Sky-editable excl. C01, n=7`), `R7.2` vẫn làm ấm bầu trời trên **7/7 nguồn** (`Δsky_b_mean = +0.622`, `p = 0.0156`), tăng `sky_warm_cool_contrast` (`+0.270`) và cải thiện `CLIP Twi−Day` (`+0.0016`). Trực quan xác nhận hiệu ứng hoàng hôn rõ rệt trên **`C04` (Albania)** và **`C09` (Isle of Man)** trên cả 3 seed; hiệu ứng nhẹ trên `C02, C07, C10`; và gần như không rõ trên `C05` (strength thấp) và `C08` (trời sa mạc mờ).
6. **Cấu trúc mây gốc, sky coverage và strength có liên hệ như thế nào với kết quả?**
   - **Quan sát định lượng trên `Sky-editable (n=8)` (tương quan exploratory, chưa suy rộng):**
     - **Cấu trúc mây gốc (`orig_sky_L_std`)** có tương quan dương mạnh nhất với chất lượng hoàng hôn đạt được của `R7.2`: `r = +0.747` với `sky_warm_cool_contrast`, `r = +0.688` với `CLIP Twi−Day` (`+0.513` với `ΔCLIP`), và `r = +0.616` với `sky_warm_frac` (`+0.520` với `Δwarm_frac`). Các cảnh có mây tương phản sẵn (`C01`, `C04`, `C07`) tạo ánh vàng rìa mây dễ hơn hẳn cảnh trời mờ/phẳng (`C08`, `C02`). Ngoại lệ đáng chú ý là `C09`: bầu trời trắng lóa (`L_std = 5.58`) nhưng strength rất cao (`0.776`, 39 steps) nên SD1.5 vẫn tự tổng hợp được tầng mây hoàng hôn.
     - **Mean smoothed sky strength (`sky_strength_mean`)** có tương quan dương rõ với **độ nhạy đáp ứng prompt** `Δ(R7.2 − R7.0)`: `r = +0.545` với `Δsky_b_mean` và `r = +0.483` với `ΔCLIP Twi−Day`. Minh chứng trực diện là `C05` (`strength = 0.464`, 23 steps) bị "đóng băng" gần như hoàn toàn dù có `25.6%` mây đẹp.
     - **Sky coverage (`orig_sky_fraction`)** quyết định mức đóng góp vào ấn tượng toàn khung (`C10` 9.4% vs `C01` 43.1%) nhưng không đủ một mình (`C08` 41.9% vẫn yếu vì không có mây và bị cắt Keep 1/3 phải).
   - **Giả thuyết mở:** Giới hạn lớn nhất còn lại của điều kiện C không còn nằm ở prompt bầu trời mà nằm ở **(a)** tiền cảnh vẫn giữ bóng nắng/tông màu ban ngày do `L/K` không relight theo màu trời mới, và **(b)** XAI giảm sky strength sát `0.45` ở một số ảnh như `C05`.
7. **Có đánh đổi đáng kể về bảo toàn địa lý hoặc xuất hiện artifact mới không?**
   - **Kết luận có bằng chứng:** **Đánh đổi bảo toàn địa lý rất nhỏ và không xuất hiện artifact mới đặc thù cho `R7.1–R7.3`.**
     - Trên `Sky-editable (n=8)`, `R7.2 − R7.0` chỉ giảm `DINOv3 cosine` thêm **`−0.0015`** (`0.9863 → 0.9848`, `p = 0.2891`), tăng `Depth consistency` **`+0.0003`** (`0.9869 → 0.9873`), `Keep/UI error = 0` trên toàn bộ `120/120` ảnh, `Road R/T Lap ratio` gần như không đổi (`1.1113 → 1.1126`), `Grid residual near` chỉ tăng `+0.0020` (`0.0578 → 0.0598`).
     - Không có oversaturation (`0.0%`), không có orange cast (`0.0%`), không tạo vạch đường giả hay biến dạng công trình/dây điện mới. Artifact cột đèn trên `C09` Seed 0 đã tồn tại sẵn trong baseline `R7.0` (`R4.2`).
8. **Có candidate đủ tốt để kiểm chứng trên tập Train mới chưa từng dùng để phát triển không?**
   - **Kết luận có bằng chứng:** **Có — `R7.2 (Sunset Transition)` là ứng viên đơn lẻ mạnh nhất và sạch nhất để đưa vào kiểm chứng ngoài mẫu (held-out Train slots) hoặc official diffusion pilot.** Lý do: (i) chỉ thay đúng 1 condition-specific positive prompt (`63/77` tokens), **chi phí GPU tăng thêm bằng `0`**, giữ nguyên 100% kiến trúc core `R4.2`; (ii) vượt trội nhất quán `R7.0`, `R7.1`, `R7.3` về độ ấm hoàng hôn (`8/8` nguồn, `p = 0.0078`) và dẫn đầu `CLIP Twi−Day` mà không tạo oversaturation (`0%`) và hầu như không đánh đổi `DINOv3` (`−0.0015`) hay `Depth` (`+0.0003`); (iii) ổn định qua 3 seed (`within-source seed std` của `CLIP Twi−Day` chỉ `0.0017`, nhỏ hơn cả `R7.0` `0.0020`).
   - **Giới hạn khái quát hóa:** Kết quả này mới dựa trên **10 ảnh exploratory** (`8` sky-editable, `2` no-sky); **không tuyên bố generalization** trước khi kiểm chứng trên tập Train độc lập chưa từng dùng để phát triển.

---

## 8. Chi phí tính toán, cache và Slurm accounting

Chi tiết đầy đủ tất cả 14 job (bao gồm mọi lần thử lỗi và helper `srun`) được ghi trong [gpu-accounting.csv](gpu-accounting.csv):

- **Regression tests trên UIT (job `501108`):** `7/7` unit test Round 7 + **`182/182`** toàn bộ `tests/unit` và `tests/integration` **PASSED** (`0 failed, 0 skipped`, `4m42s`).
- **Diffusion generation (`501163` + `501164`, song song 2 slice `mig1-18`):** **120 lượt diffusion mới** (`60` + `60`), tổng thời gian compute diffusion `2,319.1s` (trung bình `19.33s/ảnh`, dao động `11.7s` trên `C03`/`C06` 17 steps tới `22.9s` trên slot 39 steps), peak VRAM ~`6.40 GB`. Cả 2 job lưu đủ **120/120 proposal cache** và xác nhận **10/10 `R7.0` seed 0 parity = True** trước khi dừng ở lỗi chữ ký gọi `Models(...)` đầu Phase B.
- **Metrics + Export từ cache (`501541`, 1 slice `mig1-18`):** tái sử dụng **120/120 proposal cache** (`0` lượt diffusion chạy lại), chấm GPU `LPIPS + DINOv3 + Depth + StreetCLIP` cho 120 ảnh duy nhất hết **`81.0s`** (peak VRAM **`3.86 GB`**), xuất đủ 150 ảnh native `1536×662`, 10 board, 10 highlight 1:1 và nén `export.tar.gz` (`46.55 MB`, SHA-256 `a2bd1d6ca7cfcb1e...` xác minh bit-exact), tổng wall time `13m29s`.
- **Tổng tài nguyên cấp phát (`mig1-18`):**
  - **Tổng toàn bộ 14 job (kể cả failed & helper):** `4,790s` = **`1.331` MIG-18GB-device-hours**.
  - **Riêng 3 job chính (`501163 + 501164 + 501541`):** `4,225s` = **`1.174` MIG-18GB-device-hours**.
- **Cách ly tài nguyên:** Chạy hoàn toàn trong `/tmp/geocera-r7-659443856`, dùng **0 byte** trên `/datastore`, không ảnh hưởng tới các job Phase 6 đang chờ/chạy.

---

## 9. Trạng thái bàn giao và bước đề xuất tiếp theo

- **Baseline chính thức:** Giữ nguyên **`R4.2`** (`configs/r42.json`). Không thay đổi core pipeline, config chính thức hay 4 tài liệu kiến trúc.
- **Đề xuất để review:** Nếu bạn đồng ý, có thể đưa prompt **`R7.2` (Sunset Transition)** làm ứng viên prompt cho điều kiện C trong bước kiểm chứng ngoài mẫu trên tập Train mới (chưa từng dùng trong Round 1–7) hoặc đánh giá trong official diffusion pilot — giữ nguyên toàn bộ tham số R4.2 (`CFG=7.0`, `depth_scale=0.90`, `gain=0.42`, strength bounds và smoothing).
