# Phase 5 — Generation Refinement Round 6: Evidence-Guided Scene Relighting (Condition A & C)

> [!IMPORTANT]
> **Trạng thái nghiên cứu:** Đây là thí nghiệm mở rộng trong namespace `experimental` trên đúng **20 slot B3 đã khóa** (`A01–A10` Overcast và `C01–C10` Twilight). **Implementation Phase 5 vẫn đóng và `R4.2` vẫn là baseline chính thức đã nghiệm thu.** Không tự tích hợp Round 6 vào core, không sửa `configs/base.json`, `configs/r42.json` hay bốn tài liệu kiến trúc, không ảnh hưởng Phase 6 hoặc các Slurm job khác, và chưa chạy official pilot, full pool hay classifier.

- **Nhánh / Base commit:** `geocera/phases-1-3` (base R4.2 integration `da300478617ebe73a38419f179f21e65f5d4d9a5`)
- **Gallery HTML tương tác (native `1536×662`, slider trước/sau, bản đồ chẩn đoán cố định thang đo, chế độ Blind Review + Reveal ID):** [index.html](index.html)
- **Giao thức & cấu hình khóa trước khi sinh kết quả:** [configs/round6_experimental.json](../../configs/round6_experimental.json) (`sha256: f54c59d76e7bc6d0c2db1db32b975be26a61dbe5d8b9cd2c1fdd241483ac10a3`), [protocol-manifest.json](protocol-manifest.json)
- **Bằng chứng định lượng & chi phí:** [summary.csv](summary.csv), [per-slot.csv](per-slot.csv), [gate-diagnostics.csv](gate-diagnostics.csv), [class-breakdown.csv](class-breakdown.csv), [reproducibility.csv](reproducibility.csv), [visual-review.csv](visual-review.csv), [gpu-accounting.csv](gpu-accounting.csv), [albedo-fixture-verify.json](albedo-fixture-verify.json)

---

## 1. Động lực và tài liệu tham khảo

Sau Round 4 (`R4.2` — Bounded Adaptive Strength + Differential Diffusion + Light-aware Compositing), GeoCERA đã giảm rõ rệt artifact lưới XAI và giữ được độ bảo toàn cấu trúc cao. Tuy nhiên trên hai điều kiện **A (Overcast)** và **C (Twilight)**, hai hạn chế thị giác vẫn còn xuất hiện khi soi cận cảnh:
1. Bầu trời sau sinh thay đổi độ sáng/sắc độ theo điều kiện mới nhưng tiền cảnh (tòa nhà, mặt đường, hàng cây trong vùng `L`/`R`) đôi khi chưa đồng nhất ánh sáng với bầu trời mới.
2. Nhiều ảnh nguồn chụp dưới nắng gắt giữ nguyên bóng đổ tương phản cao trên mặt đường hoặc mặt tiền trong vùng `L`/`R` dù bầu trời đã chuyển sang u ám hoặc chạng vạng.

Round 6 kiểm chứng giả thuyết **hậu xử lý relighting có dẫn hướng bằng chứng địa lý (Evidence-Guided Scene Relighting)** trên ảnh final lossless `F` của `R4.2`, không chạy lại diffusion sinh ảnh và không train hay fine-tune thêm mô hình nào. Các tài liệu tham khảo cung cấp nguyên lý nền tảng:

- **HELIOS** ([arxiv:2609.00901](https://arxiv.org/abs/2609.00901)) — tư duy cân bằng ánh sáng nhất quán giữa nguồn sáng môi trường và hình học cảnh.
- **DiffusionRenderer** ([github.com/nv-tlabs/diffusion-renderer](https://github.com/nv-tlabs/diffusion-renderer), trọng số inverse [nexuslrf/diffusion_renderer-inverse-svd](https://huggingface.co/nexuslrf/diffusion_renderer-inverse-svd)) — tách thành phần `diffuse_albedo` từ một ảnh RGB đơn lẻ bằng inverse renderer pretrained để ước lượng trường shading cục bộ.
- **IntrinsicWeather** ([yixinzhu042.github.io/IntrinsicWeather](https://yixinzhu042.github.io/IntrinsicWeather/)) — nguyên lý phân tách intrinsic (albedo/shading) để điều chỉnh hiệu ứng thời tiết mà không phá hỏng vật liệu bề mặt.
- **SGCR-SR** ([github.com/AIT-Assistive-Autonomous-Systems/SGCR-SR](https://github.com/AIT-Assistive-Autonomous-Systems/SGCR-SR)) — nguyên lý bảo toàn cấu trúc ngữ nghĩa và giới hạn lan truyền biên khi phục hồi/điều chỉnh vùng ảnh.
- **SkyAR** ([levir.buaa.edu.cn/publications/SkyAR.pdf](https://levir.buaa.edu.cn/publications/SkyAR.pdf)) — nguyên lý đồng bộ màu sắc/độ sáng tiền cảnh theo thống kê vùng bầu trời đã thay thế.

> [!NOTE]
> Các paper trên chỉ cung cấp nguyên lý tham khảo. Toàn bộ công thức tuyến tính log, giới hạn tỷ lệ, cơ chế đo độ nhạy StreetCLIP trực tiếp trên phép biến đổi sắp áp dụng (`R6.4`), hai đối chứng chẩn đoán (`R6.4-Uniform`, `R6.3-Lstar`) và bộ siêu tham số khóa trong `configs/round6_experimental.json` là **giả thuyết thử nghiệm riêng của GeoCERA**, được khóa bất biến trước khi quan sát kết quả và không tinh chỉnh theo từng ảnh.

---

## 2. Giao thức, miền chỉnh sửa và công thức khóa

### 2.1. Dữ liệu đầu vào và tính bất biến

- **Tập mẫu:** Đúng 20 slot B3 `A01–A10` (Overcast, `gain = 0.80`) và `C01–C10` (Twilight, `gain = 0.42`) từ `reports/phase5-qualitative-b3/sample.jsonl`, độ phân giải gốc `1536×662`.
- **Tái sử dụng lossless `R4.2`:** Toàn bộ 20 ảnh final `F` được đọc trực tiếp từ PNG lossless đã lưu trên UIT và kiểm tra khớp **20/20 bit-exact** `output_pixel_hash` so với `reports/phase5-r42-integration/parity-per-slot.csv` (`reproducibility.csv`, `r60_bit_exact = True` trên 20/20 slot). Không dùng JPEG gallery làm đầu vào, không áp dụng lại exposure gain hay `h_i` của `R4.2`.
- **Không gian toán học:** Mọi phép tính thực hiện trong không gian RGB tuyến tính FP32 thuộc `[0, 1]` qua hàm giải mã/mã hóa sRGB EOTF chuẩn của repo (`srgb_to_linear` / `linear_to_srgb`), log tự nhiên $\ln$, hằng số ổn định $\varepsilon = 0.01$, độ chói $Y(V) = 0.2126 R + 0.7152 G + 0.0722 B$.

### 2.2. Miền áp dụng và trọng số biên

- $S = R \cap (\text{sky} \cup \text{cloud})$: vùng bầu trời đã inpaint — **không chỉnh sửa tiếp**.
- $M = (L \cup R) \cap \{\text{building}, \text{house}, \text{storefront}, \text{tree}, \text{vegetation}, \text{road}, \text{sidewalk}\}$, loại hoàn toàn $K$, $\text{UI}$, $S$, vùng cấm và vùng không rõ nhãn.
- $P = M \cap R$: miền duy nhất được phép thay đổi sắc độ trong các biến thể chính; vùng $L$ chỉ thay đổi luminance vô sắc (cùng hệ số nhân trên 3 kênh).
- **Trọng số biên mới:** $w_M = \operatorname{clip}(d_M / 3, 0, 1)$ và $w_P = \operatorname{clip}(d_P / 3, 0, 1)$ với $d$ là khoảng cách pixel tới ngoài miền tương ứng (làm mềm trường hiệu chỉnh mới, không feather lại nền $F$).
- **Bất biến cứng:** $K \equiv T$ từng byte, $\text{UI} \equiv X$ từng byte, mọi pixel ngoài $M$ giữ nguyên byte theo $F$. Nếu $M = \emptyset$, trả nguyên byte $F$ và ghi lý do.

### 2.3. Các biến thể chính (`R6.0–R6.4`) và bộ ghép chung

| Biến thể | Trường log độ sáng $l$ (trên $M$) | Vector dịch sắc độ $c$ (trên $P$) | Gate $(g_{\text{light}}, g_{\text{color}})$ |
|---|---|---|---|
| **R6.0** | $0$ | $0$ | Trả $F$ nguyên byte (baseline `R4.2`) |
| **R6.1** | $b$ | $c$ từ bầu trời $S'$ | $(1, 1)$ |
| **R6.2** | $d$ (albedo shading) | $0$ | $(1, 1)$ |
| **R6.3** | $b + d$ | $c$ từ bầu trời $S'$ | $(1, 1)$ |
| **R6.4** | $b + d$ | $c$ từ bầu trời $S'$ | Gate độ nhạy trắc quang StreetCLIP |

1. **R6.1 — Sky-guided Harmonization:** Co vùng trời $S' = \operatorname{erosion}(S, r=3\text{ px})$, loại pixel $\min(Y(F), Y(T)) < 0.02$ hoặc $\max(F, T) \ge 0.99$. Nếu $|S'| < 1\%$ diện tích ảnh đặt $b=0, c=0$ và gắn cờ `sky_unavailable`. Đặt $q_j(V) = \ln(V_j + \varepsilon) - \ln(Y(V) + \varepsilon)$:
   $$b = \operatorname{clip}\!\Big(0.25 \cdot \operatorname{median}_{S'}[\ln(Y(F)+\varepsilon) - \ln(Y(T)+\varepsilon)],\; -\ln 1.15,\; \ln 1.15\Big)$$
   $$v_j = \operatorname{median}_{S'}[q_j(F) - q_j(T)], \qquad c_j = \operatorname{clip}\!\Big(0.25 \cdot (v_j - \bar{v}),\; -\ln 1.08,\; \ln 1.08\Big)$$
2. **R6.2 — Albedo-guided Local Shading Attenuation:** Ước lượng $\hat{A}$ từ ảnh nguồn $X$ (không phải $F$) bằng **NVIDIA DiffusionRenderer inverse** (`nexuslrf/diffusion_renderer-inverse-svd`, pass `diffuse_albedo`, 20 bước, 24 frame lặp ảnh tĩnh, pad đối xứng giữ tỷ lệ vào `512×512`, bỏ pad và bicubic resample về `1536×662`). Trên từng thành phần liên thông của đối tượng cha trong $M$, tạo mask hợp lệ $m$ ($Y(X), Y(\hat{A}) \ge 0.02$ và $\max(X) < 0.99$) và tính Gaussian chuẩn hóa theo mask $G_\sigma(f) = \text{Gaussian}_\sigma(m f) / (\text{Gaussian}_\sigma(m) + 10^{-6})$:
   $$s = \ln(Y(X)+\varepsilon) - \ln(Y(\hat{A})+\varepsilon), \quad s_{\text{fine}} = G_3(s), \quad s_{\text{local}} = G_{0.04 \min(H,W)}(s_{\text{fine}})$$
   $$d = \operatorname{clip}\!\Big(0.50 \cdot (s_{\text{local}} - s_{\text{fine}}),\; -\ln 1.20,\; \ln 1.20\Big)$$
   Đặt $d = 0$ ngoài $m$ hoặc khi khối lượng Gaussian của $m$ ở một trong hai thang $< 0.10$ ($\sigma_{\text{local}} = 26.48\text{ px}$).
3. **Bộ ghép chung (mọi biến thể):**
   $$a = \operatorname{clip}(w_M \, g_{\text{light}} \, l,\; -\ln 1.20,\; \ln 1.20), \qquad k = w_P \, g_{\text{color}} \, c$$
   $$V = F \odot \exp(k), \qquad U = \begin{cases} V \cdot \frac{Y(F)}{Y(V)} & \text{nếu } k \neq 0 \text{ và } Y(V) > 10^{-6} \\ F & \text{ngược lại} \end{cases}, \qquad \hat{F}_{\text{lin}} = \operatorname{clip}(U \cdot \exp(a),\; 0,\; 1)$$
   Trên vùng $L$, độ chói cuối được giới hạn thêm vào $[0.80\,Y(T), 1.20\,Y(T)]$ (mở rộng vừa đủ chứa $Y(F)$ tại biên lượng tử baseline để không làm đổi pixel zero-change) bằng hệ số vô sắc.
4. **R6.4 — Photometric Evidence Gating:** Sử dụng đúng cặp `(target y, confuser k1)` và StreetCLIP của B3 Stage 2 ($D(V) = \cos(V, y) - \cos(V, k_1)$). Với từng vùng/tile $i$ và nhánh $t \in \{\text{light}, \text{color}\}$, tạo ảnh perturbation $F_i^t$ bằng chính bộ ghép chung với gate $= 1$ trên vùng $i$ (nhánh còn lại $= 0$), encode sRGB đầy đủ:
   $$I_i^t = D(F) - D(F_i^t), \quad \tau_i^t = \max(10^{-4},\; Q_{0.90}^{\text{linear}}(I_{\text{ctrl}}^t)), \quad u_i^t = \frac{\max(0, I_i^t)}{\tau_i^t}, \quad g_i^t = \frac{1}{1 + u_i^t}$$
   Đối chứng dịch chuyển chính trường hiệu chỉnh log sang $4\text{–}8$ vị trí hợp lệ ngoài UI. Nếu vùng $< 0.25\%$ ảnh hoặc thiếu $4$ đối chứng thì khóa $g_i^t = 0$ (`NA`). Khi các tile cùng đối tượng cha giáp nhau, trường gate được làm mượt bằng nội suy khoảng cách geodesic trong dải $24\text{ px}$ không vượt qua $K$, UI, nhãn khác hay parent khác.
   > Lưu ý phương pháp: StreetCLIP chỉ dùng để tính gate trong `R6.4` và **không được dùng làm thước đo độc lập** cho chất lượng ảnh của chính `R6.4`.

### 2.4. Hai đối chứng chẩn đoán (tách khỏi bảng chính)

- **R6.4-Uniform (cả 20 slot):** Giữ nguyên tập vùng đủ điều kiện và các vùng `NA` bị khóa như `R6.4`, thay gate theo từng vùng bằng một hằng số duy nhất cho mỗi ảnh/nhánh bằng trung bình có trọng số $|w_M l|$ (light) hoặc $w_P \|c\|_2$ (color) nhằm tách đóng góp của **phân bổ không gian theo XAI** khỏi việc đơn thuần giảm biên độ toàn ảnh.
- **R6.3-Lstar (chỉ `C01–C10`, ngoại lệ experimental):** Giống `R6.3` nhưng cho phép vector màu $c$ tác động lên toàn bộ $M$ (gồm cả $L$) với trọng số $w_M$, giữ nguyên giới hạn luminance của $L$, $K$ và UI. Kết quả được tách riêng hoàn toàn khỏi bảng `R6.0–R6.4`.

---

## 3. Xác minh DiffusionRenderer Inverse & kiểm tra tiền đề

Trước khi chạy đủ 20 slot, checkpoint công khai được kiểm chứng độc lập trên fixture màu tổng hợp `1536×662` tại job `497268` ([albedo-fixture-verify.json](albedo-fixture-verify.json)):

| Hạng mục kiểm chứng | Giá trị xác minh thực tế |
|---|---|
| Checkpoint & Revision | `nexuslrf/diffusion_renderer-inverse-svd` @ `54243c27ad6299e43159410188403f7136b2dcba` |
| SVD Auxiliary Revision | `stabilityai/stable-video-diffusion-img2vid` @ `9cf024d5bfa8f56622af86c884f26a52f6676f2e` |
| Giấy phép | NVIDIA License (non-commercial research and evaluation) |
| SHA-256 `unet/diffusion_pytorch_model.safetensors` | `f9552d85fcac9d32ef643ba9f8ed663386706a3797162c1e844e26b19983ee84` |
| SHA-256 `vae/diffusion_pytorch_model.safetensors` | `af602cd0eb4ad6086ec94fbf1438dfb1be5ec9ac03fd0215640854e90d6463a3` |
| Cấu hình chạy thực tế | `pass_name = diffuse_albedo`, `fp16`, `20 steps`, `24 frames`, `seed = 42`, `512×512` reflect pad (`top=145, bottom=146`), `vae.enable_slicing()` + `enable_model_cpu_offload()` |
| Kiểm định encoding & kênh RGB trên fixture | Đỏ `(231.6, 25.3, 16.9)`, Xanh lá `(51.0, 176.8, 75.3)`, Xanh dương `(19.6, 53.8, 233.2)`; xám sáng `200 → 191.2` (`0.525` linear), xám tối `80 → 80.8` (`0.083` linear) ⇒ **xác nhận encoding sRGB uint8, thứ tự kênh RGB và căn chỉnh tọa độ** (giải mã bằng `srgb_to_linear` của repo). *Lưu ý:* phép kiểm fixture chỉ xác minh định dạng/encoding và alignment, **không** xác minh độ chính xác vật lý của diffuse albedo trên cảnh Street View thật do không có ground-truth intrinsic albedo |
| Hình học & tài nguyên trên H200 MIG `1g.18gb` | Khớp đúng `662×1536`, toàn bộ hữu hạn (`finite=True`), thời gian `34.28s`, đỉnh VRAM cấp phát `12.25 GiB` (tối đa `12.28 GiB` trên 20 ảnh thực) |
| Kiểm thử đơn vị & hồi quy CPU trên UIT | **7/7 PASS** (`tests/unit/test_round6_experimental.py`) và **171/171 PASS, 0 FAIL** toàn bộ `tests/unit tests/integration` (job `497310` & `497471`) |

---

## 4. Độ phủ miền (`K/L/R/M/P/S'`) — Điểm nghẽn cấu trúc quan trọng

Phân tích độ phủ từ 20 slot khóa cho thấy **ranh giới bảo toàn địa lý của GeoCERA thu hẹp mạnh không gian tác động của Round 6**:

| Tập con | $K$ (bảo toàn) | $\text{UI} \subset K$ | $L$ (Light only) | $R$ (Inpaint) | $M$ (miền relight) | $P = M \cap R$ (miền màu) | $S$ (trời R) | $S'$ hợp lệ | Slot có $M>0$ | Slot có $P>0$ & $S'\ge 1\%$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Condition A** (`n=10`) | **59.65%** | 6.16% | 21.71% | 18.64% | **17.72%** | **0.00%** | 18.64% | 17.55% | 8 / 10 | **0 / 10** |
| **Condition C** (`n=10`) | **56.37%** | 6.16% | 18.91% | 24.72% | **22.97%** | **5.58%** | 19.14% | 18.19% | 9 / 10 | **3 / 10** |
| **All** (`n=20`) | **58.01%** | 6.16% | 20.31% | 21.68% | **20.35%** | **2.79%** | 18.89% | 17.87% | **17 / 20** | **3 / 20** |

Các hệ quả trực tiếp cần ghi nhận trung thực:
1. **3/20 slot có $M = 0.0\%$ (`A03` Greenland, `A10` Mongolia, `C08` Egypt):** Toàn bộ nền đá, thảo nguyên, sa mạc thuộc $K$ hoặc nằm ngoài 7 lớp tiền cảnh của $M$, nên mọi biến thể Round 6 đều trả nguyên byte $F$ (no-op hợp lệ theo đặc tả).
2. **Nhánh đổi màu $c$ trên $P$ hoàn toàn không chạy ở Condition A (`0/10`):** Theo chính sách C2 hiện hành, mặt đường ở A bị giữ ở `Light only`, nên $P = M \cap R = \emptyset$ trên cả 10 ảnh Overcast.
3. **Ở Condition C, nhánh màu $c$ chỉ hoạt động trên đúng 3/10 slot (`C04`, `C05`, `C07`):** 5/10 slot có $P = 0\%$ (`C01, C02, C08, C09, C10`), còn 2 slot có $P > 0\%$ (`C03` với $P=21.5\%$ và `C06` với $P=8.0\%$) lại rơi vào `sky_unavailable` ($|S'| = 0.0\% < 1\%$) nên $b = 0, c = 0$.
4. **Cả `C01` (Curaçao) không nhận `R6.2`:** Dù $M = 13.8\%$, toàn bộ mặt đường và tường nhà nằm trong $K$ (`45.8%`), chỉ còn bụi cây `vegetation` nằm trong $M$; trên bụi cây tối này, DiffusionRenderer dự đoán `Y(Ahat) < 0.02` nên bị mask hợp lệ `m` loại khỏi ước lượng `R6.2` ($d \equiv 0$), chỉ còn $b = -0.0211$ tác động rất yếu lên bụi cây.

---

## 5. Kết quả định lượng

### 5.1. Kiểm chứng bất biến và an toàn kỹ thuật (`130` kết quả slot × biến thể)

Tổng cộng có **130 kết quả** trong [per-slot.csv](per-slot.csv) (`6 biến thể × 20 slot` cho `R6.0–R6.4`, `R6.4-Uniform` cộng `1 biến thể × 10 slot` cho `R6.3-Lstar` chỉ chạy trên `C01–C10`). Trên toàn bộ 130 kết quả này:
- `R6.0` khớp `R4.2` **20/20 bit-exact** (`output_pixel_hash`).
- `keep_pixel_error = 0.0000`, `ui_pixel_error = 0.0000`, `outside_M_pixel_error = 0.0000` (kiểm chứng các bất biến pixel theo thiết kế, không đồng nghĩa an toàn địa lý tuyệt đối).
- `pre_clip_fraction = 0.0000` (không có pixel nào vượt `[0, 1]` trước khi giới hạn $L$); tỷ lệ chạm giới hạn $[0.80, 1.20]\,Y(T)$ trên $L$ ở mức thấp (`mean = 0.58%` ở `R6.4`, `1.18%` ở `R6.3`).
- Bảo toàn kết cấu cao tần trên miền $M$ (`n = 111` dòng hợp lệ có $M > 0$ trong 130 kết quả; `n = 17` mỗi biến thể chính, `n = 9` cho `R6.3-Lstar`):
  - `M_highpass_corr`: trên toàn bộ `111` dòng hợp lệ có **min = `0.983636`** (`A07`, `R6.2`), max = `1.000000`; riêng `R6.4` (`n = 17`) có `mean = 0.996985`, `median = 0.997989`, **min = `0.987758`** (`C10`), `max = 1.000000`.
  - `M_lap_ratio`: trên toàn bộ `111` dòng hợp lệ nằm trong khoảng **`[0.976728, 1.036937]`** (`min` tại `C09/R6.1`, `max` tại `A07/R6.2`); riêng `R6.4` (`n = 17`) có `mean = 0.997678`, `median = 0.995835`, `min = 0.985287` (`C04`), `max = 1.020990` (`A07`).

### 5.2. Bảng tổng hợp các biến thể chính (`R6.0–R6.4`)

> Ghi chú thống kê: `mean ± std (median)`. Cột **Slot đổi (hash)** đếm chính xác số slot có `output_pixel_hash != R6.0` (trùng số slot có `changed_fraction > 0`); cần phân biệt thay đổi cấp pixel (kể cả thay đổi siêu nhỏ như `A01` ở `R6.4` chỉ đổi `0.0043%` pixel, `M_rgb_mae = 3.46e-5`, `LPIPS_F = 4.5e-8`, hay `C06` đổi `0.066%` pixel) với thay đổi có thể nhận biết bằng mắt thường. Các chỉ số `M_*` tính trên `n = 17` slot có $M > 0$ (`n = 8` ở A, `n = 9` ở C). `Internal Shading Local` là **chẩn đoán nội bộ** tính từ chính bản đồ albedo của DiffusionRenderer (`n = 14` All, `n = 6` A, `n = 8` C), không phải thước đo độc lập. `Sky–FG Chroma Dist` tính trên `n = 15` slot có cả $S'$ hợp lệ và $M > 0$ (`n = 8` A, `n = 7` C).

#### Toàn bộ 20 slot (`All`, `n=20`)

| Biến thể | Slot đổi (hash) | LPIPS `X→Syn` | LPIPS `T→Syn` | LPIPS `F→Syn` | DINOv3 Cosine | Depth Consist. | `M` RGB MAE (`n=17`) | `M` Highpass Corr mean / min (`n=17`) | Sky–FG Chroma Dist (`n=15`) | Internal Shading Local *(nội bộ, `n=14`)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **R6.0** (`R4.2`) | 0/20 | `0.0865±0.0570` (`0.0788`) | `0.0293±0.0272` (`0.0154`) | `0.0000` | `0.9890±0.0077` (`0.9918`) | `0.9909±0.0059` (`0.9914`) | `0.000` | `1.0000` / `1.0000` | `0.3865` | `0.2186` |
| **R6.1** (Sky) | 11/20 | `0.0868±0.0573` (`0.0789`) | `0.0295±0.0274` (`0.0155`) | `0.0001` (`0.0000`) | `0.9887±0.0081` (`0.9918`) | `0.9909±0.0059` (`0.9916`) | `0.257` | `0.9999` / `0.9993` | `0.3865` | `0.2186` |
| **R6.2** (Albedo) | 14/20 | `0.0878±0.0572` (`0.0803`) | `0.0304±0.0272` (`0.0161`) | `0.0012` (`0.0005`) | `0.9887±0.0074` (`0.9904`) | `0.9906±0.0060` (`0.9912`) | `0.803` | `0.9951` / `0.9836` | `0.3865` | `0.1847` (`-15.5%`) |
| **R6.3** (`R6.1+R6.2`) | 17/20 | `0.0880±0.0575` (`0.0805`) | `0.0306±0.0274` (`0.0162`) | `0.0012` (`0.0005`) | `0.9885±0.0077` (`0.9904`) | `0.9906±0.0060` (`0.9914`) | `0.989` | `0.9951` / `0.9838` | `0.3865` | `0.1848` (`-15.5%`) |
| **R6.4** (`R6.3+Gate`) | **16/20** | `0.0876±0.0575` (`0.0805`) | `0.0302±0.0274` (`0.0157`) | `0.0008` (`0.0003`) | `0.9889±0.0076` (`0.9918`) | `0.9906±0.0060` (`0.9913`) | `0.747` | `0.9970` / `0.9878` | `0.3865` | `0.1947` (`-10.9%`) |

#### Tách riêng Condition A (`Overcast`, `n=10`) và Condition C (`Twilight`, `n=10`)

| Tập con | Biến thể | LPIPS `X→Syn` | LPIPS `T→Syn` | LPIPS `F→Syn` | DINOv3 Cosine | Depth Consist. | Changed % | `M` RGB MAE | `M` `\|ΔlogY\|` | `M` Chroma L2 | Internal Shading Local *(nội bộ)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **A** | **R6.0** | `0.0383±0.0198` | `0.0235±0.0204` | `0.0000` | `0.9907±0.0053` | `0.9952±0.0025` | `0.00%` | `0.000` | `0.0000` | `0.0000` | `0.2068` |
| **A** | **R6.1** | `0.0384±0.0198` | `0.0236±0.0204` | `0.0000` | `0.9906±0.0053` | `0.9952±0.0024` | `4.66%` | `0.283` | `0.0051` | `0.0022` | `0.2067` |
| **A** | **R6.2** | `0.0393±0.0197` | `0.0247±0.0202` | `0.0011` | `0.9900±0.0056` | `0.9947±0.0027` | `4.46%` | `0.723` | `0.0124` | `0.0015` | `0.1681` |
| **A** | **R6.3** | `0.0394±0.0197` | `0.0247±0.0203` | `0.0011` | `0.9900±0.0055` | `0.9948±0.0026` | `7.55%` | `0.956` | `0.0165` | `0.0033` | `0.1684` |
| **A** | **R6.4** | `0.0390±0.0198` | `0.0243±0.0204` | `0.0007` | **`0.9905±0.0054`** | **`0.9949±0.0025`** | `6.04%` | `0.730` | `0.0128` | `0.0029` | `0.1852` |
| **C** | **R6.0** | `0.1347±0.0382` | `0.0350±0.0316` | `0.0000` | `0.9874±0.0092` | `0.9866±0.0052` | `0.00%` | `0.000` | `0.0000` | `0.0000` | `0.2275` |
| **C** | **R6.1** | `0.1353±0.0386` | `0.0354±0.0319` | `0.0002` | `0.9868±0.0098` | `0.9865±0.0052` | `6.29%` | `0.233` | `0.0057` | `0.0033` | `0.2274` |
| **C** | **R6.2** | `0.1362±0.0383` | `0.0362±0.0317` | `0.0012` | `0.9874±0.0086` | `0.9864±0.0055` | `7.58%` | `0.875` | `0.0197` | `0.0032` | `0.1971` |
| **C** | **R6.3** | `0.1367±0.0386` | `0.0365±0.0319` | `0.0013` | `0.9870±0.0092` | `0.9863±0.0055` | `10.59%` | `1.018` | `0.0235` | `0.0058` | `0.1971` |
| **C** | **R6.4** | `0.1362±0.0386` | `0.0361±0.0319` | `0.0009` | **`0.9873±0.0090`** | `0.9862±0.0053` | `8.48%` | `0.763` | `0.0175` | `0.0041` | `0.2018` |

### 5.3. Phân tích đóng góp của Photometric Evidence Gate (`R6.4` vs `R6.3` và `R6.4` vs `R6.4-Uniform`)

#### Thống kê phân bố Gate ([gate-diagnostics.csv](gate-diagnostics.csv))

- **Nhánh `light` (`102` cặp vùng-nhánh trên 20 slot):** `63` active (`61.8%`), `11` inactive no-op (`10.8%`), `28` bị khóa `NA` (`27.5%`, toàn bộ do diện tích `< 0.25%` ảnh — `too_small`). Trong `63` nhánh active, có **`27/63` (`42.9%`) thực sự bị giảm bởi bằng chứng StreetCLIP ($g < 1$)**; phân bố histogram `[0, 0.25): 1`, `[0.25, 0.50): 8`, `[0.50, 0.75): 7`, `[0.75, 1.0): 11`, `=1.0: 36`; mean $g = 0.8456$, median $= 1.0000$, min $= 0.0394$; tổng `567` lượt đánh giá StreetCLIP.
- **Nhánh `color` (`5` cặp vùng-nhánh trên `P`):** `2` active (`C04`, `C05`), `3` inactive no-op (`C03`, `C06` do `sky_unavailable`, `C07` biên độ nhỏ), `0` `NA`; **`1/2` bị giảm mạnh** (`C05` với $g = 0.1506$, `C04` giữ $g = 1.0000$); tổng `18` lượt đánh giá StreetCLIP.

#### So sánh ghép cặp `R6.4 vs R6.3` và đối chứng `R6.4 vs R6.4-Uniform` *(bảng chẩn đoán riêng)*

| Phép so sánh ghép cặp | Tập con | `Δ DINOv3` (mean / med / `+/-/=`) | `Δ Depth` (mean / med / `+/-/=`) | `Δ LPIPS(F→Syn)` | `Δ M_RGB_MAE` | `Δ Internal Shading Local` |
|---|---|---:|---:|---:|---:|---:|
| **`R6.4 − R6.3`** | All (`n=20`) | **`+0.000367`** / `+0.000012` (`+11/-5/=4`) | `-0.000004` / `+0.000001` (`+10/-6/=4`) | `-0.000404` (`+0/-16/=4`) | `-0.242` (`+0/-16/=1`) | `+0.0099` (`+11/-0/=3`) |
| **`R6.4 − R6.3`** | A (`n=10`) | **`+0.000437`** / `+0.000012` (`+6/-2/=2`) | `+0.000113` / `0.000000` (`+4/-4/=2`) | `-0.000444` (`+0/-8/=2`) | `-0.227` (`+0/-8/=0`) | `+0.0168` (`+5/-0/=1`) |
| **`R6.4 − R6.3`** | C (`n=10`) | **`+0.000298`** / `+0.000053` (`+5/-3/=2`) | `-0.000121` / `+0.000059` (`+6/-2/=2`) | `-0.000364` (`+0/-8/=2`) | `-0.255` (`+0/-8/=1`) | `+0.0047` (`+6/-0/=2`) |
| **`R6.4 − R6.4-Uniform`** | All (`n=20`) | **`+0.000085`** / `0.000000` (`+9/-3/=8`) | `-0.000035` / `0.000000` (`+6/-6/=8`) | `+0.000013` (`+9/-3/=8`) | `-0.025` (`+3/-9/=5`) | `+0.0010` (`+7/-4/=3`) |
| **`R6.4 − R6.4-Uniform`** | A (`n=10`) | `+0.000021` / `0.000000` (`+4/-0/=6`) | `+0.000020` / `0.000000` (`+2/-2/=6`) | `-0.000005` (`+3/-1/=6`) | `-0.028` (`+0/-4/=4`) | `+0.0016` (`+2/-2/=2`) |
| **`R6.4 − R6.4-Uniform`** | C (`n=10`) | **`+0.000149`** / `+0.000010` (`+5/-3/=2`) | `-0.000091` / `0.000000` (`+4/-4/=2`) | `+0.000031` (`+6/-2/=2`) | `-0.023` (`+3/-5/=1`) | `+0.0006` (`+5/-2/=1`) |

- **Độ lệch ngân sách chỉnh sửa thực tế giữa `R6.4` và `R6.4-Uniform` sau clipping & lượng tử hóa (`n = 17` slot có $M > 0$):** `mean ΔRGB_MAE(R6.4 − Uniform) = -0.0254 RGB`, `median = -0.0006 RGB`, `mean_abs = 0.0308 RGB`, `max_abs = 0.1410 RGB` (tại `A01`, nơi `R6.4_MAE = 3.5e-5` còn `Uniform_MAE = 0.1410`; ngoài ra `C07` chênh `-0.1035 RGB`, `A07` `-0.0821 RGB`, `C02` `-0.0813 RGB`); xét riêng `16` slot có đổi pixel, `mean_abs ΔRGB_MAE = 0.0327 RGB` và `mean_abs Δ|logY| = 0.00048`. Như vậy dù ngân sách danh nghĩa được cân bằng trước lượng tử hóa, **ngân sách RGB thực tế của `R6.4` vẫn thấp hơn nhẹ so với `Uniform` trên `9/17` slot** (so với `3` slot cao hơn và `5` slot hòa).
- **Đánh giá thống kê và độ nhạy outlier trung thực (hiệu đính từ CSV gốc):**
  - **`R6.4 vs R6.3` (`n = 20`):** `mean ΔDINO = +0.000367`, `median = +0.000012`, min `-0.000171`, max `+0.003651`, `+11/-5/=4`, kiểm định dấu ghép cặp hai phía chính xác (exact paired sign test) cho **`p = 0.210114`** (chưa đạt ý nghĩa thống kê). Đặc biệt, hiệu ứng trung bình bị chi phối mạnh bởi **một ngoại lệ duy nhất là `A01` (`ΔDINO = +0.003651`)**, chiếm **`49.72%`** tổng chênh lệch ròng toàn tập (`+0.007342`) và **`83.60%`** tổng chênh lệch ròng của Condition A. Khi loại `A01`, trung bình `All (n = 19)` giảm gần một nửa xuống `+0.000194` (median `+0.000003`), còn `Condition A (n = 9)` chỉ còn `+0.000080`.
  - **`R6.4 vs R6.4-Uniform` (`n = 20`):** `mean ΔDINO = +0.000085`, `std = 0.000209`, **`median = 0.000000`** (`median = +0.000020` trên `n = 12` slot khác 0), min `-0.000069`, max `+0.000858`. Kiểm định dấu ghép cặp hai phía chính xác `+9/-3/=8` cho **`p = 0.145996`** (chưa có ý nghĩa thống kê), trong khi Depth hòa (`+6/-6/=8`, mean `-0.000035`). Đáng chú ý, riêng hai slot **`C03 (+0.000408)` và `C07 (+0.000858)` đóng góp tới `74.51%`** tổng chênh lệch ròng (`+0.001266 / +0.001699`); bỏ hai slot này, `n = 18` chỉ còn mean `+0.000024` (median `0.000000`). Kết hợp với việc `R6.4` có `M_rgb_mae` thực tế nhỏ hơn nhẹ ở chính `A01, A07, C02, C03, C07`, **không thể kết luận XAI gate đã chứng minh ưu thế độc lập so với giảm cường độ đồng đều hay bảo đảm an toàn địa lý tuyệt đối**.

### 5.4. Đối chứng ngoại lệ `R6.3-Lstar` so với `R6.3` trên Condition C (`n=10`, tách riêng khỏi bảng chính)

| Biến thể (`C01–C10`) | Changed % | LPIPS `F→Syn` | DINOv3 Cosine | Depth Consist. | `M` RGB MAE (`n=9`) | `M` Chroma L2 (`n=9`) | Sky–FG Chroma Dist (`n=7`) | `M` Highpass Corr |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **R6.3** (chỉ màu trên $P$) | `10.59%` | `0.0013` | `0.9870±0.0092` | `0.9863±0.0055` | `1.018` | `0.0058` | `0.3356` | `0.9944` |
| **R6.3-Lstar** *(ngoại lệ màu trên $M$)* | `13.05%` | `0.0014` | `0.9869±0.0092` | `0.9864±0.0055` | `1.035` | `0.0107` | `0.3360` | `0.9944` |
| **Paired `Lstar − R6.3`** | `+2.46%` | `+0.000053` | `-0.000054` (`+2/-5/=3`) | `+0.000097` (`+6/-1/=3`) | `+0.017` | `+0.0049` | `+0.000415` (`+4/-3/=0`) | `0.0000` |

**Kết luận về `R6.3-Lstar`:** Mở rộng vector màu $c$ sang vùng $L$ làm tăng `M_chroma_l2` gần gấp đôi (`0.0058 → 0.0107`) mà vẫn giữ `Keep = 0` và kết cấu nguyên vẹn, nhưng **không tạo cải thiện đáng kể về độ chân thực cảnh chạng vạng** (thậm chí làm giảm nhẹ DINO ở `5/7` slot đổi và tăng nhẹ `sky_fg_chroma_dist`). Nguyên nhân cốt lõi là bầu trời chạng vạng của `R4.2` vốn có sắc độ $v_j$ rất nhẹ, sau khi nhân hệ số giảm chấn `0.25` thì $\|c\|_2$ chỉ còn khoảng `0.004–0.025` (trung bình `0.0106`), quá nhỏ để tạo sắc ánh sáng môi trường nhìn thấy rõ.

### 5.5. Phân rã theo lớp ngữ nghĩa trong $M$ ([class-breakdown.csv](class-breakdown.csv))

| Lớp ngữ nghĩa | Số slot | Tổng pixel | `R6.3` MAE / `\|ΔlogY\|` / Highpass | `R6.4` MAE / `\|ΔlogY\|` / Highpass | `R6.3-Lstar` *(C only)* MAE / Chroma L2 |
|---|---:|---:|---|---|---|
| `house` | 7 | `422,874` | `3.033` / `0.0511` / `0.9869` | **`2.035` / `0.0350` / `0.9938`** | `2.035` / `0.0193` |
| `building` | 2 | `388,144` | `1.562` / `0.0299` / `0.9874` | `1.542` / `0.0295` / `0.9878` | `1.662` / `0.0114` |
| `road` | 13 | `1,506,990` | `1.237` / `0.0258` / `0.9868` | **`0.822` / `0.0174` / `0.9920`** | `1.065` / `0.0083` |
| `tree` | 15 | `1,715,184` | `0.378` / `0.0096` / `0.9991` | `0.313` / `0.0080` / `0.9994` | `0.560` / `0.0085` |
| `vegetation` | 1 | `104,564` | `0.155` / `0.0072` / `0.9995` | `0.000` / `0.0000` / `1.0000` | `0.243` / `0.0177` |

Nhận xét: `house` chịu mức chỉnh lớn nhất ở `R6.3` (`3.033 RGB`) và đồng thời là lớp được `R6.4` điều tiết mạnh nhất (`-32.9%` xuống `2.035 RGB`, nâng `highpass_corr` từ `0.9869 → 0.9938`), tiếp theo là `road` (`-33.5%` xuống `0.822 RGB`). Điều này nhất quán với việc các mặt tiền nhà đặc trưng địa phương mang tín hiệu địa lý mạnh đối với StreetCLIP.

---

## 6. Đánh giá định tính trực quan đủ 20/20 slot (Agent Review)

> [!NOTE]
> Toàn bộ 20/20 bảng so sánh native và các crop 1:1 bên dưới được **agent trực tiếp kiểm tra** (lưu chi tiết từng slot tại [visual-review.csv](visual-review.csv)). Đây là **qualitative review của agent, không phải kết quả human evaluation độc lập**. Gallery [index.html](index.html) đã tích hợp sẵn **chế độ Blind Review** với thứ tự xáo trộn cố định theo seed (`20261224`) và nút **Reveal ID** để người dùng chấm độc lập sau.

### 6.1. Trường hợp thành công nhẹ tiêu biểu — `A07` (Jersey) và `C07` (Dominican Republic)

- **`A07` (Overcast, Tail, `M=27.5%, P=0.0%`):** Ca có hiệu ứng nén bóng rõ nhất nhóm A. Bản đồ `Diffuse Albedo` giữ nguyên vân gạch đá và tách sạch bóng nắng dưới mái hiên trắng cũng như bóng đổ của chiếc xe đỏ trên mặt đường. `R6.3` nâng nhẹ bóng gắt (`M_MAE = 3.39`) nhưng làm DINO giảm `0.9842 → 0.9829` và Depth `0.9962 → 0.9920`. Ở `R6.4`, bản đồ `Gate Light` giảm riêng bức tường đá cao bên trái xuống mức cam (`~0.5`) trong khi vẫn giữ nguyên hiệu chỉnh trên mặt đường (`~1.0`), giúp phục hồi DINO (`0.9834`) và Depth (`0.9938`), không halo hay mờ vân đá ở crop 1:1.

![A07 Highlight 1:1](highlights/highlight-A07.jpg)
![A07 Diagnostic Maps](maps/maps-A07.jpg)

- **`C07` (Twilight, Tail, `M=25.9%, P=7.9%`):** Ca minh họa rõ nhất cơ chế gating chọn lọc trong nhóm C. Mặt đường thuộc `P` (màu xanh ngọc trên bản đồ miền) còn hai dãy nhà thuộc `M ∩ L`. `R6.3` làm dịu bóng gắt dưới mái hiên ngôi nhà màu hồng bên phải và trên mặt đường (`M_MAE = 1.97`) nhưng DINO giảm `0.9862 → 0.9857`. `R6.4` nhận diện đúng mặt tiền ngôi nhà hồng đặc trưng vùng Caribe và giảm gate về mức cam (`~0.45`) trong khi giữ xanh (`~1.0`) trên đường và tường trái, giúp DINO đạt **`0.9866` (cao hơn cả `R6.0` và `R6.4-Uniform = 0.9857`)** cùng Depth `0.9931`. Tuy nhiên, so sánh `R6.3-Lstar` với `R6.3` cho thấy sắc chạng vạng trên tường hầu như không khác biệt bằng mắt thường do $\|c\|_2 = 0.0247$ quá nhỏ.

![C07 Highlight 1:1](highlights/highlight-C07.jpg)
![C07 Diagnostic Maps](maps/maps-C07.jpg)

### 6.2. Các ca cải thiện cục bộ sạch khác — `A08`, `C05`, `C10`

- **`A08` (Costa Rica, `M=33.1%`):** Làm dịu đều các mảng bóng cây lốm đốm trên vạch qua đường và bó vỉa xanh/vàng (`LPIPS_F = 0.0036`), Depth còn tăng nhẹ (`0.9954 → 0.9958`), vạch sơn trắng giữ sắc nét. Vết nén ô vuông nhỏ trên nhựa đường ở crop 1:1 đã có sẵn từ `R6.0` (ảnh gốc Street View), không do R6 tạo ra.
- **`C05` (Northern Mariana Islands, `M=26.7%, P=14.0%`):** Một trong 3 slot có nhánh màu `P` hoạt động; `R6.4` chủ động hạ gate màu xuống `0.15` giúp DINO đạt `0.9749` (cao hơn `R6.0 = 0.9742` và `R6.3 = 0.9735`), nhưng hiệu ứng trên ảnh 1:1 rất nhẹ.
- **`C10` (Laos, `M=34.5%`):** Nâng nhẹ vùng bóng tối sâu dưới mái hắt mặt tiền kính (`LPIPS_F = 0.0018–0.0019`), không halo quanh xe tuk-tuk hay khung kính.

![A08 Highlight 1:1](highlights/highlight-A08.jpg)
![C05 Highlight 1:1](highlights/highlight-C05.jpg)
![C10 Highlight 1:1](highlights/highlight-C10.jpg)

### 6.3. Các ca thất bại / giới hạn cấu trúc tiêu biểu — `A03` (Greenland) và `C01` (Curaçao)

- **`A03` (Overcast, Tail, `M=0.0%, K=70.4%` — giới hạn bóng trong $K$):** Hình `Diffuse Albedo` cho thấy DiffusionRenderer tách rất tốt bóng nắng gắt của vách đá, ống dẫn và bóng xe chụp trên đường mòn. **Tuy nhiên toàn bộ các bề mặt này đều nằm trong $K$** (địa hình tự nhiên ngoài 7 lớp tiền cảnh của $M$), nên `d_map`, `Illum a` và `Gate Light` trống hoàn toàn (`0.0%`). Mọi biến thể trả đúng nguyên byte `R6.0` và toàn bộ bóng nắng gắt vẫn còn nguyên.

![A03 Highlight 1:1](highlights/highlight-A03.jpg)
![A03 Diagnostic Maps](maps/maps-A03.jpg)

- **`C01` (Twilight, Tail, `M=13.8%, P=0.0%` — đường và tường nằm trong $K$):** Ở ảnh Curaçao, **cả mặt đường nhựa lẫn tường rào/nhà màu kem đều thuộc $K$ (`45.8%`)**. Phần $M = 13.8\%$ chỉ gồm bụi cây rậm bên trái và tán cây xa (`vegetation`), nơi bản đồ `Diffuse Albedo` có `Y(Ahat) < 0.02` nên bị mask hợp lệ `m` loại khỏi `R6.2`. Vì vậy `d_map` bằng 0 toàn ảnh, chỉ còn mức tối nhẹ `b = -0.0211` phủ lên bụi cây (`M_MAE = 0.19` ở `R6.3`, `0.04` ở `R6.4`). Ngay cả ngoại lệ `R6.3-Lstar` (`M_MAE = 0.26`) cũng không tạo được đồng bộ ánh sáng chạng vạng lên đường hay tường nhà.

![C01 Highlight 1:1](highlights/highlight-C01.jpg)
![C01 Diagnostic Maps](maps/maps-C01.jpg)

---

## 7. Chi phí tính toán và thống kê Slurm trên UIT

Toàn bộ thử nghiệm chạy trên node `h200node01` (chủ yếu profile `mig1-18`, H200 `1g.18gb`), tách biệt hoàn toàn trong `/tmp/geocera-r6-659443856`, không đụng chạm thư mục core hay các job Phase 6. Chi tiết từng job (kể cả mọi lần thử lỗi và hủy) nằm trong [gpu-accounting.csv](gpu-accounting.csv):

| Nhóm job | Số job | Thời gian wall (s) | MIG-device-hours | Peak VRAM alloc | Ghi chú |
|---|---:|---:|---:|---:|---|
| Compute thành công (`497310, 497311, 497312, 497472, 497473, 497474`) | 6 | `1,133 s` | `0.3147 h` | `12.28 GiB` | Albedo 18 slot (`367s + 361s`), preflight + `171/171` pytest (`103s`), run A/C (`181s + 96s`), export 383 file (`25s`) |
| Compute lỗi / chạy dở đã reuse cache (`497099, 497141, 497183, 497225, 497268, 497313, 497314`) | 7 | `622 s` | `0.1728 h` | `15.9 GiB` *(trước slicing)* | Gồm tải 6.3 GB weights (`497141`), fixture + A01/C01 albedo (`497268`), A02 (`497313`), C02–C07 (`497314`), sửa OOM bằng `vae.enable_slicing()` + CPU offload và sửa key `a_map` cho slot `M=0` |
| Helper / log / sync / transfer `srun` | 12 | `31 s` | `0.0086 h` | `NA` | Kiểm tra log, đồng bộ patch, tải bundle đã kiểm SHA-256 |
| Cancelled (`497087` `mig2-35`, `497088` pending) | 2 | `2 s` | `0.0006 h` | `NA` | Chuyển sang `mig1-18` (4 CPU / 16G RAM) để tối ưu billing và tránh chờ |
| **Tổng cộng toàn chiến dịch (27 job)** | **27** | **`1,788 s` (`29.8 phút`)** | **`0.4967 h`** | **`12.28 GiB`** *(ổn định)* | **Chi phí thực thi mỗi slot:** Albedo `33.47s` (`32.4–34.1s`) + Relight/StreetCLIP/Stage 4 `22.59s` (`6.1–39.1s`) ≈ **`56.1s/slot`** |

---

## 8. Hạn chế, vấn đề còn mở và đề xuất

### 8.1. Hạn chế trung thực
1. **Tác động thị giác quá nhẹ so với chi phí:** Với các ngưỡng an toàn đã khóa (`0.25` hệ số trời, biên `±ln 1.15 / ±ln 1.08 / ±ln 1.20`), mức thay đổi thực tế rất nhỏ (`LPIPS_F = 0.0008–0.0012`, `M_rgb_mae ≈ 0.75–0.99 RGB`). Trong phần lớn 20 ảnh, mắt thường khó thấy cải thiện rõ về không khí Overcast hay Twilight so với `R4.2`, trong khi chi phí tăng thêm `~33.5s/ảnh` (`12.28 GiB` VRAM) cho DiffusionRenderer và `~29` lượt StreetCLIP/ảnh cho `R6.4`.
2. **Trần cấu trúc do vùng $K$ và phân quyền C2:** Trung bình `58.01%` diện tích ảnh nằm trong $K$ (không được phép chạm), gồm nhiều nguồn bóng nắng gắt nhất (đá/đất ở `A03`, đường/tường ở `C01`, địa hình tự nhiên ở `A10`, `C08`). Nhánh màu `P` thậm chí có độ phủ `0%` trên toàn bộ Condition A và chỉ chạy trên `3/20` ảnh toàn tập.
3. **Tín hiệu sắc độ bầu trời yếu ở `R4.2`:** Ngay cả khi mở khóa màu trên toàn bộ $M$ (`R6.3-Lstar`), vector $c$ thu từ bầu trời Twilight của `R4.2` quá yếu (`|c| ≈ 0.011`) để đồng bộ sắc thái hoàng hôn cho tiền cảnh.
4. **Quy mô mẫu chẩn đoán:** Tập 20 slot chỉ đủ để kiểm chứng cơ chế và loại bỏ giả thuyết yếu; không thể tuyên bố tính mới hay khả năng tổng quát hóa trên toàn tập Train hay hiệu quả phân loại downstream.

### 8.2. Đề xuất phương án tiếp theo
1. **Giữ nguyên `R4.2` làm baseline chính thức cho core integration và official pilot — KHÔNG tích hợp Round 6 vào core.** Tỷ lệ lợi ích thị giác / chi phí GPU của Round 6 hiện tại chưa đủ thuyết phục để thêm phụ thuộc DiffusionRenderer (giấy phép non-commercial NVIDIA, cần nhánh `diffusers==0.32.0` tách biệt khỏi môi trường khóa `diffusers==0.39.0` của GeoCERA) và tăng gấp nhiều lần thời gian chạy trên 1.957 slot chính thức.
2. **Nếu lưu giữ một cấu hình tham khảo trong nhánh experimental của Round 6, `R6.4` là lựa chọn bảo thủ hơn `R6.3`:** `R6.4` thỏa mãn các bất biến cứng đã kiểm chứng (`Keep=0`, `UI=0`, `pre_clip=0%`, `M_highpass_corr` mean `0.9970` / min `0.9878`) và hạn chế bớt mức giảm DINO của `R6.3` trên một số ca như `A01, A07, C05, C07` — nhưng **chưa chứng minh được ưu thế độc lập có ý nghĩa thống kê** so với `R6.4-Uniform` (`p = 0.146`, `74.5%` mức chênh tập trung ở `C03/C07` và ngân sách RGB thực tế của `R6.4` hơi nhỏ hơn) hay `R6.3` (`p = 0.210`, `49.7%` tập trung ở `A01`). Xem tiếp phân tích tách bạch Albedo và độ nhạy siêu tham số ở **Round 6.1** (`reports/phase5-refinement-round6-1/README.md`).
3. **Nếu muốn nghiên cứu tiếp relighting trong tương lai (sau pilot chính thức):** Cần giải quyết trực tiếp hai nguyên nhân gốc thay vì nới nhẹ ngưỡng hậu xử lý: (i) thiết kế rõ ranh giới xem bóng đổ trên địa hình/tường trong `K` có nên chấp nhận chỉnh vô sắc siêu nhẹ hay giữ nguyên tắc bảo toàn địa lý tuyệt đối như hiện nay, và (ii) nguồn tín hiệu màu môi trường cho Twilight không thể chỉ lấy `0.25 × median` từ bầu trời ít bão hòa của SD1.5 hiện tại.
