# Phase 5 — Generation Refinement Round 8.1: Overcast Prompt × CFG Sensitivity & Seed Robustness

> **Trạng thái nghiệm thu & phạm vi:** Thí nghiệm exploratory độc lập thuộc Phase 5 trên đúng **10 slot B3 Condition A (`A01–A10`)** đã khóa (`3` seed × `9` biến thể = **270 logical outputs**). **`R4.2` vẫn là baseline chính thức**; **`R8.6` vẫn là candidate riêng của Condition C**. Không sửa core pipeline, `configs/base.json`, `configs/r42.json`, bộ bốn tài liệu kiến trúc/đặc tả/kế hoạch/tasks hay artifact lịch sử; không chạy B/C/D, official pilot, classifier hay lấy mẫu tập xác nhận mới; toàn bộ công việc Phase 6 trên UIT và local được giữ nguyên vẹn.

---

## 1. Tóm tắt kết quả chính (Executive Summary)

1. **H1 (`P1 — Cloud Coverage` cải thiện độ phủ mây so với `P0 — Baseline G1`) — BỊ BÁC BỎ (Falsified):**
   - Ở **cả ba mức CFG (`4.0, 6.5, 9.0`)**, prompt dài hơn `P1` (`70` token so với `56` token của `P0`) **kém hơn `P0` một cách nhất quán** trên mọi chỉ số Overcast:
     - Main effect `P1 − P0` (factorial 3×3, $n = 10$ nguồn): `Blue Sky Frac` tăng `+0.0145` ($d_z = +0.66$, $p = 0.0391$ — để sót **nhiều** trời xanh hơn), `Cloud Coverage Proxy` giảm `−0.0154` ($p = 0.0215$), `Cloud Structure |∇L*|` giảm `−0.0080` ($d_z = −0.78$, $p = 0.0215$), `Sky−FG ΔE76` xấu đi `+0.1591` ($p = 0.0215$), và `StreetCLIP Overcast−Sunny` giảm `−0.0007` ($d_z = −0.77$, $p = 0.1094$; tại `CFG=9.0` là `A8.5 − A8.2 = −0.0007`, thắng/hòa/thua `1/0/9`, $p = 0.0215$).
   - **Cơ chế:** Chèn mệnh đề mô tả khí tượng dài (`"a continuous blanket of layered grey stratiform clouds extending to the horizon, subtle variations in cloud thickness"`) làm loãng chú ý CLIP lên các token cốt lõi về trời âm u.
2. **H2 (`P2 — Diffuse Illumination` cải thiện tính nhất quán ánh sáng bầu trời–tiền cảnh) — HIỆU ỨNG BẰNG KHÔNG (Null / No-op):**
   - `A8.7 − A8.0` (`P2 vs P0` ở `CFG=6.5`): `LPIPS vs A8.0 = 0.0002`, `StreetCLIP Overcast−Sunny = +0.0000` (`5/0/5`, $p = 1.0$), `Sky−FG ΔE76 = +0.0010` ($p = 0.3438$), `FG Local Shadow Contrast = +0.0007` (`1/9/0`, $p = 1.0$), `DINOv3 = −0.0000`. Tại `CFG=9.0`, `A8.8 − A8.2` cũng tương đương (`CLIP Ov−Sun = −0.0000`, $p = 0.7539$).
   - **Cơ chế cấu trúc (trả lời Q6):** Theo phân tích vùng quyền `K / L / R_sky / R_nonsky`, **10/10 slot Condition A có `R_nonsky = 0.0%`**. Toàn bộ tiền cảnh (nhà, đường, cây, địa hình) nằm trọn trong `K` (`29.6%–73.7%`, `MAE vs T = 0.0000`) hoặc `L` (`0.0%–55.5%`, `MAE vs T = 0.0076` bất biến giữa cả 9 biến thể do $S_L = 0$), và **100.0% pixel bóng nắng tối ($L^* < 25$) nằm trong `K/L`** (riêng `A03`, `A05`, `A09`, `A10` là **100.0% trong `K`**). Do đó prompt diffuse illumination không có bất kỳ pixel tiền cảnh nào được quyền inpaint để làm dịu bóng đổ.
3. **H3 (Ảnh hưởng của `CFG ∈ {4.0, 6.5, 9.0}`) — ĐƯỢC XÁC NHẬN, CÙNG CHIỀU VỚI CONDITION C (`R8.6`) NHƯNG CHI PHÍ `DINOv3` THẤP HƠN 3.5×:**
   - Trong phân tích factorial 3×3 (`All`, $n = 10$ nguồn), **CFG chi phối hầu hết phương sai trong-nguồn** ($\eta^2_{\text{within, CFG}} = 0.46$ trên `CLIP Overcast−Sunny`, `0.49` trên `Cloud Structure |∇L*|`, `0.47` trên `Sky Laplacian Ratio`, `0.40` trên `Sky−FG ΔE76`, `0.42` trên `LPIPS_X`, `0.33` trên `DINOv3`), trong khi Prompt rất nhỏ (`0.00–0.04`) và **tương tác `Prompt × CFG` gần như bằng 0 (`0.00` trên toàn bộ chỉ số chính)**.
   - **Tăng CFG `6.5 → 9.0` trên `P0` (`A8.2 − A8.0`):**
     - `StreetCLIP Overcast−Sunny`: `0.0081 → 0.0094` (`+0.0013`, $d_z = +1.82$, **thắng `10/10` ảnh nguồn**, $p = 0.0020$, `LOO = [+0.0012, +0.0014]`, ảnh đóng góp lớn nhất `A07` chỉ chiếm `18%`).
     - `Blue Sky Fraction`: `0.2808 → 0.2630` (`−0.0178`, **`0/1/9`** — cải thiện trên `9/9` nguồn không hòa, $p = 0.0039$; trên `A03` giảm mạnh `0.1819 → 0.0747`).
     - `Cloud Coverage Proxy`: `0.6452 → 0.6673` (`+0.0221`, **`9/0/1`**, $p = 0.0215$).
     - `Cloud Structure |∇L*|`: `0.4432 → 0.4674` (`+0.0242`, $d_z = +0.98$, **`9/0/1`**, $p = 0.0215$) và `sky_L_std`: `6.67 → 6.93` — xác nhận **cấu trúc mây thực sự thay đổi**, không chỉ giảm bão hòa phẳng.
     - `Sky−FG ΔE76`: `34.21 → 33.85` (`−0.355`, $d_z = −0.88$, **`1/0/9`**, $p = 0.0215$); `CLIP Natural−Artificial` ổn định (`0.0173 → 0.0172`, `5/0/5`, $p = 1.0$).
     - **Đánh đổi bảo toàn địa lý:** `DINOv3` chỉ giảm **`−0.0009`** (`0.9908 → 0.9900`, `2/0/8`, $p = 0.1094$ — nhỏ hơn 3.5× so với `−0.0032` của `R8.6` ở Condition C), `Depth` giảm `−0.0003` (`0.9946 → 0.9943`, $p = 0.3438$), `FG Highpass Corr = 0.9999` bất biến, `Keep = 0`, `UI = 0`.
   - **Giảm CFG `6.5 → 4.0` (`A8.1 − A8.0`):** Chỉ tăng rất nhẹ `DINOv3` (`+0.0005`, `6/0/4`, $p = 0.7539$) trong khi làm xấu đáng kể mọi chỉ số Overcast (`CLIP Ov−Sun −0.0017`, `1/0/9`, $p = 0.0215$; `Blue Sky +0.0245`, `9/1/0`, $p = 0.0039$) và cho bầu trời xám nhạt, thiếu độ chân thực hơn.
4. **Đề xuất duy nhất (Q9 — thận trọng, chưa promote vào core):**
   - **`A8.2` (`P0 — Baseline G1` + `CFG = 9.0`, giữ nguyên `depth_scale = 0.85` toàn cục và `gain = 0.80`)** là **candidate exploratory duy nhất** có cơ sở tốt hơn `R4.2` để mang sang kiểm chứng ngoài mẫu / official pilot (cùng xu hướng với `R8.6` của Condition C mà không cần mở rộng prompt).
   - **Cảnh báo trực quan 1:1 (từ agent visual review đủ 270/270 output):** Ở `CFG = 9.0`, mây tối và dày hơn làm tăng nhẹ độ tương phản của vệt biên kế thừa ~2–4 px dọc dãy núi (`A03`), dây điện mỏng (`A06`) và chao đèn (`A07`), đồng thời làm nổi bật hơn mâu thuẫn vốn có giữa bầu trời âm u và tiền cảnh nắng gắt bị khóa trong `K/L` (`A03`, `A07`). Do đó **`R4.2` (`A8.0`, `CFG = 6.5`) vẫn là baseline chính thức** và kết luận này **không** tuyên bố generalization từ 10 ảnh exploratory.

---

## 2. Thiết kế thí nghiệm, khóa tham số & xác minh tái lập

### 2.1. Cấu hình cố định (kế thừa trực tiếp `configs/r42.json` Condition A)

| Tham số | Giá trị khóa | Ghi chú |
| --- | --- | --- |
| Mô hình & Scheduler | SD1.5 Inpainting + ControlNet Depth (`DPM-Solver++`, 50 bước) | Khóa `locks/model-weights.lock.json` (`4b53e188...`) |
| Tham số Condition A cố định | `gain = 0.80`, `depth_scale = 0.85` (toàn cục), `gamma = 1.0`, `tau_light = 0.5` | **Không** Spatial ControlNet, **không** R6 relighting, **không** RMS hook |
| Adaptive Strength Bounds | Sky/Cloud `[0.45, 0.80]`, Road `[0.00, 0.35]`, Sidewalk `[0.00, 0.30]` | Neumann smoothing `600/160` (`alpha = 0.24`), feather `24 px` |
| Độ phân giải & bất biến | Native `1536×662`, `Keep error = 0`, `UI error = 0` | Cùng segmentation/depth/evidence/K-L-R của `R4.2` |
| Tập dữ liệu & Seeds | 10 slot B3 `A01–A10` × 9 variants × 3 seeds = **270 logical outputs** | `s0`: `noise_seed` gốc R4.2; `s1/s2`: `child_seed(42, "round8-1-overcast-seed", [sample_id, slot_id, rep])` |

### 2.2. Ma trận 3×3 (`Prompt × CFG`) & kiểm tra tokenizer SD1.5 (`truncation=False`)

Cả 3 prompt sau khi ghép đủ prefix/suffix và negative chung của pipeline đều **nằm gọn trong giới hạn `77` token của CLIP SD1.5** (`token-check.json`, `all_within_limit = true`) nên **không cần rút gọn hay chỉnh sửa câu chữ**:

| Prompt ID | Tên | Positive tokens (đầy đủ) | Negative tokens (đầy đủ) | Biến thể tương ứng (`CFG = 4.0 / 6.5 / 9.0`) |
| --- | --- | ---: | ---: | --- |
| `P0` | Baseline G1 | `56 / 77` | `49 / 77` | `A8.1` (`4.0`) · **`A8.0` (`6.5`, Baseline R4.2)** · **`A8.2` (`9.0`)** |
| `P1` | Cloud Coverage | `70 / 77` | `49 / 77` | `A8.3` (`4.0`) · `A8.4` (`6.5`) · `A8.5` (`9.0`) |
| `P2` | Diffuse Illumination | `68 / 77` | `49 / 77` | `A8.6` (`4.0`) · `A8.7` (`6.5`) · `A8.8` (`9.0`) |

- Negative prompt condition A cố định (khớp `configs/r42.json`): `"blue sky, direct sunlight, bright sunshine, hard shadows"` (`49/77` tokens khi ghép negative chung).
- Bộ prompt đánh giá `StreetCLIP` (`protocol-manifest.json`, tách biệt hoàn toàn với generation prompts, độ dài tối đa `13/77` tokens):
  - `overcast_natural` (3 câu): `"a street photo taken on a cloudy grey overcast day"`, `"an outdoor road scene beneath heavy gloomy overcast skies"`, `"a documentary street view under dull cloudy weather"`.
  - `sunny_clear` (3 câu): `"a street photo taken under bright clear blue sunny skies"`, `"an outdoor road scene in strong direct afternoon sunlight"`, `"a sunny clear day street view with crisp dark shadows"`.
  - `artificial_overcast` (2 câu): `"a heavily desaturated flat washed-out fake grey photo"`, `"a surreal artificial painting of dramatic CGI storm clouds"`.

### 2.3. Kiểm chứng Parity, GPU Smoke, Unit Tests & Accounting UIT

- **Regression Tests:** `18/18` unit tests Round 8.1 + Round 8 + Round 7 và **`193/193`** toàn bộ `tests/unit` + `tests/integration` PASS trên UIT (`job 503602`).
- **Live GPU Smoke (`job 504287`, `COMPLETED 0:0`, `smoke-verification.json`):** **`8/8` ca kiểm chứng trực tiếp đều PASS** — 4 ca fresh inference `A8.0 s0` trên `A01, A03, A04, A05` khớp **bit-exact** với `R4.2` (`bit_exact_with_r42 = true`, không phụ thuộc copy cache), và 4 ca kiểm chứng phân kỳ `A8.1, A8.2, A8.4, A8.7` trên `A03` khác `R4.2` (`false`), tất cả `Keep = 0`, `UI = 0`.
- **Reproducibility (`reproducibility.csv`):** `30/30` cặp `(slot, seed)` dùng đúng một tensor nhiễu ban đầu (`all_9_variants_same_noise_tensor = true`), `10/10` `A8.0 s0` đạt **bit-exact parity** với `R4.2` đã công bố, `9/9` hash output riêng biệt trên mỗi `(slot, seed)`, `270/270` đạt `Keep error = 0` và `UI error = 0`.
- **Cache & Chi phí GPU (`cache-accounting.csv`, `gpu-accounting.csv`):**
  - Toàn bộ thí nghiệm chạy cách ly trong `/tmp/geocera-r8-1-659443856` trên `h200node01` (`gpu:mig1-18:1`), sử dụng **`0` byte trên `/datastore`**, không ảnh hưởng các job Phase 6.
  - **Cache:** `260` lượt diffusion mới (`5,116.48 s`, trung bình `19.68 s/ảnh`, peak VRAM `5.92 GB`) + `10` lượt tái sử dụng `reused_r81` (`A8.0 s0` sinh sạch trong lần chạy chuẩn bị `509737–509746`, đã xác minh bit-exact với `R4.2`; `reused_r42 = 0` vì proposal R4.2 lịch sử nằm ở scratch cũ đã được dọn và key mới độc lập nên được tái tạo & kiểm chứng parity). Metric GPU chấm đủ `270` ảnh duy nhất (`152.33 s`, peak VRAM `3.60 GB`, `0` dedup hit vì cả 9 cấu hình tạo ra 9 ảnh riêng biệt trên mọi slot–seed).
  - **Minh bạch Slurm Accounting (`gpu-accounting.csv`):**
    - Pipeline sản xuất cuối cùng (`504287` smoke `1,408 s` + `510027–510036` 10 slot `6,761 s` + `510037` export `120 s`): **`8,289 s` = `2.3025` MIG-18GB-device-hours**.
    - Các job chuẩn bị/test/thử lỗi trước đó (`503117..510536`, bao gồm token check `503409`, full regression `503602`, 2 lần sửa lỗi code `505093–505102` và `509737–509746`, probes và srun IO): **`17,284 s` = `4.8011` MIG-18GB-device-hours**.
    - **Tổng toàn bộ job Slurm Round 8.1:** **`25,573 s` = `7.1036` MIG-18GB-device-hours**.

---

## 3. Phân tích định lượng

> **Nguyên tắc thống kê bắt buộc:** Toàn bộ kiểm định paired, factorial và tổng hợp bảng dưới đây đều **trung bình hóa 3 seed theo từng ảnh nguồn trước khi suy luận** ($n = 10$ nguồn cho `All`, $n = 6$ cho `High_sky_ge15pct` [`A02, A03, A05, A06, A07, A10`], $n = 4$ cho `Low_sky_lt15pct` [`A01, A04, A08, A09`]). Tuyệt đối **không** coi 270 output là 270 mẫu độc lập. Các so sánh được phân tầng rõ thành **Primary** (7 cặp kiểm định trực tiếp H1/H2/H3) và **Exploratory** (6 cặp chéo); với $n = 10$ và nhiều chỉ số, mọi $p$-value (exact two-sided sign test) đều chưa hiệu chỉnh multiple testing và mang tính định hướng exploratory.
>
> **Cảnh báo về proxy metrics:**
> - `sky_cloud_coverage_proxy` ($C^* \le 12 \land b^* \ge -8$ trên toàn mask bầu trời) chỉ là **proxy đo màu phi-xanh dương**, không phải độ che phủ mây khí tượng vật lý; phải diễn giải đồng thời với `sky_cloud_structure_energy` (mean $|\nabla L^*|$), `sky_L_std`, `sky_laplacian_ratio` và kiểm tra trực quan.
> - `fg_local_shadow_contrast` (P90−P10 của $L^*$ theo ô $64\times 64$ trên tiền cảnh) chỉ là **proxy độ tương phản độ chói cục bộ**, không phải phép đo tách bóng đổ vật lý độc lập.

### 3.1. Bảng tổng hợp theo biến thể (`All`, $n = 10$ ảnh nguồn; trung bình nguồn ± SD giữa nguồn)

| Variant | Prompt / CFG | `DINOv3 ↑` | `Depth ↑` | `LPIPS X` | `FG HP Corr` | `Blue Sky ↓` | `CloudCov ↑` | `CloudStr |∇L*| ↑` | `Sky−FG ΔE ↓` | `FG ShadCon` | `CLIP Ov−Sun ↑` | `CLIP Nat−Art ↑` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`A8.0` (Base R4.2)** | `P0 / 6.5` | `0.9908` | `0.9946` | `0.0390` | `0.9999` | `0.2808` | `0.6452` | `0.4432` | `34.21` | `20.787` | `+0.0081` | `+0.0173` |
| `A8.1` | `P0 / 4.0` | `0.9913` | `0.9947` | `0.0341` | `0.9999` | `0.3053` | `0.6225` | `0.4227` | `34.64` | `20.787` | `+0.0064` | `+0.0170` |
| **`A8.2`** | **`P0 / 9.0`** | **`0.9900`** | **`0.9943`** | **`0.0443`** | **`0.9999`** | **`0.2630`** | **`0.6673`** | **`0.4674`** | **`33.85`** | **`20.788`** | **`+0.0094`** | **`+0.0172`** |
| `A8.3` | `P1 / 4.0` | `0.9914` | `0.9947` | `0.0331` | `0.9999` | `0.3156` | `0.6102` | `0.4180` | `34.77` | `20.788` | `+0.0057` | `+0.0167` |
| `A8.4` | `P1 / 6.5` | `0.9908` | `0.9946` | `0.0372` | `0.9999` | `0.2978` | `0.6313` | `0.4348` | `34.37` | `20.787` | `+0.0075` | `+0.0172` |
| `A8.5` | `P1 / 9.0` | `0.9902` | `0.9945` | `0.0419` | `0.9999` | `0.2793` | `0.6472` | `0.4565` | `34.03` | `20.788` | `+0.0087` | `+0.0172` |
| `A8.6` | `P2 / 4.0` | `0.9914` | `0.9948` | `0.0341` | `0.9999` | `0.3050` | `0.6231` | `0.4222` | `34.64` | `20.788` | `+0.0064` | `+0.0169` |
| `A8.7` | `P2 / 6.5` | `0.9908` | `0.9947` | `0.0390` | `0.9999` | `0.2789` | `0.6459` | `0.4428` | `34.21` | `20.788` | `+0.0081` | `+0.0173` |
| `A8.8` | `P2 / 9.0` | `0.9900` | `0.9941` | `0.0443` | `0.9999` | `0.2624` | `0.6691` | `0.4669` | `33.86` | `20.789` | `+0.0093` | `+0.0172` |

*Ghi chú:* `road_R_lap_ratio = NA` trên cả 10/10 slot vì Condition A có `R_nonsky = 0.0%`. `grid_residual_near` (5 nguồn có biên ô XAI nội bộ trong `R`) dao động rất hẹp `0.1286–0.1314`. Chi tiết theo từng subset (`High_sky_ge15pct`, `Low_sky_lt15pct`, `Tail`, `Medium`) xem tại [`summary.csv`](summary.csv).

### 3.2. Phân rã Factorial 3×3 (`Prompt × CFG`, lặp theo nguồn, $n = 10$)

| Chỉ số | $\eta^2_{\text{Prompt}}$ | $\eta^2_{\text{CFG}}$ | $\eta^2_{\text{Int}}$ | Main `P1 − P0` ($d_z$, $p$) | Main `P2 − P0` ($d_z$, $p$) | Main `CFG 9 − 4` ($d_z$, $p$) | Main `CFG 9 − 6.5` ($p$) |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| `clip_overcast_minus_sunny ↑` | `0.03` | **`0.46`** | `0.00` | `−0.0007` (`−0.77`, `0.109`) | `+0.0000` (`+0.08`, `1.000`) | **`+0.0029`** (`+0.99`, `0.002`) | **`+0.0012`** (`0.002`) |
| `sky_blue_sky_frac ↓` | `0.04` | **`0.19`** | `0.00` | **`+0.0145`** (`+0.66`, `0.039`) | `−0.0009` (`−0.21`, `0.727`) | **`−0.0404`** (`−0.51`, `0.039`) | **`−0.0176`** (`0.004`) |
| `sky_cloud_coverage_proxy ↑` | `0.04` | **`0.20`** | `0.00` | **`−0.0154`** (`−0.62`, `0.021`) | `+0.0011` (`+0.22`, `1.000`) | **`+0.0426`** (`+0.54`, `0.021`) | **`+0.0204`** (`0.021`) |
| `sky_cloud_structure_energy ↑` | `0.02` | **`0.49`** | `0.00` | **`−0.0080`** (`−0.78`, `0.021`) | `−0.0005` (`−0.22`, `1.000`) | **`+0.0426`** (`+1.00`, `0.021`) | **`+0.0234`** (`0.021`) |
| `sky_laplacian_ratio ↑` | `0.03` | **`0.47`** | `0.00` | **`−0.0177`** (`−0.80`, `0.021`) | `−0.0009` (`−0.12`, `1.000`) | **`+0.0830`** (`+0.96`, `0.021`) | **`+0.0444`** (`0.021`) |
| `sky_fg_delta_E ↓` | `0.02` | **`0.40`** | `0.00` | **`+0.1591`** (`+0.59`, `0.021`) | `+0.0020` (`+0.03`, `0.344`) | **`−0.7660`** (`−0.85`, `0.021`) | **`−0.3475`** (`0.021`) |
| `fg_local_shadow_contrast` | `0.04` | `0.05` | `0.01` | `+0.0002` (`+0.32`, `1.000`) | `+0.0006` (`+0.32`, `1.000`) | `+0.0005` (`+0.32`, `1.000`) | `+0.0007` (`1.000`) |
| `clip_natural_minus_artificial ↑` | `0.02` | `0.09` | `0.00` | `−0.0002` (`−0.42`, `0.754`) | `−0.0000` (`−0.10`, `0.344`) | `+0.0003` (`+0.30`, `0.754`) | `−0.0001` (`0.754`) |
| `dino_cosine ↑` | `0.00` | **`0.33`** | `0.00` | `+0.0001` (`+0.30`, `0.344`) | `+0.0000` (`+0.17`, `0.754`) | `−0.0013` (`−0.70`, `0.754`) | `−0.0007` (`0.344`) |
| `depth_consistency ↑` | `0.00` | `0.08` | `0.02` | `+0.0000` (`+0.08`, `1.000`) | `−0.0000` (`−0.09`, `0.754`) | `−0.0004` (`−0.35`, `0.754`) | `−0.0004` (`0.344`) |

![Heatmap Prompt x CFG](figures/heatmap_prompt_x_cfg.png)

![Interaction Plots Prompt x CFG](figures/interaction_plots.png)

### 3.3. So sánh ghép cặp (Primary vs Exploratory, $n = 10$ nguồn) & Leave-One-Source-Out

| Tầng | Cặp so sánh | `ΔCLIP Ov−Sun` (W/T/L, $p$) | `ΔBlue Sky ↓` (W/T/L, $p$) | `ΔCloudStr ↑` (W/T/L, $p$) | `ΔSky−FG ΔE ↓` (W/T/L, $p$) | `ΔDINOv3 ↑` (W/T/L, $p$) | `LOO CLIP Ov−Sun` (Top nguồn) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Primary (H1) | `A8.4 − A8.0` (`P1 vs P0 @ 6.5`) | `−0.0006` (`3/0/7`, `0.344`) | **`+0.0170`** (`8/1/1`, `0.039`) | **`−0.0084`** (`1/0/9`, `0.021`) | **`+0.1648`** (`9/0/1`, `0.021`) | `−0.0001` (`5/0/5`, `1.000`) | `[−0.0008, −0.0004]` (`A07` 44%) |
| Primary (H1) | `A8.5 − A8.2` (`P1 vs P0 @ 9.0`) | **`−0.0007`** (`1/0/9`, `0.021`) | **`+0.0163`** (`8/1/1`, `0.039`) | **`−0.0108`** (`1/0/9`, `0.021`) | `+0.1826` (`8/0/2`, `0.109`) | `+0.0003` (`6/0/4`, `0.754`) | — |
| Primary (H2) | `A8.7 − A8.0` (`P2 vs P0 @ 6.5`) | `+0.0000` (`5/0/5`, `1.000`) | `−0.0019` (`5/1/4`, `1.000`) | `−0.0004` (`4/0/6`, `0.754`) | `+0.0010` (`7/0/3`, `0.344`) | `−0.0000` (`4/0/6`, `0.754`) | `[−0.0000, +0.0000]` (nhiễu 0) |
| Primary (H2) | `A8.8 − A8.2` (`P2 vs P0 @ 9.0`) | `−0.0000` (`4/0/6`, `0.754`) | `−0.0006` (`2/3/5`, `0.453`) | `−0.0005` (`5/0/5`, `1.000`) | `+0.0053` (`7/0/3`, `0.344`) | `+0.0001` (`5/0/5`, `1.000`) | — |
| Primary (H3) | `A8.1 − A8.0` (`CFG 4.0 vs 6.5`) | **`−0.0017`** (`1/0/9`, `0.021`) | **`+0.0245`** (`9/1/0`, `0.004`) | **`−0.0205`** (`1/0/9`, `0.021`) | **`+0.4307`** (`9/0/1`, `0.021`) | `+0.0005` (`6/0/4`, `0.754`) | — |
| **Primary (H3)** | **`A8.2 − A8.0` (`CFG 9.0 vs 6.5`)** | **`+0.0013` (`10/0/0`, `0.002`)** | **`−0.0178` (`0/1/9`, `0.004`)** | **`+0.0242` (`9/0/1`, `0.021`)** | **`−0.3548` (`1/0/9`, `0.021`)** | `−0.0009` (`2/0/8`, `0.109`) | **`[+0.0012, +0.0014]` (`A07` 18%)** |
| Exploratory | `A8.5 − A8.0` (`P1+CFG9 vs Base`) | `+0.0006` (`8/0/2`, `0.109`) | `−0.0015` (`6/1/3`, `0.508`) | `+0.0133` (`8/0/2`, `0.109`) | `−0.1722` (`1/0/9`, `0.021`) | `−0.0006` (`2/0/8`, `0.109`) | `[+0.0005, +0.0007]` (`A05` 26%) |
| Exploratory | `A8.8 − A8.0` (`P2+CFG9 vs Base`) | **`+0.0012`** (`10/0/0`, `0.002`) | **`−0.0184`** (`0/1/9`, `0.004`) | **`+0.0237`** (`9/0/1`, `0.021`) | `−0.3495` (`2/0/8`, `0.109`) | `−0.0008` (`2/0/8`, `0.109`) | `[+0.0011, +0.0014]` (`A03` 20%) |

*Nhận xét độ nhạy Leave-One-Out (`leave-one-out.csv`):* Trên `CLIP Overcast−Sunny`, mức tăng của `A8.2 − A8.0` **rất đồng đều** trên cả 10 ảnh nguồn (`LOO = [+0.0012, +0.0014]`, không bị chi phối bởi một ảnh đơn lẻ; ảnh lớn nhất `A07` chỉ chiếm `18%`). Ngược lại, trên `sky_blue_sky_frac`, riêng `A03` đóng góp `60%` biên độ trung bình (`−0.1072` trên `A03`), nhưng ngay cả khi loại `A03`, `LOO mean` vẫn âm rõ rệt (`−0.0078`) và `9/9` ảnh có trời xanh đều giảm. Trên `DINOv3`, mức giảm của `A8.2 − A8.0` tập trung lớn nhất ở `A06` (`−0.0032`, `37%`), phản ánh bầu trời xám phẳng của `A06` nhận thêm kết cấu mây dày hơn chứ không phải biến dạng tiền cảnh.

![Pareto Trade-off Overcast Fidelity vs Geographic Preservation](figures/pareto_tradeoff.png)

![Seed Robustness A01-A10](figures/seed_robustness_a01_a10.png)

### 3.4. Phân tích theo quyền chỉnh sửa (`K / L / R_sky / R_nonsky`) — Bằng chứng cấu trúc cho Q6

Bảng dưới tổng hợp trực tiếp từ [`permission-zone-summary.csv`](permission-zone-summary.csv) trên đủ 10 slot `A01–A10`:

| Slot | Quốc gia (Nhóm) | `K area` | `L area` | `R_sky area` | `R_nonsky` | `Sky str` | Bóng tối FG trong `K` | Bóng tối FG trong `L` | Bóng tối FG trong `R_nonsky` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A01` | Madagascar (`Tail`) | `29.6%` | `55.5%` | `14.9%` | **`0.0%`** | `0.80` | `26.6%` | `73.4%` | `0.0%` |
| `A02` | Kyrgyzstan (`Med`) | `60.7%` | `14.5%` | `24.9%` | **`0.0%`** | `0.79` | `66.7%` | `33.3%` | `0.0%` |
| `A03` | Greenland (`Tail`) | `68.4%` | `0.0%` | `31.6%` | **`0.0%`** | `0.72` | **`100.0%`** | `0.0%` | `0.0%` |
| `A04` | Sri Lanka (`Med`) | `72.8%` | `21.6%` | `5.6%` | **`0.0%`** | `0.49` | **`99.8%`** | `0.2%` | `0.0%` |
| `A05` | Luxembourg (`Tail`) | `42.4%` | `19.0%` | `38.6%` | **`0.0%`** | `0.75` | **`100.0%`** | `0.0%` | `0.0%` |
| `A06` | North Macedonia (`Med`) | `51.1%` | `30.0%` | `19.0%` | **`0.0%`** | `0.62` | `45.5%` | `54.5%` | `0.0%` |
| `A07` | Jersey (`Tail`) | `45.2%` | `29.3%` | `25.5%` | **`0.0%`** | `0.80` | `79.2%` | `20.8%` | `0.0%` |
| `A08` | Costa Rica (`Med`) | `53.7%` | `35.2%` | `11.1%` | **`0.0%`** | `0.50` | `46.6%` | `53.4%` | `0.0%` |
| `A09` | San Marino (`Tail`) | `73.7%` | `14.5%` | `11.8%` | **`0.0%`** | `0.60` | **`100.0%`** | `0.0%` | `0.0%` |
| `A10` | Mongolia (`Med`) | `72.4%` | `11.8%` | `15.8%` | **`0.0%`** | `0.80` | **`100.0%`** | `0.0%` | `0.0%` |

- **Trên toàn bộ 9 biến thể (`A8.0–A8.8`):**
  - Vùng `K`: `RGB MAE vs T = 0.0000`, `ΔShadow vs T = +0.00` (khóa tuyệt đối).
  - Vùng `L`: `RGB MAE vs T = 0.0076`, `ΔShadow vs T = −0.11` (**trùng nhau tới 4 chữ số thập phân ở cả 9 biến thể**, vì $S_L = 0$ trong Differential Diffusion khiến tỉ số chiếu sáng $h_i$ gần như không phản ứng với prompt hay CFG).
  - Vùng `R_sky`: là **vùng duy nhất** phản ứng với CFG (`RGB MAE vs T` tăng từ `0.0281` ở `A8.1` → `0.0318` ở `A8.0` → `0.0358` ở `A8.2`).
  - Vùng `R_nonsky`: **rỗng (`0.0%`) trên cả 10/10 slot**.
- **Hệ quả khoa học:** Bất kỳ prompt nào mô tả tiền cảnh (như `P2`) hay tăng CFG đều **không thể** loại bỏ bóng nắng gắt trong `K/L` nếu giữ nguyên nguyên tắc bảo toàn quyền `K/L/R` của GeoCERA.

---

## 4. Đánh giá trực quan (Agent Visual Review trên đủ 270/270 output & crop 1:1)

> **Phân biệt phương pháp đánh giá:** Toàn bộ nhận xét trực quan trong mục này và trong [`visual-review.csv`](visual-review.csv) là **agent visual review** (trực tiếp mở và kiểm tra toàn bộ **10 bảng 29 ảnh `boards/A01.jpg..A10.jpg`** phủ đủ `270/270` logical outputs và **10 ảnh crop 1:1 `highlights/A01_highlight.jpg..A10_highlight.jpg`**), **không thay thế independent human evaluation**. Mở gallery tương tác có slider native `1536×662`, zoom 1:1 và chế độ Blind Review + Reveal ID tại [`index.html`](index.html).

### 4.1. Các ảnh minh họa tiêu biểu (nhúng trực tiếp kích thước lớn & crop 1:1)

#### `A03` (Greenland) — Phản ứng CFG mạnh nhất & bằng chứng trực quan cho giới hạn khóa bóng nắng `K = 100%`
- `A8.2/A8.8` (`CFG = 9.0`) chuyển bầu trời xanh Bắc Cực thành mây âm u dày đặc trên cả 3 seed (`Blue 0.15` ở `s0`, `0.05` ở `s1`, `0.02` ở `s2`), vượt rõ `A8.4 (P1)`. Tuy nhiên 100% bóng đá nắng gắt nằm trong `K` nên tạo mâu thuẫn trời âm u – đất nắng gắt, và mây tối ở `CFG = 9.0` làm nổi hơn nhẹ đường biên kế thừa ~3–5 px sát đỉnh núi.

![A03 Highlight 1:1](highlights/A03_highlight.jpg)

#### `A07` (Jersey) — Cải thiện mây rõ quanh cột đèn, `P1` yếu hơn `P0/P2`
- `A8.2/A8.8` tạo lớp mây xám tự nhiên quanh cột đèn trên cả 3 seed, vượt `A8.4 (P1)`. Crop 1:1 cho thấy thân đèn sắc nét nhưng có một vệt sáng mờ ~2 px sát đầu chao đèn khi nền mây tối đi ở `CFG = 9.0`; nhà và xe đỏ nắng gắt vẫn khóa trong `K/L`.

![A07 Highlight 1:1](highlights/A07_highlight.jpg)

#### `A06` (North Macedonia) — Chuyển bầu trời xám phẳng sang mây tầng thật & kiểm tra dây điện 1:1
- Nguồn vốn đã âm u phẳng (`Orig Blue = 0.00`), nên ánh sáng tiền cảnh khớp tự nhiên. Tăng `CFG 4.0 → 6.5 → 9.0` bổ sung kết cấu mây tầng chân thực; dây điện chéo sắc nét nhưng xuất hiện vệt biên sáng ~2 px rất mảnh dọc dây ở `CFG = 9.0`.

![A06 Highlight 1:1](highlights/A06_highlight.jpg)

#### `A09` (San Marino) — Ca thành công sạch nhất ở 1:1 (`DINO = 0.9950`, zero halo)
- Bầu trời trắng cháy sáng được thay bằng mây xám phân tầng mượt mà ở cả 3 seed; mái ngói, ống khói và cột đèn sạch tuyệt đối ở 1:1, không có halo hay mâu thuẫn bóng đổ.

![A09 Highlight 1:1](highlights/A09_highlight.jpg)

#### `A05` (Luxembourg) & `A02` (Kyrgyzstan) — Hai ca hạn chế cấu trúc (trời xanh đậm bền vững & ô `K/L` của lưới XAI 3×3)
- `A05`: bầu trời xanh sâu + mây tích (`M_sky = 38.6%`, strength `0.75`) kháng chuyển đổi trên cả 27 output (`Blue = 0.70–0.75`), kèm 2 ô lưới bên dưới bị khóa trong `L`.
- `A02`: một ô hình chữ nhật giữa bầu trời bị khóa cứng trong `K` bởi lưới XAI 3×3 giữ nguyên mảng xanh sáng, khiến mọi biến thể chỉ có thể phủ sương mỏng lên phần `R` xung quanh.

![A05 Highlight 1:1](highlights/A05_highlight.jpg)

![A02 Highlight 1:1](highlights/A02_highlight.jpg)

### 4.2. Tổng hợp đủ 10/10 slot (`A01–A10`) & liên kết tới toàn bộ Highlight 1:1 và Board 29 ảnh

| Slot | Quốc gia | `M_sky` / Str | `A8.0` vs `A8.2` (`CLIP Ov−Sun`) | `A8.0` vs `A8.2` (`Blue Sky`) | Nhận xét cốt lõi (27/27 outputs) | Liên kết trực quan |
| --- | --- | --- | ---: | ---: | --- | --- |
| `A01` | Madagascar | `14.9% / 0.80` | `+0.0015 → +0.0030` | `0.239 → 0.230` | Mây xám sạch ở 3 seed (`s2` gần hết xanh), tán cây sắc nét; bóng đường khóa `K/L` | [Highlight 1:1](highlights/A01_highlight.jpg) · [Board 29 ảnh](boards/A01.jpg) |
| `A02` | Kyrgyzstan | `24.9% / 0.79` | `−0.0174 → −0.0168` | `0.635 → 0.613` | Ô `K` XAI khóa mảng xanh giữa trời + bóng nhà chờ xe buýt khóa `K/L` | [Highlight 1:1](highlights/A02_highlight.jpg) · [Board 29 ảnh](boards/A02.jpg) |
| `A03` | Greenland | `31.6% / 0.72` | `+0.0056 → +0.0078` | `0.182 → 0.075` | Cải thiện trời âm u mạnh nhất; `100%` bóng đá khóa `K`; biên núi sáng nhẹ ở `CFG=9` | [Highlight 1:1](highlights/A03_highlight.jpg) · [Board 29 ảnh](boards/A03.jpg) |
| `A04` | Sri Lanka | `5.6% / 0.49` | `−0.0014 → −0.0013` | `0.196 → 0.195` | Dải trời sửa quá nhỏ (`5.6%`, 24 bước); 27 ảnh gần giống `T`, dây điện sạch | [Highlight 1:1](highlights/A04_highlight.jpg) · [Board 29 ảnh](boards/A04.jpg) |
| `A05` | Luxembourg | `38.6% / 0.75` | `+0.0017 → +0.0025` | `0.726 → 0.704` | Ca hạn chế: trời xanh đậm kháng chuyển đổi + 2 ô `L` hai bên chân trời | [Highlight 1:1](highlights/A05_highlight.jpg) · [Board 29 ảnh](boards/A05.jpg) |
| `A06` | North Macedonia | `19.0% / 0.62` | `+0.0406 → +0.0420` | `0.000 → 0.000` | Thêm mây tầng thật đẹp từ nền xám phẳng; vệt sáng ~2 px mảnh dọc dây ở `CFG=9` | [Highlight 1:1](highlights/A06_highlight.jpg) · [Board 29 ảnh](boards/A06.jpg) |
| `A07` | Jersey | `25.5% / 0.80` | `+0.0032 → +0.0054` | `0.767 → 0.750` | Mây tầng rõ quanh cột đèn (`A8.2` vượt `P1`); vệt ~2 px nhẹ ở chao đèn, làng nắng khóa `K/L` | [Highlight 1:1](highlights/A07_highlight.jpg) · [Board 29 ảnh](boards/A07.jpg) |
| `A08` | Costa Rica | `11.1% / 0.50` | `+0.0025 → +0.0031` | `0.002 → 0.001` | Bóng mây nhẹ sạch trên tán cây; bóng cọ gắt trên vạch sang đường 100% khóa `K/L` | [Highlight 1:1](highlights/A08_highlight.jpg) · [Board 29 ảnh](boards/A08.jpg) |
| `A09` | San Marino | `11.8% / 0.60` | `+0.0268 → +0.0282` | `0.001 → 0.001` | Sạch & tự nhiên nhất 1:1 (`DINO=0.995`, zero halo) ở cả 3 seed | [Highlight 1:1](highlights/A09_highlight.jpg) · [Board 29 ảnh](boards/A09.jpg) |
| `A10` | Mongolia | `15.8% / 0.80` | `+0.0181 → +0.0197` | `0.060 → 0.060` | Mây ngang sạch trên 1/3 trời phải; 2/3 trời trái khóa `K/L` nên `Blue` bất biến | [Highlight 1:1](highlights/A10_highlight.jpg) · [Board 29 ảnh](boards/A10.jpg) |

---

## 5. Trả lời trực tiếp 9 câu hỏi nghiên cứu (Section 9)

1. **`P1` có cải thiện cloud coverage thực sự so với `P0` không?**
   - **Không — ngược lại `P1` kém hơn `P0` có hệ thống** ở mọi mức CFG (`Blue Sky +0.0145`, $p = 0.039$; `Cloud Coverage Proxy −0.0154`, $p = 0.021$; `Cloud Structure |∇L*| −0.0080`, $p = 0.021$; `CLIP Ov−Sun −0.0007`, và `1/0/9` tại `CFG=9.0`, $p = 0.021$). Trực quan trên `A03`, `A07`, `A05` xác nhận `P1` để sót nhiều mảng trời xanh hơn.
2. **`P2` có cải thiện foreground illumination consistency không?**
   - **Không.** `P2` cho kết quả gần như đồng nhất với `P0` (`LPIPS vs A8.0 = 0.0002`, `Sky−FG ΔE76 = +0.0010`, `FG Local Shadow Contrast = +0.0007`, `CLIP Ov−Sun = +0.0000`). Nguyên nhân có bằng chứng định lượng: `R_nonsky = 0%` và `S_L = 0`, nên prompt tiền cảnh không có điểm ảnh nào để tác động.
3. **CFG tăng từ `6.5` lên `9.0` có hiệu quả tương tự xu hướng quan sát ở Condition C (`R8.6`) không?**
   - **Có — cùng chiều và thậm chí đồng đều hơn trên các ảnh nguồn, với chi phí `DINOv3` nhỏ hơn 3.5×.** `A8.2 − A8.0` cải thiện `CLIP Ov−Sun` trên `10/10` ảnh nguồn (`+0.0013`, $d_z = +1.82$, $p = 0.0020$), giảm `Blue Sky` trên `9/9` ảnh có trời xanh (`−0.0178`, $p = 0.0039$), đồng thời tăng `Cloud Structure |∇L*|` (`+0.0242`, `9/0/1`, $p = 0.0215$) — chứng tỏ cấu trúc mây thực sự thay đổi chứ không phải chỉ làm xám phẳng.
4. **CFG thấp (`4.0`) có lợi ích về realism hoặc geographic preservation không?**
   - **Không đủ bù đánh đổi.** `A8.1 − A8.0` chỉ tăng rất nhẹ `DINOv3` (`+0.0005`, `6/0/4`, $p = 0.754$) và `Depth` (`+0.0001`), trong khi làm giảm mạnh Overcast fidelity trên `9/10` ảnh nguồn (`CLIP Ov−Sun −0.0017`, `Blue Sky +0.0245`, `Cloud Structure −0.0205`) và không cải thiện `CLIP Natural−Artificial` (`−0.0003`).
5. **Có interaction đáng kể giữa Prompt và CFG không?**
   - **Không.** Trong mô hình 3×3 lặp theo nguồn, $\eta^2_{\text{within, Interaction}} = 0.00$ trên hầu hết mọi chỉ số (`CLIP Ov−Sun`, `Blue Sky`, `Cloud Coverage`, `Cloud Structure`, `Sky−FG ΔE`, `DINOv3`, `CLIP Nat−Art`) và tối đa `0.02` trên `Depth`. Các đường phản ứng của `P0`, `P1`, `P2` chạy gần như song song theo CFG (`figures/interaction_plots.png`).
6. **Bóng nắng còn tồn tại chủ yếu do generation hay do giới hạn `K/L/R`?**
   - **Chủ yếu (100% về mặt cấu trúc) do giới hạn `K/L/R`.** Toàn bộ `10/10` slot Condition A có `R_nonsky = 0.0%`, `100%` pixel bóng tối tiền cảnh nằm trong `K` hoặc `L`, `zone_K_rgb_mae = 0.0000`, `zone_L_rgb_mae = 0.0076` bất biến theo cả Prompt lẫn CFG, và `fg_local_shadow_contrast = 20.787–20.788` không đổi. Đây là đánh đổi thiết kế có chủ đích của GeoCERA để bảo vệ đặc trưng địa lý.
7. **Cải thiện có ổn định qua nhiều ảnh và seed hay bị chi phối bởi vài ảnh pilot?**
   - **Ổn định qua seed và rộng trên nhiều ảnh đối với `CLIP Ov−Sun` và `Cloud Structure`**, nhưng **biên độ giảm `Blue Sky` phụ thuộc vào diện tích & màu bầu trời gốc** (`A03` đóng góp `60%` trung bình `ΔBlue Sky`, dù `9/9` ảnh có trời xanh đều giảm và `LOO = [−0.0197, −0.0078]`). Với `CLIP Ov−Sun`, `10/10` nguồn đều dương và `LOO = [+0.0012, +0.0014]` (đóng góp lớn nhất `A07` chỉ `18%`). Các ảnh `Low_sky < 15%` (`A04, A08`) hoặc bị khóa `K/L` trên bầu trời (`A02, A10`) có biên độ thay đổi nhỏ hơn nhiều về mặt tự nhiên.
8. **Có đánh đổi về texture, geographic identity hoặc xuất hiện artifact không?**
   - **Về định lượng:** Đánh đổi rất nhỏ — `DINOv3 −0.0009`, `Depth −0.0003`, `FG Highpass Corr = 0.9999` bất biến, `Keep = 0`, `UI = 0`, `grid_residual_near` tăng nhẹ `+0.0021` (`0.1286 → 0.1308`), không có hallucination địa lý mới trên cả 270 output.
   - **Về trực quan 1:1:** `boundary_grad_ratio` tăng nhẹ (`1.0296 → 1.0369`, `9/0/1`, $p = 0.0215$), tương ứng với quan sát thực tế rằng nền mây đậm hơn ở `CFG = 9.0` làm nổi hơn nhẹ đường biên kế thừa ~2–4 px dọc dãy núi (`A03`), dây điện mảnh (`A06`) và chao đèn (`A07`).
9. **Có tối đa một candidate đủ cơ sở để kiểm chứng ngoài mẫu không?**
   - **Có — duy nhất `A8.2` (`P0 — Baseline G1`, `CFG = 9.0`, global ControlNet `0.85`, `gain = 0.80`).** `A8.2` vượt trội `P1`, tương đương `P2` nhưng ngắn gọn hơn (`56` vs `68` tokens, không thêm điều khoản thừa), thắng `10/10` ảnh nguồn trên `CLIP Ov−Sun` và `9/9` nguồn không hòa trên `Blue Sky` với chi phí `DINOv3` rất nhỏ (`−0.0009`). Tuy nhiên, do cảnh báo nhẹ về halo biên kế thừa và mâu thuẫn bóng nắng ở `CFG = 9.0`, **`R4.2` (`A8.0`, `CFG = 6.5`) vẫn là baseline chính thức**; nếu tiến hành official pilot / kiểm chứng ngoài mẫu sau này, khuyến nghị đánh giá `A8.2` (hoặc dải `CFG ∈ {6.5, 8.0, 9.0}` giữ nguyên `P0`) kèm đánh giá độc lập của con người, **không** suy rộng trực tiếp từ 10 ảnh exploratory này.

---

## 6. Danh mục tệp báo cáo & tái lập

- **Gallery tương tác:** [`index.html`](index.html) (native `1536×662`, slider before/after, zoom 1:1, Blind Review + Reveal ID)
- **Biểu đồ:** [`figures/heatmap_prompt_x_cfg.png`](figures/heatmap_prompt_x_cfg.png) · [`figures/interaction_plots.png`](figures/interaction_plots.png) · [`figures/pareto_tradeoff.png`](figures/pareto_tradeoff.png) · [`figures/seed_robustness_a01_a10.png`](figures/seed_robustness_a01_a10.png)
- **Dữ liệu CSV:** [`per-slot-per-seed.csv`](per-slot-per-seed.csv) · [`summary.csv`](summary.csv) · [`paired-comparisons.csv`](paired-comparisons.csv) · [`factorial-effects.csv`](factorial-effects.csv) · [`leave-one-out.csv`](leave-one-out.csv) · [`permission-zone-summary.csv`](permission-zone-summary.csv) · [`configuration.csv`](configuration.csv) · [`reproducibility.csv`](reproducibility.csv) · [`cache-accounting.csv`](cache-accounting.csv) · [`visual-review.csv`](visual-review.csv) · [`gpu-accounting.csv`](gpu-accounting.csv)
- **Manifest & kiểm chứng:** [`token-check.json`](token-check.json) · [`protocol-manifest.json`](protocol-manifest.json) · [`seed-manifest.json`](seed-manifest.json) · [`smoke-verification.json`](smoke-verification.json)
