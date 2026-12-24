# Phase 5 — Generation Refinement Round 6.1: Albedo Ablation & Sensitivity Analysis (Condition A & C)

> [!IMPORTANT]
> **Trạng thái nghiên cứu:** Đây là thí nghiệm phân tách và phân tích độ nhạy trong namespace `experimental` trên đúng **20 slot B3 đã khóa** (`A01–A10` Overcast và `C01–C10` Twilight). **R4.2 vẫn là baseline chính thức đã nghiệm thu.** Không sửa core pipeline, `configs/base.json`, `configs/r42.json`, bốn tài liệu kiến trúc hay thay đổi local của Phase 6; không đụng các job Phase 6 trên UIT; chưa chạy official pilot, full pool hay classifier.

- **Nhánh / Base commit:** `geocera/phases-1-3` (kế tiếp commit Round 6 `ae06bba3a048b3fa29585ed34100ef687542650b`)
- **Gallery HTML tương tác (kèm ảnh gốc Original `X`, `T`, `R6.0`, slider trước/sau, zoom 1:1 native `1536×662`, chế độ Blind Review + Reveal ID):** [index.html](index.html)
- **Giao thức & cấu hình khóa:** [configs/round6_1_experimental.json](../../configs/round6_1_experimental.json) (`sha256: 4206bdcf3b2ff2f6b9af0ba3d3ef7c24710fe8a6f48f7ad904253917f4a33e2f`), [protocol-manifest.json](protocol-manifest.json)
- **Dữ liệu định lượng & chi phí:** [ablation-summary.csv](ablation-summary.csv), [paired-comparisons.csv](paired-comparisons.csv), [sensitivity-grid.csv](sensitivity-grid.csv), [clipping-ofat.csv](clipping-ofat.csv), [per-slot.csv](per-slot.csv), [reproducibility.csv](reproducibility.csv), [visual-review.csv](visual-review.csv), [gpu-accounting.csv](gpu-accounting.csv)
- **Báo cáo Round 6 đã hiệu đính đồng bộ theo CSV gốc:** [../phase5-refinement-round6/README.md](../phase5-refinement-round6/README.md)

---

## 1. Tóm tắt hiệu đính báo cáo Round 6 (đối chiếu từ CSV gốc)

Trước khi thực hiện Round 6.1, toàn bộ số liệu trong `reports/phase5-refinement-round6/README.md` đã được tự tính lại trực tiếp từ `per-slot.csv` gốc (không thay đổi bất kỳ artifact thực nghiệm nào của Round 6):
- **Tổng số kết quả:** Chính xác **`130` dòng** (`6 × 20` cho `R6.0–R6.4`, `R6.4-Uniform` cộng `1 × 10` cho `R6.3-Lstar` chỉ chạy trên C).
- **Số slot thay đổi ở `R6.4`:** Chính xác **`16/20` slot** theo `output_pixel_hash != R6.0` và `changed_fraction > 0` (trong đó `A01` chỉ đổi `0.0043%` pixel, `M_rgb_mae = 3.46e-5`, `LPIPS_F = 4.5e-8` và `C06` đổi `0.066%` pixel — phân biệt rõ thay đổi cấp pixel với thay đổi nhận biết bằng mắt).
- **Phạm vi thực tế kết cấu cao tần (`n = 111` dòng hợp lệ có $M > 0$):** `M_highpass_corr` min thực tế là **`0.983636`** (`A07/R6.2`) trên toàn bộ 130 kết quả và **`0.987758`** (`C10`) riêng `R6.4`; `M_lap_ratio` nằm trong **`[0.976728, 1.036937]`** (`[0.985287, 1.020990]` riêng `R6.4`).
- **Kiểm định thống kê và độ nhạy ngoại lệ:**
  - `R6.4 vs R6.4-Uniform` (`n = 20`): `mean ΔDINO = +0.000085`, **`median = 0.000000`**, kiểm định dấu ghép cặp hai phía chính xác `+9/-3/=8` cho **`p = 0.1460`** (không có ý nghĩa thống kê); riêng `C03 + C07` chiếm **`74.51%`** tổng mức chênh ròng (`n = 18` còn lại mean `+0.000024`), đồng thời ngân sách RGB thực tế sau clipping & lượng tử hóa của `R6.4` thấp hơn nhẹ so với `Uniform` trên `9/17` slot (`mean ΔRGB_MAE = -0.0254`, `max_abs = 0.1410` ở `A01`, `-0.1035` ở `C07`).
  - `R6.4 vs R6.3` (`n = 20`): `mean ΔDINO = +0.000367`, `median = +0.000012`, `+11/-5/=4` (**`p = 0.2101`**); riêng ngoại lệ `A01` (`+0.003651`) chiếm **`49.72%`** tổng chênh lệch toàn tập và **`83.60%`** tổng chênh lệch nhóm A.
- **Độ chính xác khái niệm:** Tách bạch rõ **kiểm định encoding/channel/alignment của albedo trên fixture tổng hợp** với **độ chính xác vật lý của diffuse albedo trên ảnh thật** (chưa kiểm chứng được do không có ground-truth albedo), và không kết luận XAI gate đã chứng minh ưu thế độc lập hay an toàn địa lý tuyệt đối.

---

## 2. Thiết kế thí nghiệm Round 6.1

### 2.1. Albedo-free Ablation (kiểm chứng vai trò thực sự của DiffusionRenderer)

Giữ nguyên toàn bộ miền $M$, $P$, $K$, $L$, $R$, Gaussian chuẩn hóa theo thành phần liên thông của đối tượng cha ($\sigma_{\text{fine}} = 3\text{ px}$, $\sigma_{\text{local}} = 0.04 \min(H, W) = 26.48\text{ px}$, `min_mass = 0.10`), trọng số biên 3 px, giới hạn luminance $L$ (`[0.80, 1.20] Y(T)`) và bộ ghép chung, chỉ thay trường shading:
$$s_{\text{albedo}} = \ln(Y_X + \varepsilon) - \ln(Y_{\hat{A}} + \varepsilon) \qquad \longrightarrow \qquad s_{\text{free}} = \ln(Y_X + \varepsilon)$$

Để tách bạch hoàn toàn ảnh hưởng của **tín hiệu albedo** khỏi ảnh hưởng của **valid mask** và **biên độ chỉnh sửa**, ta triển khai cả ba đối chứng:
1. **`Free-Shared` (`R6.2-Free-Shared`, `R6.3-Free-Shared`):** Dùng chính xác cùng valid mask `m` với Albedo (`Y_X >= 0.02 & Y_A >= 0.02 & max(X) < 0.99`) để cô lập thuần túy đóng góp của $-\ln(Y_{\hat{A}} + \varepsilon)$.
2. **`Free` độc lập (`R6.2-Free`, `R6.3-Free`):** Bỏ hoàn toàn điều kiện `Y_A >= 0.02` (`m_free = M & (Y_X >= 0.02) & (max(X) < 0.99)`), **không cần DiffusionRenderer khi inference**.
3. **`Free-Matched` (`*-Shared-Matched`, `*-Matched`):** Do `Free` độc lập có biên độ chỉnh lớn hơn rõ rệt (`2.6×–3.1×`), ta giải tất định $\beta_{\text{matched}}$ bằng chia đôi (bisection, chỉ dùng tổng ngân sách trắc quang $\sum_M w_M |d|$, hoàn toàn không nhìn DINO/LPIPS/Depth) để so sánh công bằng ở cùng ngân sách chỉnh sửa, rồi báo cáo sai lệch thực tế sau lượng tử hóa.

### 2.2. Sensitivity Analysis (`α × β` Factorial Grid & OFAT Clipping)

Thực hiện trên cả **`R6.3` (Albedo)** và **`R6.3-Free` (Luminance-only độc lập)**, **chưa áp dụng XAI photometric gate** để tránh nhiễu:
- **Factorial grid `4 × 5`:** $\alpha \in \{0, 0.25, 0.5, 1.0\}$ và $\beta \in \{0, 0.25, 0.5, 0.75, 1.0\}$ với `b = clip(α·med_sky, ±ln 1.15)`, `c = clip(α·v_centered, ±ln 1.08)`, `d = clip(β·(s_local − s_fine), ±ln 1.20)`.
- **OFAT Clipping Sensitivity:** `d_ratio_bound ∈ {1.10, 1.20, 1.40}` (giữ `a=1.20`) và `a_ratio_bound ∈ {1.10, 1.20, 1.40}` (giữ `d=1.20`) tại hai mốc neo: cấu hình gốc `orig (0.25, 0.50)` và toàn tín hiệu `full (1.0, 1.0)`.
- Sau khử trùng lặp cấu hình tương đương toán học, mỗi slot có đúng **`58` cấu hình chuẩn hóa** (`1.160` lượt cấu hình × slot).

### 2.3. Metric bóng đổ và đồng nhất bầu trời độc lập với Albedo

Không sử dụng `Internal Shading Local` (vốn dùng chính albedo của DiffusionRenderer) để so sánh Albedo với Free. Thay vào đó, Round 6.1 bổ sung hai thước đo **hoàn toàn độc lập với albedo** tính trực tiếp từ độ chói đầu ra $Y_{\text{out}}$:
- **`indep_local_luma_contrast`:** Trung bình $|G_3(\ln(Y_{\text{out}}+\varepsilon)) - G_{\text{local}}(G_3(\ln(Y_{\text{out}}+\varepsilon)))|$ trên `m_free`.
- **`indep_shadow_gap`:** Hiệu median $\ln(Y_{\text{out}}+\varepsilon)$ giữa vùng sáng cục bộ (`s_fine - s_local > +0.25` của $X$) và vùng bóng tối cục bộ (`< -0.25` của $X$). Giá trị giảm (âm hơn so với `R6.0`) biểu thị bóng đổ được làm dịu thực sự.
- **`sky_fg_chroma_dist`** và **`indep_sky_fg_luma_gap`:** Khoảng cách sắc độ và độ chói median giữa $M$ và bầu trời $S'$.

---

## 3. Kết quả Albedo-free Ablation

### 3.1. Bảng tổng hợp (`All n=20`, tách riêng `A n=10` và `C n=10`)

> Trên toàn bộ `1.160` kết quả (`20 slot × 58 cấu hình`): `Keep error = 0`, `UI error = 0`, `outside_M error = 0`, `pre_clip_fraction = 0.0000`, và `R6.0–R6.3` khớp **20/20 bit-exact** với Round 6.

| Tập con | Cấu hình | Slot đổi | LPIPS `F→Syn` | DINOv3 (`Δ vs R6.0`) | Depth (`Δ vs R6.0`) | `M` RGB MAE (`n=17/8/9`) | `M` `\|ΔlogY\|` | `M` HP Corr mean / min | `Δ Indep Shadow Gap` *(độc lập)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All** | **R6.0** (`R4.2`) | 0/20 | `0.0000` | `0.9890` (`+0.0000`) | `0.9909` (`+0.0000`) | `0.000` | `0.0000` | `1.0000` / `1.0000` | `+0.000` |
| **All** | **R6.2** (Albedo) | 14/20 | `0.0012` | `0.9887` (`-0.0003`) | `0.9906` (`-0.0003`) | `0.803` | `0.0163` | `0.9951` / `0.9836` | `-0.042` |
| **All** | **R6.2-Free-Shared** | 14/20 | `0.0014` | `0.9888` (`-0.0002`) | `0.9908` (`-0.0001`) | `0.870` | `0.0176` | `0.9955` / `0.9845` | **`-0.091`** |
| **All** | **R6.2-Free** *(độc lập)* | 17/20 | `0.0040` | `0.9880` (`-0.0010`) | `0.9900` (`-0.0008`) | `2.477` | `0.0526` | `0.9904` / `0.9825` | `-0.259` |
| **All** | **R6.2-Free-Matched** | 13/20 | `0.0007` | **`0.9888`** (`-0.0002`) | **`0.9907`** (`-0.0001`) | `0.737` | `0.0151` | **`0.9970` / `0.9897`** | **`-0.102`** |
| **All** | **R6.3** (Sky+Albedo) | 17/20 | `0.0012` | `0.9885` (`-0.0005`) | `0.9906` (`-0.0003`) | `0.989` | `0.0202` | `0.9951` / `0.9838` | `-0.047` |
| **All** | **R6.3-Free-Shared** | 17/20 | `0.0015` | `0.9885` (`-0.0005`) | `0.9908` (`-0.0001`) | `1.060` | `0.0216` | `0.9955` / `0.9846` | **`-0.095`** |
| **All** | **R6.3-Free** *(độc lập)* | 17/20 | `0.0040` | `0.9878` (`-0.0012`) | `0.9900` (`-0.0009`) | `2.579` | `0.0544` | `0.9906` / `0.9826` | `-0.253` |
| **All** | **R6.3-Free-Shared-Matched** | 17/20 | `0.0015` | `0.9883` (`-0.0007`) | `0.9908` (`-0.0001`) | `1.005` | `0.0203` | `0.9959` / `0.9859` | `-0.092` |
| **All** | **R6.3-Free-Matched** | 16/20 | `0.0008` | **`0.9885`** (`-0.0005`) | **`0.9907`** (`-0.0002`) | `0.947` | `0.0193` | **`0.9968` / `0.9896`** | **`-0.104`** |
| **A** | **R6.3 / Free-Shared / Free / Free-Matched** | 8/8/8/8 | `0.0011 / 0.0013 / 0.0045 / 0.0006` | `0.9900 / 0.9903 / 0.9892 / 0.9904` | `0.9948 / 0.9951 / 0.9948 / 0.9951` | `0.956 / 0.979 / 3.177 / 0.920` | `0.0165 / 0.0164 / 0.0589 / 0.0155` | `0.9838 / 0.9846 / 0.9826 / 0.9896` *(min)* | `-0.010 / -0.062 / -0.273 / -0.084` |
| **C** | **R6.3 / Free-Shared / Free / Free-Matched** | 9/9/9/8 | `0.0013 / 0.0016 / 0.0035 / 0.0010` | `0.9870 / 0.9868 / 0.9864 / 0.9866` | `0.9863 / 0.9865 / 0.9852 / 0.9862` | `1.018 / 1.132 / 2.047 / 0.971` | `0.0235 / 0.0262 / 0.0504 / 0.0227` | `0.9863 / 0.9871 / 0.9852 / 0.9924` *(min)* | `-0.080 / -0.125 / -0.236 / -0.122` |

### 3.2. Kiểm định ghép cặp (`paired-comparisons.csv`, `All n=20`) và phát hiện cốt lõi về Valid Mask

| So sánh ghép cặp (`A − B`) | `Δ DINOv3` mean / med (`+/-/=`, `p`) | `Δ Depth` mean / med (`+/-/=`, `p`) | `Δ M_RGB_MAE` (`n=17`) | `Δ Indep Shadow Gap` (`n=17`, `p`) |
|---|---:|---:|---:|---:|
| **`R6.3 − R6.3-Free-Shared`** *(cùng mask)* | `-0.00004` / `0.00000` (`+7/-7/=6`, `p=1.000`) | `-0.00021` / `0.00000` (`+8/-6/=6`, `p=0.791`) | `-0.071` (`p=0.180`) | **`+0.048`** (`+13/-0/=4`, `p=0.0002`) |
| **`R6.3 − R6.3-Free-Shared-Matched`** | `+0.00019` / `0.00000` (`+7/-7/=6`, `p=1.000`) | `-0.00023` / `0.00000` (`+7/-7/=6`, `p=1.000`) | `-0.016` (`p=0.180`) | **`+0.045`** (`+13/-1/=3`, `p=0.0018`) |
| **`R6.3 − R6.3-Free-Matched`** *(0 Albedo!)* | **`-0.00003` / `0.00000`** (`+6/-8/=6`, **`p=0.791`**) | **`-0.00015` / `0.00000`** (`+7/-7/=6`, **`p=1.000`**) | `+0.042` (`p=0.180`) | **`+0.057`** (`+12/-2/=3`, `p=0.0129`) |
| **`R6.3 − R6.3-Free`** *(chưa cân bằng mask/budget)* | `+0.00070` / `+0.00035` (`+14/-3/=3`, `p=0.0127`) | `+0.00056` / `+0.00010` (`+11/-6/=3`, `p=0.332`) | `-1.590` (`p<0.0001`) | `+0.206` (`+17/-0/=0`, `p<0.0001`) |
| **`Full(1,1) Albedo − Free`** | `+0.00283` / `+0.00086` (`+15/-2/=3`, `p=0.0023`) | `+0.00089` / `0.00000` (`+9/-8/=3`, `p=1.000`) | `-1.524` (`p=0.0003`) | `+0.207` (`+17/-0/=0`, `p<0.0001`) |

**Phát hiện cơ chế quan trọng nhất của Round 6.1:**
1. **Khi cố định cùng valid mask (`Free-Shared`) hoặc cân bằng ngân sách chỉnh sửa (`Free-Matched`), DiffusionRenderer KHÔNG vượt trội luminance-only trên DINOv3 hay Depth (`p = 0.79–1.00`)**, trong khi `Free` làm dịu bóng theo thước đo độc lập gấp `~2.2×` và giữ `M_highpass_corr` min tốt hơn (`0.9896` vs `0.9838`).
2. **Tại sao `R6.3-Free` độc lập lại lệch `2.6×` về MAE (`2.579` vs `0.989`) và giảm DINO mạnh ở `(1,1)` (`+0.00283` lợi thế danh nghĩa cho Albedo)?**
   Kiểm tra `valid_fraction_of_M` trên từng ảnh vạch trần nguyên nhân bất ngờ: trên các vùng **tán cây/bụi cây tối**, DiffusionRenderer dự đoán `Y(Ahat) < 0.02`, làm mask hợp lệ `m` của Albedo **tự động loại trừ tán cây** (`A02: 0.0%`, `A04: 0.0%`, `C01: 0.0%`, `C06: 0.2%`, `A09: 3.7%`, `A06: 10.3%`, `A01: 21.2%` so với **`88.0%–99.9%`** ở `Free-Standalone`). Khi `Free-Standalone` bỏ điều kiện `Y_A >= 0.02`, nó chạy lọc phẳng tương phản trực tiếp lên tán cây — và riêng ca lỗi tán cây **`A01`** (`ΔDINO = -0.0445` ở `Free(1,1)` so với `-0.0072` ở `Albedo(1,1)`) chiếm tới **`65.9%`** toàn bộ khoảng cách `Albedo − Free` ở `(1,1)` (loại `A01`, mean chênh giảm từ `+0.00283` xuống `+0.00102`)!
3. Phân tích trên tập cơ chế `ActiveM (n=17)` và `ActiveSkyM (n=15)` giữ nguyên hoàn toàn cùng xu hướng (`R6.3` vs `R6.3-Free-Matched`: `ΔDINO = -0.0006` vs `-0.0006`, `MAE = 0.989` vs `0.947`), xác nhận kết luận không bị bóp méo bởi 3 slot `M=0` (`A03, A10, C08`) hay 2 slot `sky_unavailable` (`C03, C06`).

---

## 4. Kết quả Sensitivity Analysis (`α × β`) và Clipping OFAT

### 4.1. Heatmaps `α × β` (A/C × Albedo/Free)

![Heatmap Delta DINOv3](figures/heatmap_dino_delta.png)
![Heatmap M RGB MAE](figures/heatmap_lpips_mae.png)
![Heatmap Independent Shadow Gap](figures/heatmap_indep_shadow.png)
![Heatmap d Saturation](figures/heatmap_saturation.png)

### 4.2. Đường đánh đổi Pareto & Clipping OFAT

![Pareto Trade-off](figures/pareto_tradeoff.png)
![Clipping OFAT](figures/clipping_ofat.png)

### 4.3. Bảng bão hòa & độ nhạy Clipping OFAT (`All n=20`, `pre_clip = 0.00%` mọi điểm)

| Mốc neo (`α, β`) | Mode | `d_bound` | `a_bound` | LPIPS `F→Syn` | `Δ DINOv3` | `Δ Depth` | `M` RGB MAE | `d` sat % | `a` sat % | `L` clamp % |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `orig (0.25, 0.50)` | Albedo | `1.10` | `1.20` | `0.0007` | `-0.0003` | `-0.0002` | `0.811` | `18.8%` | `0.0%` | `0.03%` |
| `orig (0.25, 0.50)` | Albedo | `1.20` | `1.20` | `0.0012` | `-0.0005` | `-0.0003` | `0.989` | `8.1%` | `1.4%` | `1.18%` |
| `orig (0.25, 0.50)` | Albedo | `1.40` | `1.20` | `0.0012` | `-0.0006` | `-0.0003` | `0.999` | `1.7%` | `2.8%` | `1.24%` |
| `orig (0.25, 0.50)` | Albedo | `1.20` | `1.10` | `0.0007` | `-0.0003` | `-0.0001` | `0.815` | `8.1%` | `6.4%` | `0.02%` |
| `orig (0.25, 0.50)` | Albedo | `1.20` | `1.40` | `0.0012` | `-0.0005` | `-0.0003` | `0.991` | `8.1%` | `0.0%` | `1.39%` |
| `full (1.00, 1.00)` | Albedo | `1.10` | `1.20` | `0.0018` | `-0.0016` | `-0.0002` | `2.018` | `31.0%` | `0.7%` | `2.19%` |
| `full (1.00, 1.00)` | Albedo | `1.20` | `1.20` | `0.0026` | `-0.0021` | `-0.0004` | `2.311` | `19.6%` | `4.1%` | `4.26%` |
| `full (1.00, 1.00)` | Albedo | `1.40` | `1.20` | `0.0028` | `-0.0022` | `-0.0004` | `2.362` | `9.3%` | `7.2%` | `4.42%` |
| `full (1.00, 1.00)` | Albedo | `1.20` | `1.10` | `0.0016` | `-0.0014` | `-0.0001` | `1.913` | `19.6%` | `16.9%` | `0.30%` |
| `full (1.00, 1.00)` | Albedo | `1.20` | `1.40` | `0.0027` | `-0.0021` | `-0.0003` | `2.327` | `19.6%` | `0.0%` | `5.47%` |
| `full (1.00, 1.00)` | Free | `1.10` | `1.20` | `0.0044` | `-0.0031` | `-0.0007` | `2.921` | `43.5%` | `1.2%` | `4.92%` |
| `full (1.00, 1.00)` | Free | `1.20` | `1.20` | `0.0075` | `-0.0049` | `-0.0013` | `3.835` | `29.3%` | `13.9%` | `11.53%` |
| `full (1.00, 1.00)` | Free | `1.40` | `1.20` | `0.0081` | `-0.0051` | `-0.0013` | `4.033` | `15.6%` | `26.5%` | `11.85%` |
| `full (1.00, 1.00)` | Free | `1.20` | `1.10` | `0.0040` | `-0.0026` | `-0.0006` | `2.760` | `29.3%` | `43.5%` | `0.32%` |
| `full (1.00, 1.00)` | Free | `1.20` | `1.40` | `0.0077` | `-0.0051` | `-0.0012` | `3.884` | `29.3%` | `0.0%` | `15.57%` |

**Ba phát hiện quan trọng từ lưới độ nhạy & OFAT:**
1. **Nới `d_ratio_bound` hoặc `a_ratio_bound` từ `1.20 → 1.40` gần như phẳng hoàn toàn** (ngay cả ở `α=1, β=1` chỉ tăng `+0.05` MAE ở Albedo và `+0.20` ở Free): nguyên nhân trực tiếp là **giới hạn cứng `L` (`[0.80, 1.20] Y(T)`)** lập tức hấp thụ phần biên độ dư (`L clamp` tăng từ `4.26% → 5.47%` ở Albedo và `11.53% → 15.57%` ở Free) trên `~86%` diện tích của $M$!
2. **Tín hiệu bầu trời `b, c` hầu như không bão hòa ngay cả khi truyền 100% ($\alpha = 1.0$):** Tại $\alpha \in \{0.25, 0.50\}$, **`0/20`** slot chạm trần `b` hay `c`; tại $\alpha = 1.0$, chỉ **`1/20`** slot chạm trần `b` và **`3/20`** slot chạm trần `c`, nhưng `sky_fg_chroma_dist` đứng yên (`0.3865 → 0.3866`) còn `indep_sky_fg_luma_gap` thậm chí hơi tăng (`1.010 → 1.043`) và `ΔDINOv3` giảm đều xuống `-0.0013`.
3. **Điểm uốn rủi ro ở $\beta > 0.50$:** Trên `Free`, đẩy $\beta$ từ `0.50 → 1.0` ở Condition A làm `ΔDINOv3` lao dốc từ `-0.0015 → -0.0068` (chủ yếu do tán cây `A01`), trong khi độ giảm `indep_shadow_gap` gần như bão hòa từ $\beta = 0.50$ (`-0.273 → -0.295`).

---

## 5. Đánh giá trực quan đủ 20/20 slot (kèm ảnh gốc Original `X`, Agent Review)

> [!NOTE]
> Toàn bộ 20/20 bảng 3×3 và 10 ảnh highlight 1:1 native đều đặt **Original (`X`)** ở vị trí đầu tiên bên cạnh `R6.0`, `R6.3`, `R6.3-Free`, `Albedo (1,1)` và `Free (1,1)` (chi tiết từng slot tại [visual-review.csv](visual-review.csv)). Đây là **agent qualitative review**, không phải human evaluation độc lập.

### 5.1. Các ca lỗi mới lộ rõ ở tham số cao & Albedo-free (`A01`, `A05`, `C09`, `C07`)

- **`A01` (Madagascar — lỗi nặng nhất của `Free-Standalone`):** So với `Original (X)` và `R6.0`, `R6.3` (Albedo) giữ tán cây sạch vì `validAlb = 21.2%` bỏ qua tán cây tối. Ngược lại, `Free (1,1)` (`validFree = 98.1%`) làm bạc/phẳng toàn bộ lõi tán cây khô và tạo viền sáng halo dọc biên tán cây tiếp giáp bầu trời (`DINO = 0.9460`, giảm `-0.0445`).
- **`A05` (Luxembourg) & `C09` (Isle of Man) — lỗi lộ đường ranh $K/M$ khi $\alpha = 1.0$:** Khi truyền 100% độ tối bầu trời xuống mặt đường/bụi cây $M$, vùng $M$ tối hẳn xuống so với đồng cỏ/tường gạch $K$ đứng nguyên ngay sát bên (`A05`: `MAE = 5.19–5.29`, `DINO = 0.9829/0.9786`; `C09`: `MAE = 3.40–3.53`, `DINO = 0.9664/0.9651`).
- **`C07` (Dominican Republic) & `C10` (Laos) — ưu thế vật lý nhỏ của Albedo ở $\beta = 1.0$:** Trên crop 1:1 mặt tiền nhà hồng `C07` và cột bê tông/kính `C10`, `Free (1,1)` không phân biệt được vật liệu sáng/tối (viền mái trắng, song cửa tối, kính xanh tối) với bóng đổ nên làm bệt nhẹ tương phản vật liệu thật; `Albedo (1,1)` giữ viền mái và khung cửa sắc hơn một chút, nhưng ở mức `(1,1)` cả hai đều tụt DINO so với `R6.0`.

![A01 Highlight with Original X](highlights/highlight-A01.jpg)
![A05 Highlight with Original X](highlights/highlight-A05.jpg)
![C07 Highlight with Original X](highlights/highlight-C07.jpg)
![C09 Highlight with Original X](highlights/highlight-C09.jpg)

### 5.2. Các ca chuẩn so sánh (`A07`, `A08`, `C05`, `C10`) và trần cấu trúc (`A03`, `C01`)

- **`A07` (Jersey) & `A08` (Costa Rica):** Ở mức gốc `0.25/0.50`, `R6.3-Free` làm dịu bóng mái hiên, bóng xe đỏ (`A07`, `DINO = 0.9828` bằng `R6.3 = 0.9829`, `Depth = 0.9963 > 0.9920`) và bóng cây lốm đốm trên vạch qua đường (`A08`) rõ rệt hơn `R6.3` mà vẫn giữ sắc nét vạch sơn trắng.
- **`C05` (Northern Mariana Islands):** `R6.3-Free` (`0.9740`) và `Free (1,1)` (`0.9678`) nhỉnh hơn nhẹ `Albedo` (`0.9735` / `0.9667`), nhưng sắc hoàng hôn trên đường vẫn rất nhạt.
- **`A03` (Greenland) & `C01` (Curaçao):** Ở `A03`, mọi cấu hình kể cả `Free(1,1)` và `bound=1.40` đều bất biến 100% (`M = 0%`). Ở `C01`, `Free-Standalone` kích hoạt được trên bụi cây trái (`88.8%` valid so với `0%` ở Albedo), nhưng đường và tường nhà vẫn nằm trong `K` nên cảnh chạng vạng không cải thiện.

![A07 Highlight with Original X](highlights/highlight-A07.jpg)
![A08 Highlight with Original X](highlights/highlight-A08.jpg)
![C01 Highlight with Original X](highlights/highlight-C01.jpg)
![C05 Highlight with Original X](highlights/highlight-C05.jpg)
![C10 Highlight with Original X](highlights/highlight-C10.jpg)
![A03 Highlight with Original X](highlights/highlight-A03.jpg)

---

## 6. Trả lời trực tiếp 5 câu hỏi nghiên cứu

1. **DiffusionRenderer có mang lại lợi ích độc lập so với luminance-only không?**
   **Không chứng minh được lợi ích độc lập trên DINOv3 hay Depth ở cùng valid mask hoặc cùng ngân sách chỉnh sửa** (`R6.3 vs R6.3-Free-Matched`: `ΔDINO = -0.00003`, `p = 0.791`; `ΔDepth = -0.00015`, `p = 1.000`). Phần lớn lợi thế danh nghĩa của Albedo trước `Free-Standalone` đến từ việc DiffusionRenderer dự đoán `albedo < 0.02` trên tán cây tối, vô tình loại bỏ tán cây (`A01` chiếm `65.9%` chênh lệch tại `1,1`), cùng một ưu thế vật lý nhỏ trên viền kiến trúc tương phản mạnh (`C07`, `C10`) khi đẩy $\beta \to 1$.
2. **$\alpha = 0.25$ và $\beta = 0.50$ có đang quá bảo thủ không?**
   **Không quá bảo thủ một cách vô lý — tăng lên `1.0` không mở ra vùng hoạt động tốt hơn.** Dù $\alpha = 0.25$ còn rất xa trần clipping (`0/20` bão hòa), tăng $\alpha \to 1.0$ làm giảm DINOv3 đều đặn và làm lộ ranh giới $K/M$ (`A05`, `C09`) mà không kéo gần sắc độ/độ chói sky–foreground. Với $\beta$, mức `0.50` đã sát điểm bão hòa của `indep_shadow_gap` trong khi $\beta = 0.75–1.0$ tăng nhanh bão hòa `d`, `L` clamp và rủi ro bệt tán cây/vật liệu.
3. **Giới hạn chính đến từ hệ số, clipping, tín hiệu sky hay độ phủ $K/L/R$?**
   Theo thứ tự tác động thực nghiệm: **(1) Độ phủ $K/L/R$ (`58%` là $K$, `P = 0%` ở A) kết hợp với giới hạn `L` (`[0.80, 1.20] Y(T)`)** — đây là trần cứng khiến nới `d_bound`/`a_bound` lên `1.40` gần như vô hiệu; **(2) Tín hiệu bầu trời từ `R4.2` yếu** (ngay ở $\alpha = 1.0$ chỉ `1/20` slot bão hòa `b` và `3/20` bão hòa `c`, `C03/C06` `sky_unavailable`); **(3) Hệ số $\alpha, \beta$** chỉ đóng vai trò phụ; **(4) Clipping `d/a` ở `1.20` không phải nút thắt chính**.
4. **Có khoảng tham số ổn định trên nhiều ảnh hay chỉ cải thiện một số trường hợp?**
   **Chỉ cải thiện cục bộ trên một vài cảnh đô thị có $M$ lớn (`A07, A08, C07, C10`)**, không có vùng tham số nào cải thiện đồng đều trên đa số 20 ảnh. Mọi điểm $\alpha, \beta > 0$ đều đánh đổi nhẹ DINOv3 mà không tạo thay đổi thời tiết thuyết phục trên phần lớn cảnh nông thôn/tự nhiên (`A03, A04, A10, C01, C08`).
5. **Có phương án đơn giản hơn, rẻ hơn nhưng đạt chất lượng tương đương không?**
   **Có (nếu vẫn muốn hậu xử lý nhẹ):** một bộ lọc luminance đa tỷ lệ không dùng albedo (`s_free = log(Y_X + eps)`), đặt $\beta \approx 0.15–0.25$ và **loại trừ lớp `tree`/`vegetation`** (chỉ áp dụng trên bề mặt nhân tạo `building, house, storefront, road, sidewalk`), chạy thuần CPU (`~0.03s/ảnh`, `0 GB` VRAM, không phụ thuộc DiffusionRenderer non-commercial hay `diffusers==0.32.0`) cho kết quả ngang hoặc nhỉnh hơn `R6.3` ở cùng ngân sách. Tuy nhiên, **khuyến nghị thực tế nhất cho GeoCERA vẫn là giữ nguyên `R4.2` làm baseline chính thức** và không thêm bước hậu xử lý relighting vào core trước khi chạy pilot phân loại.

---

## 7. Cache, tách biệt chi phí Inference vs Diagnostics/Evaluation & Slurm Accounting

- **Tái sử dụng cache:** **100% cache hit** cho `X, T, F`, `20/20` bản đồ `diffuse_albedo` của Round 6, segmentation, depth và R4.2 parity (**0 lượt chạy lại SD1.5, ControlNet hay DiffusionRenderer**).
- **Khử trùng lặp theo pixel hash (`1.160` lượt cấu hình × slot):** `304` lượt tái sử dụng trực tiếp GPU metric của Round 6 (`26.2%`), `89` lượt khử trùng lặp nội bộ Round 6.1 (`7.7%`), chỉ phải chạy GPU metric mới cho **`767` ảnh duy nhất (`66.1%`, giảm `33.9%` chi phí GPU)**.
- **Phân tách chi phí thực thi (tổng 20 slot trên 2 CPU + 1× MIG `1g.18gb`, đỉnh VRAM `1.99 GiB`):**
  - **Chi phí inference/compositing thuần CPU (cho cả 1.160 cấu hình):** `74.12 s` precompute (`3.7s/slot` cho cả 3 mode; một mode `Free` đơn lẻ chỉ `~1.0s/slot`) + `249.96 s` compositing (`0.215s/cấu hình` trên 2 CPU).
  - **Chi phí diagnostics thuần CPU (767 ảnh duy nhất):** `151.78 s` (`0.20s/ảnh`).
  - **Chi phí GPU evaluation (LPIPS + DINOv3 + Depth trên 767 ảnh duy nhất):** `333.01 s` (`0.43s/ảnh`, `1.99 GiB` VRAM).
- **Tổng chi phí Slurm toàn chiến dịch Round 6.1 (16 job — [gpu-accounting.csv](gpu-accounting.csv)):** `1,656 s` (`27.6 phút` = **`0.4600 MIG-1g.18gb-hours`**), gồm `1,074 s` compute thành công (`499582: 497s`, `499583: 564s`, `499584: 13s`), `562 s` các lần thử lỗi/chạy dở (`499437` đã hoàn thành `11/11` + `175/175` CPU regression tests), và `20 s` helper/sync/transfer `srun`.
