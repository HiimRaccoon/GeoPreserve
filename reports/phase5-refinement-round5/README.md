# GeoCERA — Phase 5 Generation Refinement Round 5: Weather Intensity Calibration & Light-only Diagnostics

> [!IMPORTANT]
> **Trạng thái và phạm vi:** Đây là **thí nghiệm tinh chỉnh sinh ảnh trong không gian thử nghiệm (`src/geocera/experimental/round5.py`)** trên đúng **20 slot B3 đã khóa** (`B01–B10`, `D01–D10`) từ `reports/phase5-qualitative-b3/sample.jsonl` (SHA-256 `ea2a1fba...`). Thí nghiệm **không phải official pilot**, **không phải core integration (`P19–P22`)**, và **không thay đổi** tài liệu kiến trúc, `configs/base.json`, pipeline lõi hay artifact của các Round 1–4.

- **Nhánh / Reference commit:** `geocera/phases-1-3` @ `adf7de9c2486f0e0103fd0ae8b7f6d322123ca55`
- **Gallery tương tác native `1536×662` (có slider trước/sau, Strength Map, Light-only heatmap):** [`index.html`](index.html)
- **Bảng dữ liệu công bố:** [`summary.csv`](summary.csv) · [`per-slot.csv`](per-slot.csv) · [`road-strength-distribution.csv`](road-strength-distribution.csv) · [`light-only-summary.csv`](light-only-summary.csv) · [`light-only-per-slot.csv`](light-only-per-slot.csv) · [`light-only-per-region.csv`](light-only-per-region.csv) · [`visual-review.csv`](visual-review.csv) · [`computational-cost.csv`](computational-cost.csv)

---

## 1. Tóm tắt điều hành và kết luận theo ba giả thuyết

| Giả thuyết | Biến thể kiểm chứng | Kết luận thực nghiệm | Tác động đề xuất |
| :--- | :--- | :--- | :--- |
| **H1 — Road Strength:** `road_max = 0.35` đang kìm hãm độ ướt/phản chiếu đường | `R5.1 (0.45)`, `R5.2 (0.55)` vs `R5.0 (0.35)` | **Bác bỏ như giải pháp độc lập.** Trên 13/20 slot có `Road Inpaint` (`B=9/10`, `D=4/10`), tăng `road_max` lên `0.55` tăng `LPIPS(T→B3)` rất nhỏ (`+0.0030` ở B, `+0.0032` ở D) và **không tạo hiệu ứng mặt đường ướt hay phản chiếu đêm chân thực**, nhưng làm suy giảm `Depth` nghiêm trọng trên `B04` (`-0.0410`) và suy giảm `DINOv3` kèm vết loang bẩn mặt đường trên `B09` (`-0.0103`) và `D05` (`-0.0117`). | **Giữ nguyên `road_max = 0.35`.** |
| **H2 — CFG Scale:** Tăng CFG cải thiện bám sát prompt mưa (`B`) và đêm (`D`) | `R5.3 (B=8.0, D=8.5)`, `R5.4 (B=9.0, D=9.5)` vs `R5.0 (B=7.0, D=7.5)` | **Bác bỏ.** Strength map bất biến 100%, `LPIPS(R5.0→v)` gần như bằng 0 ở B (`0.0001 / 0.0002`) và rất nhỏ ở D (`0.0003 / 0.0009`), không biến cảnh nắng gắt (`D04, D06, D08`) thành cảnh đêm. Ngược lại, CFG cao làm nặng thêm **geographic hallucination chân trời** trên `D10` (`DINO -0.0092 / -0.0130`) và tụt `Depth` trên `D07` (`-0.0137 / -0.0261`) và `B04` (`-0.0054 / -0.0088`). | **Giữ nguyên `CFG B=7.0, D=7.5`.** |
| **H3 — Light-only (`S_L = 0`):** Light-only suy giảm tác dụng trong Differential Diffusion | `G0` vs `VAE_only` (0 bước U-Net) vs `R5.0–R5.4` + Counterfactual `h_i = 1` | **Xác nhận và phát hiện nguyên nhân gốc (Causal Discovery).** Ở `R5.0 (R4.2)`, tỷ lệ chiếu sáng `h_i` không dao động quanh `1.00` mà lệch hệ thống xuống **`0.9419`** (`0.0%` chạm clip `[0.80, 1.20]`, `|Final - T| = 1.438 RGB`). Tuy nhiên đối chứng **`VAE_only` (0 bước denoising)** cho **`h_raw = 0.9426` và `|Final - T| = 1.427 RGB`** — chứng minh **~98–99% biến thiên trong vùng `L` của `R4.2` đến từ sai lệch tái tạo độ sáng `-5.7%` cố hữu của SD1.5 VAE**, còn đóng góp chiếu sáng thực sự từ diffusion gần như bằng 0 (`~0.01–0.02 RGB` toàn cục, chỉ `~0.10 RGB` ở dải biên `16px` sát `R–L` trong `D`). Tăng `road_max` hay `CFG` hoàn toàn không cải thiện `L`. | **Không tăng `road_max`/`CFG`; cần minh bạch hóa và chốt chính sách `Light-only` trước khi tích hợp core `P19–P22` (xem Mục 7).** |
| **Quyết định `R5.5` (kết hợp)** | — | **KHÔNG chạy `R5.5`.** Theo đúng tiêu chí dừng ở Mục 3 của đề bài (*chỉ chạy R5.5 khi cả hai yếu tố đều cho tín hiệu tích cực riêng; nếu baseline tốt hơn thì giữ baseline*), cả `B` và `D` đều **giữ nguyên baseline `R5.0 (R4.2)`**. | **Giữ cấu hình `R4.2` cho cả B và D.** |

---

## 2. Ma trận thực nghiệm và cấu hình đã xác minh

Cấu hình khởi đầu `R5.0` lấy đúng theo resolved configuration thực thi của `R4.2` (không dùng nhầm `CFG=7.5, depth=0.90` đồng nhất):

- **Điều kiện B (Light Rain):** `CFG = 7.0`, `ControlNet Depth scale = 0.90`, `Exposure gain = 0.68`.
- **Điều kiện D (Night):** `CFG = 7.5`, `ControlNet Depth scale = 1.00`, `Exposure gain = 0.18`.
- **Tham số cố định trên mọi biến thể:** Prompt & negative prompt `G1`, `Sky/Cloud ∈ [0.45, 0.80]`, `Sidewalk ∈ [0.00, 0.30]`, `Road s_min = 0.00`, `gamma = 1.0`, `u_norm = clip(u / 0.5, 0, 1)`, Neumann smoothing (`600/160` iter, `alpha = 0.24`), Differential Diffusion (`SD1.5 Inpainting + ControlNet Depth + DPM-Solver++ 50 steps`), Light-aware compositing `24px`, native resolution `1536×662`, giữ nguyên source, seed, routing C2, segmentation và XAI score.

| Variant | Road `s_max` | CFG (B) | CFG (D) | Diffusion mới | Cache reuse | Ghi chú xác minh |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **R5.0 (Baseline R4.2)** | `0.35` | `7.0` | `7.5` | `0` | `20` | **20/20 bit-exact** với `R4.2` (`output_pixel_hash` khớp 100%). Chạy thêm 20 lượt `VAE_only` (0 bước U-Net). |
| **R5.1 (Road +0.10)** | `0.45` | `7.0` | `7.5` | `14`\* | `6` | 13 slot có Road Inpaint đổi strength map; 6 slot D không có Road Inpaint tái sử dụng cache. |
| **R5.2 (Road +0.20)** | `0.55` | `7.0` | `7.5` | `13` | `7` | 13 slot Road Inpaint sinh mới; 7/7 slot không có Road Inpaint (`B03`, `D01/03/06/07/08/10`) tái sử dụng cache. |
| **R5.3 (CFG +1.0)** | `0.35` | `8.0` | `8.5` | `20` | `0` | Strength map bất biến 100% trên cả 20 slot; toàn bộ 20 proposal sinh mới. |
| **R5.4 (CFG +2.0)** | `0.35` | `9.0` | `9.5` | `20` | `0` | Strength map bất biến 100% trên cả 20 slot; toàn bộ 20 proposal sinh mới. |
| **R5.5 (Combined)** | — | — | — | **Bỏ qua** | — | Không có tín hiệu cải thiện tích cực độc lập từ Road Strength hoặc CFG trên cả B và D. |

*\*Lưu ý kiểm toán:* Task `483157_0` (`R5.0` B) thất bại sớm (31s) vì phát hiện lỗi kiểu JSON `int 7` vs `float 7.0` trong `proposal_key` khi đối chiếu strict parity với `R4.2`; lỗi đã được sửa ngay trong `src/geocera/experimental/round5.py` (giữ nguyên kiểu `int` từ `configs/base.json`) và xác minh lại ở `483170_0` (`10/10` bit-exact). Do `483158_0` (`R5.1` B) chạy song song trước bản vá, slot `B03` (không có Road Inpaint) đã sinh thêm 1 lượt thay vì reuse cache (`14` thay vì `13`); ảnh kết quả của `B03` trong `R5.1` được xác minh **giống tuyệt đối từng pixel** với `R5.0`.

---

## 3. Tổng hợp định lượng (`R5.0–R5.4` và đối chiếu `G0`)

> **Nguyên tắc diễn giải:** Không xem `LPIPS` cao hơn là bằng chứng thời tiết chân thực hơn; không mặc định `Road R/T Laplacian` càng gần `1.0` luôn càng tốt (mặt đường ướt hợp lý có thể đổi độ tương phản/phản chiếu); không tạo điểm tổng hợp với trọng số tùy ý. Toàn bộ **100/100** cặp slot–variant đều đạt **`Keep pixel error = 0.0000`** và **UI byte identity 100%**.

### 3.1. Toàn bộ 20 slot (`All`, `n = 20`) và theo điều kiện (`B: n = 10`, `D: n = 10`)

| Tập con | Variant | LPIPS Orig→Syn | LPIPS T→Syn | LPIPS R5.0→v | DINOv3 cos | Depth cons. | Grid Res. Near | Road R/T Lap | Road Steps | Inpaint Steps |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** (`n=20`) | G0 | `0.1490±0.0997` | `0.0361±0.0249` | — | `0.9749±0.0329` | `0.9863±0.0122` | `0.3672±0.2827` | `2.1539±1.5177` | — | — |
| | **R5.0** | `0.1366±0.0985` | `0.0192±0.0160` | `0.0000` | **`0.9877±0.0098`** | **`0.9898±0.0075`** | `0.1360±0.1000` | `1.0235±0.1070` | `14.91±3.75` | `24.90±11.52` |
| | R5.1 | `0.1375±0.0982` | `0.0202±0.0159` | `0.0005±0.0006` | `0.9872±0.0102` | `0.9887±0.0111` | `0.1361±0.1006` | `1.0592±0.1363` | `19.33±4.78` | `27.13±10.30` |
| | R5.2 | `0.1383±0.0979` | `0.0212±0.0160` | `0.0014±0.0016` | `0.9863±0.0115` | `0.9878±0.0145` | `0.1350±0.0996` | `1.1061±0.1672` | `23.83±5.73` | `29.40±9.35` |
| | R5.3 | `0.1371±0.0987` | `0.0198±0.0163` | `0.0002±0.0002` | `0.9870±0.0109` | `0.9888±0.0096` | `0.1356±0.0985` | `1.0263±0.1068` | `14.91±3.75` | `24.90±11.52` |
| | R5.4 | `0.1375±0.0988` | `0.0205±0.0167` | `0.0006±0.0009` | `0.9867±0.0115` | `0.9880±0.0118` | `0.1364±0.0988` | `1.0298±0.1072` | `14.91±3.75` | `24.90±11.52` |
| **Cond B** (`n=10`) | G0 | `0.0542±0.0151` | `0.0264±0.0150` | — | `0.9889±0.0108` | `0.9881±0.0154` | `0.6992±0.3019` | `1.5218±0.2649` | — | — |
| | **R5.0** | `0.0420±0.0112` | `0.0130±0.0092` | `0.0000` | **`0.9942±0.0052`** | **`0.9932±0.0073`** | `0.2470±0.0540` | `0.9814±0.0827` | `14.22±4.35` | `16.92±6.51` |
| | R5.1 | `0.0432±0.0113` | `0.0145±0.0094` | `0.0007±0.0007` | `0.9936±0.0062` | `0.9909±0.0146` | `0.2491±0.0571` | `1.0156±0.1148` | `18.44±5.55` | `20.05±7.11` |
| | R5.2 | `0.0444±0.0118` | `0.0158±0.0100` | `0.0020±0.0018` | `0.9929±0.0081` | `0.9891±0.0202` | `0.2489±0.0567` | `1.0559±0.1226` | `22.78±6.65` | `23.21±8.05` |
| | R5.3 | `0.0423±0.0114` | `0.0134±0.0094` | `0.0001±0.0001` | `0.9939±0.0054` | `0.9926±0.0090` | `0.2467±0.0535` | `0.9843±0.0824` | `14.22±4.35` | `16.92±6.51` |
| | R5.4 | `0.0426±0.0116` | `0.0137±0.0097` | `0.0002±0.0002` | `0.9936±0.0057` | `0.9923±0.0101` | `0.2497±0.0579` | `0.9887±0.0847` | `14.22±4.35` | `16.92±6.51` |
| **Cond D** (`n=10`) | G0 | `0.2438±0.0280` | `0.0458±0.0296` | — | `0.9609±0.0417` | `0.9844±0.0083` | `0.2344±0.1412` | `3.5761±2.2652` | — | — |
| | **R5.0** | `0.2312±0.0213` | `0.0253±0.0192` | `0.0000` | **`0.9812±0.0092`** | `0.9864±0.0064` | `0.0916±0.0752` | `1.1180±0.1019` | `16.47±1.06` | `32.87±9.83` |
| | R5.1 | `0.2318±0.0221` | `0.0259±0.0192` | `0.0002±0.0004` | `0.9808±0.0095` | `0.9865±0.0062` | `0.0909±0.0737` | `1.1573±0.1436` | `21.32±1.36` | `34.22±7.85` |
| | R5.2 | `0.2322±0.0227` | `0.0266±0.0195` | `0.0008±0.0013` | `0.9798±0.0108` | `0.9866±0.0057` | `0.0894±0.0707` | `1.2191±0.2171` | `26.19±1.63` | `35.58±5.89` |
| | R5.3 | `0.2318±0.0216` | `0.0263±0.0195` | `0.0003±0.0003` | `0.9801±0.0109` | `0.9850±0.0091` | `0.0911±0.0720` | `1.1210±0.1015` | `16.47±1.06` | `32.87±9.83` |
| | R5.4 | `0.2324±0.0218` | `0.0272±0.0198` | `0.0009±0.0011` | `0.9797±0.0117` | `0.9837±0.0124` | `0.0910±0.0694` | `1.1221±0.1019` | `16.47±1.06` | `32.87±9.83` |

*(Số support thực tế: `Grid Res. Near`: `All n=7`, `B n=2`, `D n=5`; `Road R/T Lap` & `Road Steps`: `All n=13`, `B n=9`, `D n=4`. Median và paired delta đầy đủ cho `Tail (n=10)` và `Medium (n=10)` có trong [`summary.csv`](summary.csv).)*

### 3.2. Tập con Road Inpaint & Strength Map thực sự thay đổi (`n = 13`: `B = 9`, `D = 4`)

Xác minh từ [`road-strength-distribution.csv`](road-strength-distribution.csv): đúng **13/20 slot** có `Road Inpaint` (`B01, B02, B04–B10` và `D02, D04, D05, D09`), và **đúng 13/13 slot đó** có `strength_changed_vs_r50 = True` ở `R5.1` và `R5.2` (100% pixel `Road Inpaint` có `s > 0` và đổi giá trị). Do đó tập `Road_Inpaint` và tập `Slots có strength map thực sự thay đổi` trùng khớp nhau hoàn toàn cho `R5.1/R5.2`, trong khi ở `R5.3/R5.4` có `0/20` slot đổi strength map.

| Tập con | Variant | LPIPS T→Syn (Δ vs R5.0) | LPIPS R5.0→v | DINOv3 (Δ vs R5.0) | Depth (Δ vs R5.0) | Road R/T Lap | Road Strength (raw/smooth mean) | Road Steps | Latent Cells đổi step |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Road All** (`n=13`) | **R5.0** | `0.0187±0.0176` (`0.0000`) | `0.0000` | `0.9891±0.0105` (`0.0000`) | `0.9908±0.0083` (`0.0000`) | `1.0235±0.1070` | `0.3092 / 0.3092` | `14.91` | `0.0` |
| | R5.1 | `0.0203±0.0175` (`+0.0016`) | `0.0007` | `0.9884±0.0111` (`-0.0007`) | `0.9891±0.0134` (`-0.0017`) | `1.0592±0.1363` | `0.3975 / 0.3975` | `19.33` | `2442.2` |
| | R5.2 | `0.0218±0.0178` (`+0.0031`) | `0.0021` | `0.9870±0.0130` (`-0.0021`) | `0.9878±0.0178` (`-0.0030`) | `1.1061±0.1672` | `0.4859 / 0.4859` | `23.83` | `2524.0` |
| **B Road** (`n=9`) | **R5.0** | `0.0134±0.0097` (`0.0000`) | `0.0000` | `0.9939±0.0054` (`0.0000`) | `0.9930±0.0077` (`0.0000`) | `0.9814±0.0827` | `0.2957 / 0.2957` | `14.22` | `0.0` |
| | R5.1 | `0.0149±0.0098` (`+0.0015`) | `0.0008` | `0.9933±0.0065` (`-0.0006`) | `0.9905±0.0154` (`-0.0025`) | `1.0156±0.1148` | `0.3802 / 0.3802` | `18.44` | `2291.0` |
| | R5.2 | `0.0164±0.0104` (`+0.0030`) | `0.0022` | `0.9925±0.0085` (`-0.0014`) | `0.9884±0.0213` (`-0.0046`) | `1.0559±0.1226` | `0.4647 / 0.4647` | `22.78` | `2353.1` |
| **D Road** (`n=4`) | **R5.0** | `0.0307±0.0268` (`0.0000`) | `0.0000` | `0.9783±0.0117` (`0.0000`) | `0.9859±0.0085` (`0.0000`) | `1.1180±0.1019` | `0.3395 / 0.3395` | `16.47` | `0.0` |
| | R5.1 | `0.0323±0.0264` (`+0.0016`) | `0.0006` | `0.9772±0.0120` (`-0.0011`) | `0.9860±0.0079` (`+0.0001`) | `1.1573±0.1436` | `0.4365 / 0.4365` | `21.32` | `2782.5` |
| | R5.2 | `0.0339±0.0264` (`+0.0032`) | `0.0020` | `0.9746±0.0139` (`-0.0037`) | `0.9863±0.0068` (`+0.0004`) | `1.2191±0.2171` | `0.5335 / 0.5335` | `26.19` | `2908.5` |

### 3.3. Median, Tail/Medium và các slot suy giảm nặng nhất (Worst-case drops vs R5.0)

- **Tail (`n=10`):** `R5.0` đạt DINO `0.9888±0.0085`, Depth `0.9887±0.0081`; `R5.2` giảm DINO còn `0.9865±0.0118` (`-0.0023`); `R5.4` giảm Depth còn `0.9860±0.0138` (`-0.0027`).
- **Medium (`n=10`):** `R5.0` đạt DINO `0.9867±0.0114` (median `0.9919`), Depth `0.9909±0.0071` (median `0.9933`); `R5.2` giảm Depth còn `0.9865±0.0195` (`-0.0044`); `R5.4` giảm DINO còn `0.9849±0.0140` (`-0.0018`).
- **Danh sách slot suy giảm DINOv3 & Depth lớn nhất so với `R5.0`:**
  - **R5.1 (`road_max=0.45`):** DINO: `B09 (-0.0039)`, `D05 (-0.0036)`, `B08 (-0.0007)`; Depth: **`B04 (-0.0232: 0.9728→0.9496)`**.
  - **R5.2 (`road_max=0.55`):** DINO: **`D05 (-0.0117: 0.9774→0.9657)`**, **`B09 (-0.0103: 0.9815→0.9712)`**, `D02 (-0.0024)`; Depth: **`B04 (-0.0410: 0.9728→0.9318)`**.
  - **R5.3 (`CFG +1.0`):** DINO: **`D10 (-0.0092: 0.9686→0.9594)`**, `D03 (-0.0012)`, `B04 (-0.0011)`; Depth: **`D07 (-0.0137: 0.9792→0.9656)`**, `B04 (-0.0054)`.
  - **R5.4 (`CFG +2.0`):** DINO: **`D10 (-0.0130: 0.9686→0.9555)`**, `B04 (-0.0023)`, `D03 (-0.0018)`; Depth: **`D07 (-0.0261: 0.9792→0.9531)`**, `B04 (-0.0088)`.

---

## 4. Phân tích chuyên sâu: Chẩn đoán Light-only (`G0` vs `VAE_only` vs `R5.0–R5.4`)

Trong 20 slot, có **18 slot chứa vùng Light-only (`L`)** (tổng `95` vùng độc lập; 2 slot không có `L` là `B08` và `D07`). Bảng dưới tổng hợp phân bố `h_i` (thang đo cố định `[0.80, 1.20]`) và mức đóng góp trực tiếp trên `L` (sau loại UI) cùng đối chứng counterfactual `h_i = 1` (không chạy lại diffusion) và đối chứng `VAE_only` (encode–decode 0 bước U-Net qua đúng SD1.5 VAE):

### 4.1. Phân bố `h_i` và đóng góp thực tế trên `L` (`All: n=18`, `B: n=9`, `D: n=9`)

| Tập con | Variant | Mức gộp | `h_raw` mean | `h_raw` MAD\|h-1\| | Clip % | `h_clip` MAD\|h-1\| | `<0.01` | `<0.02` | `<0.05` | \|Final−T\| RGB | Pre-feather RGB | \|Prop−T\| RGB | Near 16px RGB | Interior >16px | CF `h=1` (L / R spill) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | **G0** | pixel | `0.9568` | `0.2267` | **`42.4%`** | `0.1396` | `3.2%` | `6.3%` | `15.8%` | `3.929` | `4.197` | `14.90` | `5.328` | `3.898` | `3.929 / 0.0102` |
| | **G0** | slot | `0.9802` | `0.2066` | `36.3%` | `0.1316` | `3.4%` | `6.7%` | `16.6%` | `3.946` | `4.351` | `15.49` | `4.789` | `4.077` | `3.946 / 0.0114` |
| | **G0** | region (`95`) | `1.0506` | `0.2682` | `42.8%` | `0.1399` | `3.2%` | `6.2%` | `15.3%` | `3.587` | `4.231` | `17.55` | — | — | — |
| | **VAE_only** | pixel | **`0.9426`** | **`0.0574`** | **`0.0%`** | **`0.0574`** | `0.2%` | `1.4%` | `34.8%` | **`1.427`** | `1.530` | `4.57` | `1.368` | `1.429` | `1.427 / 0.0055` |
| | **R5.0 (R4.2)** | pixel | **`0.9419`** | **`0.0582`** | **`0.0%`** | **`0.0582`** | `0.3%` | `1.5%` | `33.7%` | **`1.438`** | `1.541` | `4.59` | `1.378` | `1.440` | `1.438 / 0.0064` |
| | **R5.0 (R4.2)** | slot | `0.9409` | `0.0591` | `0.0%` | `0.0591` | `0.6%` | `2.3%` | `34.5%` | `1.534` | `1.700` | `5.34` | `1.290` | `1.562` | `1.534 / 0.0043` |
| | **R5.0 (R4.2)** | region (`95`) | `0.9407` | `0.0594` | `0.0%` | `0.0594` | `1.1%` | `3.4%` | `31.0%` | `1.381` | `1.646` | `6.19` | — | — | — |
| | **R5.2** | pixel | `0.9417` | `0.0583` | `0.0%` | `0.0583` | `0.3%` | `1.6%` | `33.7%` | `1.441` | `1.544` | `4.60` | `1.375` | `1.442` | `1.441 / 0.0062` |
| | **R5.4** | pixel | `0.9418` | `0.0583` | `0.0%` | `0.0583` | `0.3%` | `1.6%` | `33.5%` | `1.440` | `1.543` | `4.60` | `1.388` | `1.441` | `1.440 / 0.0065` |
| **B** | G0 | pixel | `0.9472` | `0.1903` | `37.9%` | `0.1378` | `3.0%` | `6.1%` | `15.5%` | `5.318` | `5.643` | `17.83` | `6.413` | `5.287` | `5.318 / 0.0151` |
| | VAE_only | pixel | `0.9462` | `0.0538` | `0.0%` | `0.0538` | `0.6%` | `3.1%` | `46.8%` | `1.809` | `1.920` | `6.41` | `1.420` | `1.820` | `1.809 / 0.0119` |
| | **R5.0** | pixel | `0.9464` | `0.0536` | `0.0%` | `0.0536` | `0.8%` | `3.5%` | `47.1%` | `1.808` | `1.917` | `6.42` | `1.359` | `1.820` | `1.808 / 0.0139` |
| **D** | G0 | pixel | `0.9637` | `0.2528` | `45.8%` | `0.1410` | `3.3%` | `6.4%` | `16.0%` | `2.900` | `3.128` | `12.74` | `4.544` | `2.869` | `2.900 / 0.0067` |
| | VAE_only | pixel | `0.9399` | `0.0601` | `0.0%` | `0.0601` | `0.0%` | `0.1%` | `25.9%` | `1.145` | `1.240` | `3.21` | `1.304` | `1.142` | `1.145 / 0.0006` |
| | **R5.0** | pixel | `0.9385` | `0.0615` | `0.0%` | `0.0615` | `0.0%` | `0.1%` | `23.8%` | `1.165` | `1.262` | `3.24` | `1.401` | `1.161` | `1.165 / 0.0006` |

- **Phân vị `h_clip` (pixel-weighted trên 18 slot có `L`):**
  - **G0:** `median = 0.9121`, `std = 0.1309`, `P5 = 0.8033`, `P25 = 0.8227`, `P75 = 1.0348`, `P95 = 1.1803`, chạm cận dưới `30.1%`, chạm cận trên `12.3%` (`h_raw ∈ [0.1455, 11.5363]`).
  - **VAE_only:** `median = 0.9439`, `std = 0.0155`, `P5 = 0.9154`, `P25 = 0.9332`, `P75 = 0.9534`, `P95 = 0.9645`, chạm clip `0.0%`.
  - **R5.0 (R4.2):** `median = 0.9431`, `std = 0.0157`, `P5 = 0.9147`, `P25 = 0.9324`, `P75 = 0.9527`, `P95 = 0.9642`, chạm clip `0.0%` (`h_raw ∈ [0.8076, 1.5071]`).
- **Phân bố theo nhãn ngữ nghĩa (`G0` → `VAE_only` vs `R5.0`):** Trên **mọi nhãn chính** (`tree`: `1.48M px`, `building`: `956K px`, `house`: `879K px`, `sky`: `708K px`, `road`: `479K px`, `vegetation`: `36K px`, `sidewalk`: `29K px`), `R5.0` trùng khớp với `VAE_only` tới mức `0.000–0.002` về `h_raw` và `0.00–0.02 RGB` về `|Final - T|` (ví dụ: `tree`: `1.30 vs 1.30 RGB`; `building`: `1.74 vs 1.76 RGB`; `house`: `1.08 vs 1.10 RGB`; `sky`: `1.82 vs 1.83 RGB`).
- **Ý nghĩa khoa học trực tiếp:** Giả thuyết ban đầu dự đoán `h_i` co về `1.00`. Dữ liệu thực tế tinh tế hơn nhiều: `h_i` co vào một dải hẹp quanh **`0.942 ± 0.016`** (không chạm clip), làm tối nhẹ đồng đều `~1.44 RGB` toàn bộ vùng `L` (và lan sang vùng `R` qua cầu nối `R–L` chỉ `0.0064 RGB`). Đối chứng `VAE_only` chứng minh **độ tối `~5.7%` này không phải hiệu ứng chiếu sáng từ diffusion mà là sai lệch tái tạo độ sáng (luminance reconstruction bias) của chính SD1.5 VAE** khi mã hóa–giải mã `T`! Nói cách khác, **với `S_L = 0`, cơ chế Light-only gần như mất hoàn toàn tín hiệu chiếu sáng từ diffusion** (chỉ còn `~0.01–0.02 RGB` toàn cục và `~0.10 RGB` trong dải biên `16px` sát `R–L` ở điều kiện `D` do latent mixing `8×8`).

---

## 5. Đánh giá trực quan (Agent Qualitative Review) và ảnh minh họa tiêu biểu

> **Lưu ý minh bạch:** Toàn bộ đánh giá trực quan dưới đây (và trong [`visual-review.csv`](visual-review.csv)) là **qualitative review của agent** sau khi kiểm tra trực tiếp cả 20 board (`boards/B01.jpg–D10.jpg`), 10 ảnh cận cảnh ưu tiên 1:1 (`highlights/`), và các bảng chẩn đoán Light-only (`light-only/`), **không phải đánh giá con người độc lập (human evaluation)**.

### 5.1. Điều kiện B — Light Rain: Tăng `road_max` làm giảm Depth/DINO nhưng không tạo mặt đường ướt

- **`B04` (Hong Kong — worst Depth drop):** Tăng `road_max` từ `0.35 → 0.45 → 0.55` làm tụt mạnh `Depth Consistency` (`0.9728 → 0.9496 → 0.9318`, `-0.0410`) kèm sắc tối loang nhẹ trên mặt đường cao tốc, vẫn khô ráo không có vệt nước/phản chiếu.

![Highlight B04 — Depth drop khi tăng Road Strength](highlights/highlight-B04.jpg)

- **`B09` (Åland — worst DINO drop ở B):** Nhựa đường màu đỏ đặc trưng xuất hiện mảng tối/nhòe quanh vạch đường bảo vệ ở `R5.2` (`DINO 0.9815 → 0.9712`, `-0.0103`), đồng thời bảng Light-only phía dưới cho thấy sự tương phản tuyệt đối giữa `G0` (biến thiên đỏ/xanh gắt chạm clip) và `R5.0` (phẳng đồng nhất sắc xanh nhạt `~0.94` do VAE).

![Highlight B09 — Road blotching ở R5.2](highlights/highlight-B09.jpg)
![Light-only B09 — G0 vs R5.0 fixed scale](light-only/light-only-B09.jpg)

- **`B08` (Slovenia — đường sỏi trắng):** Ở cận cảnh 1:1, `R5.2` tăng `Road R/T Laplacian` từ `1.171 → 1.341` với các chấm thẫm lấm tấm trên sỏi mà không giống sỏi ướt.

![Highlight B08 — Đường sỏi trắng](highlights/highlight-B08.jpg)

### 5.2. Điều kiện D — Night: `road_max` gây loang bẩn mặt đường, `CFG` làm nặng hallucination chân trời

- **`D05` (Vietnam — worst DINO drop ở nhóm Road):** Ở `R5.2` (`road_max=0.55`), mặt đường quanh xe máy tái xuất hiện các vệt loang nâu/đỏ (`DINO 0.9774 → 0.9657`, `-0.0117`; `Road R/T 1.188 → 1.315`), trong khi ánh sáng cảnh vẫn là ban ngày giảm sáng.

![Highlight D05 — Loang bẩn mặt đường khi tăng Road Strength](highlights/highlight-D05.jpg)

- **`D10` (Ecuador — worst DINO drop ở nhóm CFG):** Tăng `CFG` từ `7.5 → 8.5 → 9.5` làm rõ nét thêm **hallucination đỉnh núi phủ tuyết giả** ngay dưới khung UI bên phải (`DINO 0.9686 → 0.9594 → 0.9555`, `-0.0130`), không cải thiện chất lượng cảnh đêm.

![Highlight D10 — Hallucination chân trời tăng khi nâng CFG](highlights/highlight-D10.jpg)

- **`D08` (Uruguay — minh họa gốc rễ vấn đề "ban ngày giảm sáng" & `S_L = 0`):** Tới `54.9%` diện tích ảnh (mặt tiền nhà cổ + toàn bộ mặt đường có vệt nắng gắt) thuộc vùng `L`. Trong `R5.0–R5.4`, `h_i` trên toàn bộ `54.9%` này chỉ là một lớp xanh nhạt phẳng `~0.94` của VAE (`|Final - T| = 1.18 RGB`), khiến bóng nắng ban ngày trên đường và tường nhà bất biến hoàn toàn dù tăng CFG tới `9.5`.

![Light-only D08 — 54.9% diện tích ảnh là vùng L phẳng do VAE](light-only/light-only-D08.jpg)

*(Các ảnh highlight còn lại: [`B03`](highlights/highlight-B03.jpg), [`D02`](highlights/highlight-D02.jpg), [`D04`](highlights/highlight-D04.jpg), [`D06`](highlights/highlight-D06.jpg), [`D08`](highlights/highlight-D08.jpg), cùng toàn bộ 20 bảng Light-only tại [`light-only/`](light-only/) và 20 board tại [`boards/`](boards/).)*

---

## 6. Chi phí tính toán và kiểm thử trên UIT

- **Kiểm thử tự động:** `149 passed, 0 failed` trên toàn bộ unit + integration test (`483156`), cùng `5 passed` cho bộ regression Round 5 sau bản vá kiểu `int`-CFG (`483169`), xác minh đủ 13 yêu cầu ở Mục 10 (R5.0 parity, isolation của CFG/Road, cache key chứa CFG & strength map, công thức Light-only, counterfactual `h_i=1` không chạy diffusion, Keep=0, UI byte identity, native `1536×662`, deterministic seed).
- **Tổng hợp tài nguyên UIT (`h200node01`, `--qos=mig1-18`, H200 MIG 18 GB):**
  - **Tổng số GPU task hợp lệ:** `10` (`483170_0`, `483157_1`, `483158_0/1`, `483159_0/1`, `483160_0/1`, `483161_0/1`), toàn bộ `COMPLETED 0:0` (+ `1` task lỗi sớm `483157_0` 31s đã xử lý).
  - **Số lượt diffusion mới:** **`67`** (`R5.0: 0`, `R5.1: 14`, `R5.2: 13`, `R5.3: 20`, `R5.4: 20`).
  - **Số lượt tái sử dụng cache proposal:** **`33`** (`R5.0: 20`, `R5.1: 6`, `R5.2: 7`, `R5.3: 0`, `R5.4: 0`) + **`20`** lượt `VAE_only` (0 bước U-Net).
  - **Peak VRAM:** **`5.95 GiB`** đồng đều trên mọi biến thể.
  - **Tổng thời gian cấp phát GPU:** **`2,375 s` = `0.6597 MIG-device-hours`** cho 10 task hợp lệ (**`2,406 s` = `0.6683 MIG-device-hours`** nếu tính cả 31s của `483157_0`). Chi tiết từng job nằm tại [`computational-cost.csv`](computational-cost.csv).

---

## 7. Khuyến nghị cấu hình và chính sách Light-only trước Core Integration

1. **Cấu hình khuyến nghị cho cả điều kiện B và D:** **Giữ nguyên baseline `R4.2` (`road_max = 0.35`, `CFG B = 7.0`, `CFG D = 7.5`, `depth_scale B = 0.90`, `D = 1.00`, `gain B = 0.68`, `D = 0.18`).** Không có bằng chứng định lượng hay trực quan nào cho thấy tăng `road_max` hay `CFG` giúp cải thiện chất lượng mưa hoặc cảnh đêm; ngược lại cả hai đều làm tăng rủi ro mất đặc trưng địa lý (`B04, B09, D05, D07, D10`).
2. **Đề xuất xử lý Light-only trước core integration (`P19–P22`):**
   - **Bằng chứng:** Với `S_L = 0`, Light-only hiện không còn truyền ánh sáng mới từ diffusion mà chỉ áp một lớp tối đều `-5.7%` (`~1.44 RGB`) do sai lệch tái tạo của SD1.5 VAE.
   - **Khuyến nghị thực tế:** **Không chặn core integration (`P19–P22`) để nghiên cứu thuật toán relighting mới** (vốn ngoài phạm vi Phase 5 và cần cơ chế khác như relighting chuyên biệt hoặc denoiser riêng cho `L`). Thay vào đó, người dùng có thể chọn một trong hai hướng sạch trước khi triển khai `P19–P22`:
     - **Hướng A (Parity-first — ít rủi ro nhất):** Giữ nguyên công thức `h_i` hiện tại trong core để bảo toàn parity bit-exact với `R4.2`, đồng thời **ghi nhận rõ giới hạn thực nghiệm** rằng dưới `S_L = 0`, `L` chủ yếu phản ánh `T` cộng độ lệch nhỏ của VAE (`~1.4 RGB`), tránh diễn giải quá mức trong báo cáo khoa học.
     - **Hướng B (Clean-baseline — loại bỏ nhiễu VAE):** Đặt `h_i ≡ 1.0` khi `S_L = 0` trong core (giúp vùng `L` nhận trực tiếp ảnh tham chiếu `T` sạch không bị tối lệch `-5.7%` bởi VAE và đơn giản hóa cầu nối `R–L`), và lưu ý rằng sự khác biệt so với `R4.2` chỉ là `1.44 RGB` trên `L` và `0.006 RGB` trên `R`.
   - Việc tạo hiệu ứng mưa ướt thực thụ trên mặt đường hoặc ánh sáng ban đêm/đèn đường đồng nhất trên toàn cảnh (bao gồm `L`) là **giới hạn kiến trúc của inpainting cục bộ với `S_L = 0`**, nên để ở **Future Work** thay vì tiếp tục đẩy `road_max` hoặc `CFG`.
