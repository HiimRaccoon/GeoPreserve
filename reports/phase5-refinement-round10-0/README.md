# GeoCERA — Phase 5 Generation Refinement Round 10.0
## Nghiên cứu khả thi phát hiện nguồn sáng SOLO & tương thích quyền địa lý (Condition D: D01–D10)

> **Trạng thái & Phạm vi:** Đây là **nghiên cứu khả thi và chẩn đoán độc lập** (*feasibility & diagnostic audit*) trong namespace experimental riêng (`src/geocera/experimental/round10_0.py`, `configs/round10_0_experimental.json`).
> - **Baseline chính thức giữ nguyên:** `R4.2` (`configs/r42.json`). Không thay đổi Hard Keep, K/L/R, core pipeline, `configs/base.json`, kiến trúc/spec/plan/tasks, hay bất kỳ artifact lịch sử Round 1–9.1 / Phase 6 nào.
> - **Không sinh ảnh ban đêm mới, không relighting, không triển khai Round 10.1 hay Soft Keep**, không chạy 48 ảnh mới, official pilot hay classifier.
> - **Số lượt inference mới của model lõi:** `0` lượt SD1.5, `0` lượt ControlNet Depth, `0` lượt GroundingDINO/SAM2, `0` lượt Depth Anything V2, `0` lượt DINOv3, `0` lượt StreetCLIP. Chỉ chạy **10 lượt inference tất định của SOLO SegFormer MiT-B5** trên ảnh gốc `Original X` (đã mask UI, trước exposure gain `0.18`).

---

## Tóm tắt điều hành (Executive Summary)

1. **Xác minh kỹ thuật SOLO hoàn tất, không dùng trọng số thay thế:** Đã tải và xác minh checkpoint chính thức do tác giả SOLO (WACV 2025, `arXiv:2407.20336`) công bố trên MEGA (`segformer_mit-b5_8xb1-160k_light-1024x1024-iter_128000.pth`, `1,001,546,677` bytes, SHA-256 `cf2b3dc2b490ac47d3dfdbe184e0bbeaef72827913dc05a1cb02d21b122a9b56`). Kiến trúc PyTorch tái hiện chính xác `MixVisionTransformer` (MiT-B5) + `SegformerHead` + `slide_inference` của `ktzevel/SOLO` nạp `state_dict` **980 tensor với `strict=True` (`0` missing keys, `0` unexpected keys)**, tiêu thụ tối đa **1.09 GB VRAM** trên `mig1-18` và tốn **6.39 giây GPU** cho cả 10 ảnh native `1536×662`.
2. **Phát hiện lệch cấu hình 13 vs 10 kênh trong checkpoint gốc SOLO:** Config `segformer_mit-b5_8xb1-160k_light-1024x1024.py` khai báo `decode_head.num_classes=13` (`conv_seg.weight` có shape `(13, 256, 1, 1)`), trong khi `LightDataset.METAINFO` chỉ có **10 lớp** (`pred_id 0..9`). Ba kênh không dùng `10, 11, 12` có bias rất âm (`-1.274, -1.272, -1.271`), và qua toàn bộ **10,168,320 pixel** của `D01–D10` có **`0` pixel** dự đoán kênh `>= 10` (`max_unused_prob <= 4.17e-6`).
3. **Phễu khả thi A → E cho thấy ranh giới cứng rõ rệt:**
   - **Mức A (Detected):** `183` instance (`87,306 px` = `0.859%` tổng diện tích ảnh) trên `9/10` slot (`D03 Bhutan` = `0`).
   - **Mức B (Spatially editable, ngoài K/UI):** `83` instance (`45.4%` instance, `63,960 px` = `73.3%` pixel nguồn sáng) trên `6/10` slot. **100% pixel khả chỉnh nằm trong `L` (`Light-only`); đúng `0` pixel nằm trong `R` (`Inpaint`) trên cả 10/10 slot (`f_R = 0.000`).**
   - **Mức C (Semantically compatible — `window_building` trong `{building, house, storefront} ∩ L`):** **`82` instance** (`44.8%` tổng instance, `63,946 px` = `73.2%` tổng pixel nguồn sáng) trên **`5/10` slot** (`D01 Macao`: 49, `D06 Guatemala`: 23, `D08 Uruguay`: 5, `D09 Guam`: 3, `D04 Montenegro`: 2). Tất cả các lớp nguồn sáng còn lại (`advertisement`, `rear_light`, `front_light`, `window_parked`, `street_light`, `clock_inferred`) đều **100.0% bị bảo vệ bởi Hard Keep `K`** (`0` pixel khả chỉnh).
   - **Mức D (R4.2-compatible illumination — `h_i ∈ [0.80, 1.20], S_L = 0, gain = 0.18`):** **`0 / 183` instance (`0.0%`)** *theo ngưỡng chẩn đoán `Y_target = 0.35`* (giá trị chẩn đoán cố định trước khi chạy, không phải ngưỡng vật lý duy nhất). Dù ngưỡng chẩn đoán đặt thấp hơn, về mặt toán học trần tối đa của R4.2 Light-only trên Condition D vẫn bị khóa tại `1.20 × 0.18 · X = 0.216 · X` (kể cả bề mặt trắng tuyệt đối `X=1.0` cũng chỉ đạt sRGB `128/255`), và về mặt thực đo trên 82 cửa sổ Mức C, R4.2 thực tế cho tỷ số `lum_r42 / lum_T` trung bình **`0.9509`** (trung vị `0.9462`, max `1.0000`) — tức **tối hơn `T` ~5%**, không hề tạo tương phản cửa sổ sáng trên tường tối.
   - **Mức E (Potential experimental candidate set, giữ nguyên Hard Keep — *chưa xác nhận ground-truth*):** `82` ứng viên (`66` ứng viên có `compat_px >= 16 px`, `46` ứng viên có `compat_px >= 64 px`) trên `5/10` slot. **Lưu ý hiệu đính:** Level E chỉ là **tập ứng viên experimental chưa được xác nhận bằng ground truth**, *không phải* tập nguồn sáng đã kiểm chứng — kiểm tra trực quan 1:1 phát hiện một cảnh báo chất lượng rất lớn ở `D06 Guatemala`, nơi 23 ứng viên (`14,885 px`) thực chất chủ yếu là **khoảng tối sau lan can ban công gỗ / ô gạch thông gió** chứ không phải cửa kính thật, và `D01 #30` (`44 px`) là khe rào sắt!
4. **Phát hiện quan trọng từ kiểm tra trực quan 1:1 (không thể thấy nếu chỉ nhìn số lượng thô):**
   - **38/38 (`100%`) phát hiện lớp `advertisement` (`5,863 px` trên 9/10 slot)** là **dương tính giả trên dải bản quyền `© 2021 Google | Terms of Use`** góc dưới phải (37/38, `5,839 px`) hoặc vòng tròn UI (1/38, `24 px`) — `0/38` là biển hiệu thật trong cảnh. Cộng thêm `D02 #1 street_light` (`130 px`) và `D06 #32 clock_inferred` (`857 px`) trên vòng tròn UI, tổng cộng **`40/183` phát hiện (`21.9%`) là false positive trên UI/copyright**, và **GeoCERA `K` đã chặn sạch `100%` (`40/40`)**.
   - **Nguyên nhân chính khiến `35/118` cửa sổ nhà (`11,743 px`) rơi vào `K` không phải do T1 mà do Stage 1 GeoCERA:** `27/35` rơi vào `unsegmented_unknown` (GroundingDINO+SAM2 bỏ sót tòa nhà nền ở `D05 Vietnam`, mặt tiền phải ở `D04 Montenegro`, tòa nhà xa ở `D01 Macao`) và `8/35` rơi vào nhãn ghép `unknown:building house` ở `D09 Guam`.
5. **Khuyến nghị tổng thể:** **DỪNG tại Round 10.0 để review.** Với `D01–D10`, không cần và **không được phép** mở rộng Soft Keep hay hạ cấp `K → L/R`. Nếu sau review quyết định thử **Round 10.1**, chỉ nên thử **một cơ chế phát sáng cục bộ experimental rất hẹp trong `L` cho `window_building ∩ {building, house, storefront} ∩ L`** (giữ tuyệt đối `Keep error = 0`, `UI byte-exact`), đi kèm bộ lọc chống false positive kiểu ban công `D06` / khe rào `D01`, đồng thời chấp nhận trước rằng lợi ích trực quan chỉ tác động tối đa **3–4/10 cảnh đô thị có cửa sổ thật rõ ràng (`D08, D09, D01` và rất nhỏ ở `D04`)**, không giúp các cảnh không có nhà (`D02, D03, D07, D10`) hay cảnh bị GeoCERA bỏ sót tòa nhà (`D05`).

---

## 1. Xác minh kỹ thuật SOLO & tính tương đương suy luận

### 1.1. Nguồn, giấy phép và định danh checkpoint

| Hạng mục | Giá trị đã xác minh |
| --- | --- |
| Paper & Code gốc | SOLO — *Sun Off, Lights On: Photorealistic Monocular Nighttime Simulation for Robust Semantic Perception* (WACV 2025, [arXiv:2407.20336](https://arxiv.org/abs/2407.20336)), repo [`ktzevel/SOLO`](https://github.com/ktzevel/SOLO) |
| Giấy phép (`light-source-segmentation/LICENSE`) | **Apache License 2.0** (fork từ OpenMMLab MMSegmentation 1.x; lưu ý repo gốc không có file `LICENSE` ở thư mục root; dữ liệu/checkpoint phục vụ mục đích nghiên cứu theo công bố của tác giả) |
| Config chính thức | `light-source-segmentation/configs/segformer/segformer_mit-b5_8xb1-160k_light-1024x1024.py` (kế thừa `segformer_mit-b0_8xb1-160k_light-1024x1024.py`, `_base_/models/segformer_mit-b0.py`, `_base_/datasets/light_1024x1024.py`) |
| Checkpoint công bố | `segformer_mit-b5_8xb1-160k_light-1024x1024-iter_128000.pth` (từ link MEGA trong `light-source-segmentation/README.md`) |
| Kích thước & SHA-256 | `1,001,546,677` bytes · `cf2b3dc2b490ac47d3dfdbe184e0bbeaef72827913dc05a1cb02d21b122a9b56` |
| Metadata nhúng trong checkpoint | `iter = 128000`, `seed = 149752423`, `experiment_name = segformer_mit-b5_8xb1-160k_light-1024x1024_20240125_145427`, `mmengine_version = 0.9.0...` |
| Tải trọng số PyTorch | `state_dict`: **980 tensor** (`948` backbone MiT-B5 + `32` decode_head SegformerHead), **`missing_keys = []`**, **`unexpected_keys = []`** (`strict=True`) |

### 1.2. Tiền xử lý, chế độ suy luận và căn chỉnh 1:1 native

- **Xử lý xung đột dependency:** Môi trường khóa của GeoCERA trên UIT dùng Python `3.12.16` + PyTorch `2.8.0+cu128` (không có `mmcv`/`mmseg`/`mmengine` vốn không có wheel sẵn cho PyTorch 2.8 / Python 3.12). Vì `MixVisionTransformer` và `SegformerHead` của SOLO hoàn toàn sử dụng toán tử PyTorch chuẩn (không có custom CUDA op của MMCV), chúng tôi triển khai tái hiện 1:1 kiến trúc và quy trình suy luận từ chính mã nguồn `ktzevel/SOLO` (`mit.py`, `embed.py`, `segformer_head.py`, `decode_head.py`, `encoder_decoder.py`, `data_preprocessor.py`, `base.py`) trong [`src/geocera/experimental/round10_0.py`](../../src/geocera/experimental/round10_0.py), kèm safe unpickler chỉ thay thế placeholder cho metadata `mmengine` khi đọc `torch.load`.
- **Thứ tự kênh màu & chuẩn hóa:** MMSeg đọc ảnh bằng OpenCV ở dạng BGR rồi `SegDataPreProcessor(bgr_to_rgb=True)` chuyển sang **RGB** trước khi chuẩn hóa với `mean = [123.675, 116.28, 103.53]`, `std = [58.395, 57.12, 57.375]`. GeoCERA đọc trực tiếp `Original X` (UI-masked, trước gain `0.18`) ở dạng RGB nên áp dụng trực tiếp `(RGB - mean) / std`.
- **Resize giữ tỷ lệ & Slide Inference:** Theo `test_pipeline` (`Resize(scale=(1920, 1080), keep_ratio=True)`), ảnh native `1536×662` (`W×H`) được scale theo hệ số `min(1920/1536, 1080/662) = 1.25` thành **`1920×828`** (sai số tỷ lệ khung hình tương đối chỉ `0.0604%` do làm tròn `827.5 → 828`, không kéo méo tỷ lệ). `slide_inference(crop_size=(1024, 1024), stride=(768, 768))` chia thành `1×3` cửa sổ chồng lấn (`y∈[0,828)`, `x∈[0,1024), [768,1792), [896,1920)`), tính trung bình logits vùng chồng lấn, rồi nội suy bilinear (`align_corners=False`) về đúng kích thước native **`662×1536`** trước khi lấy `softmax` và `argmax`.
- **Trích xuất instance (`semantic2instance.py`):** Script gốc `light-source-segmentation/tools/semantic2instance.py` gọi `scipy.ndimage.label(semantics)` (liên thông 4 hướng trên mọi pixel khác 0). Để mỗi instance có lớp nguồn sáng duy nhất phục vụ thống kê theo lớp, chúng tôi dùng liên thông 4 hướng **theo từng lớp foreground (`1..9`)** và đồng thời đối chiếu trực tiếp với `label(semantics != 0)`: trên toàn bộ 10 ảnh chỉ có **đúng 1 lần gộp khác lớp** (`D08 Uruguay`: `15` instance per-class vs `14` thành phần gộp ở cụm đèn/kính xe đỗ nhỏ, cả hai đều thuộc `K`).

### 1.3. Ánh xạ lớp chính thức được checkpoint hỗ trợ

Checkpoint `meta['dataset_meta']['classes']` xác nhận chính xác **10 lớp (`pred_id 0..9`)**, khớp với `light_ann_labels.csv` và `tools/infer.py` (`pred2new`):

| `pred_id` | `new_id` (`tools/infer.py`) | Tên lớp SOLO | Các `orig_id` gộp vào | Chính sách tương thích ngữ nghĩa GeoCERA (khóa trước khi chạy) |
| --- | --- | --- | --- | --- |
| `0` | `0` | `unlabeled` | `0 (unlabeled)`, `14 (windows_group)` | Nền (không phải nguồn sáng) |
| `1` | `1` | `window_building` | `1 (window_building)` | **Tương thích (Level C)** nếu `M_i_edit` giao `{building, house, storefront} ∩ L` |
| `2` | `2` | `window_parked` | `2 (window_parked)` | Không tương thích (gắn với phương tiện Hard Keep) |
| `3` | `3` | `window_transport` | `3 (window_transport)` | Không tương thích (gắn với phương tiện Hard Keep) |
| `4` | `4` | `traffic_light` | `4 (traffic_light)` | Không tương thích (T1 Hard Keep) |
| `5` | `5` | `street_light` | `5 (street_light_HT)`, `6 (street_light_LT)` | Không tương thích (cột đèn T1 Hard Keep; theo dõi riêng nếu tràn sang L/R) |
| `6` | `9` | `front_light` | `7 (parked_front)`, `9 (moving_front)` | Không tương thích (đèn xe Hard Keep) |
| `7` | `10` | `rear_light` | `8 (parked_rear)`, `10 (moving_rear)` | Không tương thích (đèn xe Hard Keep) |
| `8` | `11` | `advertisement` | `11 (advertisement)` | Không tương thích (biển quảng cáo / chữ viết T1 Hard Keep) |
| `9` | `13` | `clock_inferred` | `12 (clock)`, `13 (inferred)` | Mơ hồ / chưa xác minh parent, không tự động gán Level C |
| `10..12` | — | *(kênh logits không dùng)* | — | Bias `-1.27`; **0 pixel** trên cả 10 ảnh (`max_prob = 4.17e-6`) |

---

## 2. Kết quả định lượng toàn diện trên 10 slot B3 Condition D (`D01–D10`)

Toàn bộ kết quả định lượng dưới đây là **dữ liệu đo trực tiếp** từ [`per-slot.csv`](./per-slot.csv), [`per-class.csv`](./per-class.csv), [`per-instance.csv`](./per-instance.csv), [`permission-summary.csv`](./permission-summary.csv) và [`coverage-sensitivity.csv`](./coverage-sensitivity.csv). Mọi bất biến `f_K + f_L + f_R = 1` (sai số `< 1e-12`) và `UI ⊂ K` đều đạt **183/183 instance** và **10/10 slot**.

### 2.1. Phân bố nguồn sáng theo lớp SOLO

![Phân bố nguồn sáng SOLO theo lớp](./figures/fig1_light_distribution.png)

| Lớp SOLO (`pred_id → new_id`) | Số slot có | Instance A | Tỷ trọng A | Tổng px | Tỷ trọng px | `f_K` (px) | `f_L` (px) | `f_R` (px) | `f_UI` (px) | Level B | Level C | Level D | Conf TB | XAI `u` TB (số hợp lệ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `window_building` (`1→1`) | 6/10 | **118** | 64.5% | **77,494** | **88.8%** | 17.5% | **82.5%** | 0.0% | 0.0% | 83 | **82** | 0 | 0.690 | 0.250 (84) |
| `advertisement` (`8→11`) | 9/10 | 38 | 20.8% | 5,863 | 6.7% | **100.0%** | 0.0% | 0.0% | 0.4% | 0 | 0 | 0 | 0.679 | N/A (0) |
| `rear_light` (`7→10`) | 4/10 | 10 | 5.5% | 2,151 | 2.5% | **100.0%** | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0.691 | N/A (0) |
| `front_light` (`6→9`) | 2/10 | 9 | 4.9% | 242 | 0.3% | **100.0%** | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0.634 | N/A (0) |
| `window_parked` (`2→2`) | 2/10 | 5 | 2.7% | 348 | 0.4% | **100.0%** | 0.0% | 0.0% | 0.0% | 0 | 0 | 0 | 0.622 | N/A (0) |
| `street_light` (`5→5`) | 2/10 | 2 | 1.1% | 351 | 0.4% | **100.0%** | 0.0% | 0.0% | 37.0% | 0 | 0 | 0 | 0.659 | N/A (0) |
| `clock_inferred` (`9→13`) | 1/10 | 1 | 0.5% | 857 | 1.0% | **100.0%** | 0.0% | 0.0% | **100.0%** | 0 | 0 | 0 | 0.809 | N/A (0) |
| `window_transport` (`3→3`) | 0/10 | 0 | 0.0% | 0 | 0.0% | — | — | — | — | 0 | 0 | 0 | — | — |
| `traffic_light` (`4→4`) | 0/10 | 0 | 0.0% | 0 | 0.0% | — | — | — | — | 0 | 0 | 0 | — | — |
| **TỔNG (`ALL_LIGHT_SOURCES`)** | **9/10** | **183** | **100%** | **87,306** | **100%** | **26.7%** | **73.3%** | **0.0%** | **1.2%** | **83** | **82** | **0** | **0.683** | **0.250 (84)** |

> **Nhận xét cốt lõi:** Ngoài `window_building`, **100.0% mọi lớp nguồn sáng khác (`65/65` instance, `9,812/9,812 px`) đều nằm hoàn toàn trong Hard Keep `K`** (`0` pixel khả chỉnh, `0` trường hợp đèn đường tràn sang `R`/`L`).

### 2.2. Bảng tổng hợp theo từng slot (`D01–D10`)

![Phân hoạch K/L/R theo lớp và theo slot](./figures/fig2_klr_coverage_stacked.png)

| Slot | Quốc gia (Nhóm) | Ảnh `K / L / R` (%) | A | B | C | D | Full K / Part / Full Edit | Tổng px sáng (% ảnh) | `f_K` | `f_L` | `f_R` | `compat_px` | Lớp chính phát hiện |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `D01` | Macao (Tail) | 52.2 / 33.5 / 14.3 | 57 | 49 | **49** | 0 | 8 / 4 / 45 | 18,227 (1.79%) | 15.5% | **84.5%** | 0.0% | **15,395** | 54 `window_building`, 3 `adv`*(bar)* |
| `D02` | UAE (Medium) | 68.4 / 0.0 / 31.6 | 3 | 0 | 0 | 0 | 3 / 0 / 0 | 720 (0.07%) | **100.0%** | 0.0% | 0.0% | 0 | 1 `street_light`*(UI)*, 2 `adv`*(bar)* |
| `D03` | Bhutan (Tail) | 82.8 / 10.2 / 7.0 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 0 (0.00%) | — | — | — | 0 | *(không có)* |
| `D04` | Montenegro (Med) | 44.3 / 45.9 / 9.8 | 12 | 2 | **2** | 0 | 10 / 0 / 2 | 4,211 (0.41%) | 94.0% | 6.0% | 0.0% | 253 | 5 `window_bldg`, 1 `street_light`, 6 `adv`*(bar)* |
| `D05` | Vietnam (Tail) | 51.9 / 18.2 / 29.9 | 28 | 1 | **0** | 0 | 27 / 1 / 0 | 4,928 (0.48%) | 99.7% | 0.3% | 0.0% | 0 | 17 `window_bldg`, 7 xe, 4 `adv`*(bar)* |
| `D06` | Guatemala (Med) | 22.8 / 67.1 / 10.1 | 32 | 23 | **23*** | 0 | 9 / 0 / 23 | 16,792 (1.65%) | 11.4% | **88.6%** | 0.0% | 14,885* | 25 `window_bldg`*(ban công!)*, 1 `clock`*(UI)*, 5 `adv`*(bar)* |
| `D07` | Pakistan (Tail) | 60.5 / 0.0 / 39.5 | 5 | 0 | 0 | 0 | 5 / 0 / 0 | 250 (0.02%) | **100.0%** | 0.0% | 0.0% | 0 | 5 `adv`*(bar)* |
| `D08` | Uruguay (Med) | 24.3 / 54.9 / 20.8 | 15 | 5 | **5** | 0 | 10 / 0 / 5 | 21,295 (2.09%) | 5.2% | **94.8%** | 0.0% | **20,184** | 6 `window_bldg`, 4 xe, 5 `adv`*(bar+UI)* |
| `D09` | Guam (Tail) | 47.6 / 25.6 / 26.9 | 25 | 3 | **3** | 0 | 22 / 3 / 0 | 20,319 (2.00%) | 34.9% | **65.1%** | 0.0% | **13,229** | 11 `window_bldg`, 12 đèn xe, 2 `adv`*(bar)* |
| `D10` | Ecuador (Med) | 78.6 / 2.8 / 18.6 | 6 | 0 | 0 | 0 | 6 / 0 / 0 | 564 (0.06%) | **100.0%** | 0.0% | 0.0% | 0 | 6 `adv`*(bar)* |

*\*Cảnh báo kiểm tra 1:1: Ở `D06 Guatemala`, các vùng được SOLO gán `window_building` chủ yếu là khoảng tối sau lan can ban công gỗ, không phải cửa kính thật (xem Mục 4).*

### 2.3. Phân tách 5 mức khả thi (A–E) & Độ nhạy ngưỡng phủ chẩn đoán

![Phễu khả thi A-E và độ nhạy ngưỡng phủ](./figures/fig3_feasibility_funnel_and_sensitivity.png)

| Mức khả thi | Định nghĩa | Số slot (≥1) | Số instance | % của A (inst) | Diện tích khả dụng (px) | % của A (px) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **A — Detected** | Toàn bộ nguồn sáng SOLO (`pred_id ∈ 1..9`) | 9/10 | 183 | 100.0% | 87,306 | 100.0% |
| **B — Spatially editable** | Có pixel ngoài K/UI (`coverage_edit > 0`) | 6/10 | 83 | 45.4% | 63,960 | 73.3% |
| **C — Semantically compatible** | `window_building` nằm trong `{building, house, storefront} ∩ L` | 5/10 | 82 | 44.8% | 63,946 | 73.2% |
| **D — R4.2-compatible illumination** | Mức C đạt ngưỡng chẩn đoán `Y_target = 0.35` dưới `h ∈ [0.80, 1.20], gain=0.18` *(phụ thuộc ngưỡng chẩn đoán)* | **0/10** | **0** | **0.0%** | **0** | **0.0%** |
| **E — Potential experimental (ứng viên chưa xác nhận)** | Tập ứng viên Mức C cho thử nghiệm Light-only giữ Hard Keep *(chưa phải nguồn sáng đã kiểm chứng)* | 5/10 | 82 | 44.8% | 63,946 | 73.2% |
| *Chẩn đoán: `E (compat_px >= 16 px)`* | *Tập con chẩn đoán loại mảnh quá nhỏ* | 5/10 | 66 | 36.1% | 63,838 | 73.1% |
| *Chẩn đoán: `E (compat_px >= 64 px)`* | *Tập con chẩn đoán diện tích trung bình–lớn* | 5/10 | 46 | 25.1% | 63,088 | 72.3% |

**Độ nhạy chẩn đoán theo `coverage_edit` (chỉ mô tả phân bố, không chọn ngưỡng tối ưu trên 10 ảnh):**
- Trên toàn bộ `183` instance (`ALL`): `> 0.00`: 83 (45.4%) → `>= 0.25`: 81 (44.3%) → `>= 0.50`: 80 (43.7%) → `>= 0.75`: 79 (43.2%) → `>= 0.90`: 77 (42.1%) → `== 1.00`: 75 (41.0%).
- Riêng trên `118` `window_building` (Level C): `> 0.00`: 82 (69.5%, `63,946 px`) → `>= 0.25`: 81 (68.6%) → `>= 0.50`: 80 (67.8%) → `>= 0.75`: 79 (66.9%) → `>= 0.90`: 77 (65.3%, `59,552 px`) → `== 1.00`: 75 (63.6%, `50,631 px`).
- **Độ phân mảnh & khoảng cách tới biên `K`:** Trong 83 instance khả chỉnh, **75/83 hoàn toàn nguyên vẹn (`coverage_edit = 1.0`)**, chỉ **8/83 bị cắt một phần** (và chỉ **3/83** bị phân mảnh thành 2 thành phần rời sau khi giao mask: `D01 #30`, `D01 #33`, và `D05 #1` 14 px tràn sang cây). Với 82 instance Mức C, khoảng cách trung vị tới biên `K` là **`54.2 px`** (trung bình `80.2 px`, max `289.1 px`) — tức các cửa sổ Mức C nằm sâu trong mặt tiền `L`, không bị kẹp sát biên `K`.

### 2.4. Phân tích Semantic Parent, XAI `u` và nguyên nhân bị bảo vệ bởi `K`

- **Phân bố primary semantic parent của toàn bộ 183 instance:** `unsegmented_unknown` (`69`), `building` (`52`), `house` (`28`), `car` (`17`), `unknown:building house` (`8`), `unknown:text` (`6`), `ui_overlay` (`3`).
- **Trùng lắp với các nhóm bảo vệ (183 instance):**
  - T1 thô (`overlap_t1_raw > 0`): `6/183` (cả 6 là dải bản quyền `D10` bị gắn `unknown:text`).
  - T1 giãn nở (`overlap_t1_dilated > 0`): `9/183`.
  - Phương tiện (`car/bus/truck/motorcycle`): `17/183` (đèn/kính xe ở `D05, D08, D09` — 100% `K`).
  - UI mask (`f_UI > 0`): `3/183` (`D02 #1 street_light` 130px, `D06 #32 clock_inferred` 857px, `D08 #14 advertisement` 24px — 100% `K`).
  - Không được Stage 1 phân đoạn (`unsegmented_unknown >= 0.5`): **`69/183`** (chiếm **66/100** instance bị bảo vệ hoàn toàn!).
- **Vì sao `35/118` cửa sổ `window_building` (`11,743 px`) bị khóa hoàn toàn trong `K`?**
  - **27/35** rơi vào `unsegmented_unknown` (GroundingDINO+SAM2 không sinh mask `building/house` cho tòa nhà đó: 16 cửa sổ ở `D05 Vietnam`, 3 ở `D04 Montenegro` gồm hai cửa sổ lớn `#1/#2` 1,674 & 1,624 px, 5 ở `D01 Macao` gồm `#2` 1,633 px, 2 ở `D06 Guatemala`, 1 ở `D08 Uruguay`).
  - **8/35** (toàn bộ 8 ô nhà để xe nền ở `D09 Guam`) bị GroundingDINO gắn nhãn ghép **`unknown:building house`** (không nằm trong tập `EDITABLE = {building, house, storefront, ...}` nên mặc định vào `K`).
- **Phân bố XAI evidence `u` trên 82 instance Mức C:** `u` hợp lệ trên cả 82/82 instance: trung bình **`0.242`**, trung vị **`0.166`**, khoảng `[0.000, 0.744]` (không bị XAI đẩy lên `Keep` `u > 1.0`, nằm gọn trong vùng `Light-only`).

---

## 3. Phân tích giới hạn toán học & thực đo của Condition D (`gain = 0.18`) dưới R4.2 Light-only

![Heatmap Slot x Class và trần độ sáng Light-only Condition D](./figures/fig4_slot_class_heatmap.png)

Trong `configs/base.json` và `src/geocera/generation/composite.py`, Condition D dùng:
- Ảnh tham chiếu phơi sáng tuyến tính: $T_{\text{lin}} = \text{clip}(0.18 \cdot X_{\text{lin}}, 0, 1)$.
- Light-only hiện hành (`R4.2`): $S_L = 0$ (không denoise vùng $L$), và tỷ số chiếu sáng $h_i$ cho toàn bộ vùng chủ sở hữu $L_i$ (làm mượt Gaussian $\sigma = \max(3, 0.02 \times 662) = 13.24\text{ px}$) bị chặn cứng trong **`[0.80, 1.20]`**.

Hệ quả toán học trực tiếp:
1. **Trần độ sáng tuyến tính tuyệt đối:** Mọi pixel thuộc $L$ trong Condition D bị khóa dưới mức $F_{\text{lin}}^{\max} = 1.20 \times 0.18 \cdot X_{\text{lin}} = \mathbf{0.216 \cdot X_{\text{lin}}}$.

| Trường hợp bề mặt ban ngày | $X_{\text{lin}}$ (`sRGB/255`) | $T_{\text{lin}}$ (`sRGB/255`) | Trần R4.2 `1.20·T` (`sRGB/255`) | Tăng tối đa so với `T` | Hệ số cần để đạt phát sáng (`Y=0.35`, sRGB `160`) | Đạt được dưới R4.2? |
| --- | --- | --- | --- | ---: | ---: | :---: |
| Cửa sổ tối ban ngày | `0.05` (`63.2`) | `0.0090` (`23.8`) | `0.0108` (`26.8`) | `+3.0` mức xám | `38.9× T` | **Không** |
| Cửa sổ trung bình | `0.15` (`108.0`) | `0.0270` (`45.7`) | `0.0324` (`50.4`) | `+4.7` mức xám | `13.0× T` | **Không** |
| Cửa sổ phản chiếu sáng | `0.40` (`169.6`) | `0.0720` (`75.9`) | `0.0864` (`83.0`) | `+7.1` mức xám | `4.9× T` | **Không** |
| Bề mặt trắng tuyệt đối | `1.00` (`255.0`) | `0.1800` (`117.7`) | `0.2160` (`128.0`) | `+10.4` mức xám | `1.94× T` | **Không** |

2. **Bằng chứng thực đo trên 82 cửa sổ Mức C (từ `per-instance.csv`):**
   - Độ sáng tuyến tính gốc `lum_x_mean`: trung vị **`0.0579`** (trung bình `0.1021`, max `0.4735`).
   - Độ sáng `Exposure T` (`gain = 0.18`): trung vị **`0.0104`** (trung bình `0.0184`, max `0.0853`).
   - **Độ sáng thực tế của `R4.2 Final`:** trung vị **`0.0099`** (trung bình `0.0175`, max `0.0829`) → tỷ số thực đo **`lum_r42 / lum_T` = trung bình `0.9509`**, trung vị **`0.9462`**, khoảng `[0.9010, 1.0000]`!
   - **Kết luận kép:** (i) Vì $S_L = 0$ (khớp hoàn toàn phát hiện H3 của Round 5), R4.2 thực tế còn làm cửa sổ **tối hơn `T` ~5%** thay vì làm sáng; (ii) ngay cả nếu nâng $h_i$ lên trần `1.20` thì (a) biên độ tối đa chỉ tăng 3–7 mức xám sRGB và (b) tỷ số `h_i` áp đồng loạt cho cả mặt tiền `building` ($\sigma=13.24$ px) nên **không thể tạo tương phản cửa sổ sáng trên tường tối**. Do đó **Mức D = `0 / 183` instance là giới hạn cấu trúc, không phải lỗi ngẫu nhiên**.

---

## 4. Kiểm tra trực quan đầy đủ 10/10 slot & Crop 1:1 Native

> **Tuyên bố phương pháp luận (bắt buộc):** Đánh giá trực quan dưới đây là **`agent_qualitative_review_not_human_eval`** — kiểm tra trực tiếp 10/10 board 12 panel (`boards/D01.jpg..D10.jpg`) và 10/10 bảng crop native 1:1 (`highlights/D01_highlight.jpg..D10_highlight.jpg`). Đây **không phải** ground truth có gán nhãn độc lập hay đánh giá người thật; tuyệt đối không suy diễn thành precision/recall định lượng. Xem đầy đủ chi tiết từng slot tại [`visual-review.csv`](./visual-review.csv) và gallery tương tác [`index.html`](./index.html).

### 4.1. Các ca minh họa tiêu biểu (nhúng trực tiếp trên GitHub)

#### Ca tốt nhất — `D08` (Uruguay): 5 cửa sổ mặt tiền cổ điển sạch 100% trong `L` (`20,184 px`)
![D08 Uruguay 12-panel board](./boards/D08.jpg)
![D08 Uruguay 1:1 native crops](./highlights/D08_highlight.jpg)

#### Ca kính thương mại lớn — `D09` (Guam): `#1` (`9,116 px`, 97.4% L) & `#2` (`5,155 px`, 82.5% L), xe & nhà để xe nền giữ sạch trong `K`
![D09 Guam 1:1 native crops](./highlights/D09_highlight.jpg)

#### Ca đô thị dày đặc — `D01` (Macao): 49 cửa sổ cao tầng trong `L`, xen lỗi nhỏ ở khe rào `#30` (`44 px`) và tòa nhà xa `#2` chưa được GeoCERA phân đoạn
![D01 Macao 1:1 native crops](./highlights/D01_highlight.jpg)

#### Cảnh báo failure mode ngữ nghĩa — `D06` (Guatemala): SOLO nhận nhầm khoảng tối sau lan can ban công gỗ thành `window_building` (23 instance, `14,885 px`) + nhầm nút UI tròn thành `clock_inferred` (`857 px`)
![D06 Guatemala 12-panel board](./boards/D06.jpg)
![D06 Guatemala 1:1 native crops](./highlights/D06_highlight.jpg)

#### Ca bị GeoCERA bỏ sót mặt tiền — `D04` (Montenegro) & `D05` (Vietnam): SOLO tìm đúng cửa sổ & đèn đường nhưng rơi vào `unsegmented_unknown (K)`
![D04 Montenegro 1:1 native crops](./highlights/D04_highlight.jpg)
![D05 Vietnam 1:1 native crops](./highlights/D05_highlight.jpg)

#### Ca false positive trên dải bản quyền `© 2021 Google | Terms of Use` & UI — `D02` (UAE) & `D10` (Ecuador): 100% bị GeoCERA `K` chặn sạch
![D02 UAE 1:1 native crops](./highlights/D02_highlight.jpg)
![D10 Ecuador 1:1 native crops](./highlights/D10_highlight.jpg)

### 4.2. Tổng hợp 7 Failure Modes quan sát được trên `D01–D10`

| Failure mode kiểm tra | Mức độ quan sát (`agent_qualitative_review`) | Bằng chứng cụ thể trên `D01–D10` |
| --- | --- | --- |
| 1. Nhầm cửa sổ với tường/trời/phản chiếu/ban công | **Nghiêm trọng tại `D06`**, nhẹ tại `D01`, `D05`, `D09` | **`D06 Guatemala`**: 23 instance (`14,885 px`) là khoảng tối sau lan can ban công gỗ & ô gạch; **`D01 #30`**: khe tối cổng rào sắt; **`D09 #3..#10`**: ô hở bãi đỗ xe (nhưng đã ở `K`). |
| 2. Nhầm biển báo, chữ viết, UI thành nguồn sáng | **Có hệ thống trên `9/10` slot (40/183 instance = 21.9%)** | **37/38** `advertisement` (`5,839 px`) nằm đúng trên dải chữ `© 2021 Google \| Terms of Use` góc dưới phải; **3 instance** (`D02 #1 street_light` 130px, `D06 #32 clock_inferred` 857px, `D08 #14 advertisement` 24px) nằm trên vòng tròn UI xám. **100% bị `K` chặn**. |
| 3. Nhầm vật thể sáng màu thành đèn | Rất thấp | Không ghi nhận vụ nhầm tường trắng / bầu trời sáng thành đèn đường rõ rệt trên 10 ảnh. |
| 4. Bỏ sót đèn đường hoặc cửa sổ nhỏ | **Trung bình–cao ở cảnh ngoài miền châu Âu** | `D05 Vietnam`: bỏ sót nhiều đèn xe máy tiền cảnh và cửa hiệu; `D01 Macao`: cắt thiếu một số ô trong dải cửa sổ dài; `D08`: bỏ sót cửa sổ rất nhỏ ở xa. |
| 5. Instance bị chia nhỏ hoặc gộp sai | Trung bình | `D06` bị thanh lan can gỗ cắt thành nhiều dải dọc; `D01` cửa sổ dải ngang bị chia từng mảnh; `D08` có 1 cụm nhỏ gộp khác lớp nếu chạy script gốc `semantic2instance.py`. |
| 6. Mask lệch khỏi vật thể gốc | Rất thấp (căn chỉnh 1:1 rất sắc) | Trên cửa sổ thật (`D08 #1/#2`, `D09 #1/#2`, `D04 #1/#2/#6`, `D01 #1/#3`), biên mask khớp 1:1 sắc nét, kể cả tránh khung đố cửa ở `D08 #1`. |
| 7. Nguồn sáng bị `K` cắt mất phần lớn diện tích | **Cao theo ngữ cảnh (`D04, D05`), rất thấp ở cửa sổ đã phân đoạn (`D01, D08, D09`)** | `D05` mất 17/17 cửa sổ và `D04` mất 2 cửa sổ lớn + 1 đèn đường do GeoCERA Stage 1 bỏ sót tòa nhà (`unsegmented_unknown`); ngược lại ở `D01, D08, D09` cửa sổ thuộc mặt tiền đã phân đoạn giữ nguyên vẹn `82.5%–100%` diện tích. |

---

## 5. Trả lời trực tiếp 10 câu hỏi nghiên cứu (Q1–Q10)

- **Q1. SOLO checkpoint chính thức có hoạt động ổn định trên ảnh Street View đa quốc gia của GeoCERA không?**
  Có thể chạy ổn định, tất định và rất nhanh (`0.54–0.56s/ảnh`, `1.09 GB VRAM` trên `mig1-18`, `0` missing/unexpected keys, `0` pixel kênh logits thừa), nhưng **chịu domain shift rõ rệt** khi chuyển từ ACDC (đô thị châu Âu) sang Street View toàn cầu: bắn false positive có hệ thống vào dải chữ `© 2021 Google | Terms of Use` (`37/38` `advertisement`) và vòng tròn UI xám (`3` instance), nhầm ban công gỗ có bóng râm ở Guatemala (`D06`) thành `window_building`, và bỏ sót nhiều đèn xe máy ở Việt Nam (`D05`).
- **Q2. Những lớp nguồn sáng nào thực sự xuất hiện trên `D01–D10`?**
  Chỉ `7/9` lớp foreground xuất hiện: `window_building` (`118` inst, `77,494 px` = `88.8%`), `advertisement` (`38` inst — nhưng **100% là UI/copyright FP**, `0` biển thật), `rear_light` (`10`), `front_light` (`9`), `window_parked` (`5`), `street_light` (`2` — 1 đèn thật ở `D04`, 1 UI FP ở `D02`), `clock_inferred` (`1` — UI FP ở `D06`). Hai lớp `window_transport` và `traffic_light` có `0` phát hiện.
- **Q3. Bao nhiêu % nguồn sáng (số instance và diện tích pixel) nằm trong K, L, R và UI?**
  - **Theo diện tích pixel (`87,306 px`):** `K = 26.74%` (`23,346 px`, gồm `UI = 1.16% = 1,011 px`), **`L = 73.26%` (`63,960 px`)**, **`R = 0.00%` (`0 px`)**.
  - **Theo số instance (`183`):** `100` fully protected (`54.6%`), `8` partially editable (`4.4%`), `75` fully editable (`41.0%`). Lưu ý: nếu loại 40 FP trên UI/copyright, còn `143` instance trong cảnh thật (`83` có phần trong `L`, `60` hoàn toàn trong `K`).
- **Q4. Cửa sổ tòa nhà (`window_building`) có thực sự nằm trong `L` đủ nhiều để khai thác mà không đụng Hard Keep không?**
  **Có ở mức định lượng (`82/118 = 69.5%` instance, `63,946/77,494 = 82.5%` pixel trên `5/10` slot, trung vị cách biên `K` tới `54.2 px`), nhưng phân bố rất lệch và giảm còn `3–4/10` slot chất lượng thật sau kiểm tra trực quan 1:1:** `D08 Uruguay` (`20,184 px`), `D01 Macao` (`15,395 px`), `D09 Guam` (`13,229 px`) là 3 ca cửa sổ kính thật rất tốt; `D04 Montenegro` chỉ còn 2 cửa sổ rất nhỏ (`253 px`); còn `D06 Guatemala` (`14,885 px`) thực chất là ban công gỗ bị SOLO nhận nhầm.
- **Q5. Các nguồn sáng gắn với T1, xe cộ và biển hiệu (đèn đường, đèn giao thông, đèn xe, quảng cáo) có bị Hard Keep khóa hoàn toàn không?**
  **Có — bị khóa tuyệt đối 100.0%.** Mọi phát hiện thuộc `advertisement` (`38/38`), `rear_light` (`10/10`), `front_light` (`9/9`), `window_parked` (`5/5`), `street_light` (`2/2`), `clock_inferred` (`1/1`) đều có `coverage_edit = 0.000` (`f_K = 1.000`). Không có bất kỳ đèn đường hay đèn xe nào tràn sang `L` hay `R`.
- **Q6. Vì sao một số cửa sổ tòa nhà thật vẫn rơi vào `K`? Do XAI hay do Stage 1?**
  Chủ yếu do **Stage 1 segmentation của GeoCERA** chứ không phải do XAI `u > 1.0`: `27/35` cửa sổ bị khóa rơi vào `unsegmented_unknown` (tòa nhà chưa có mask `building/house`, điển hình là toàn bộ `D05 Vietnam` và mặt tiền phải `D04 Montenegro`), và `8/35` rơi vào nhãn ghép `unknown:building house` ở `D09 Guam`.
- **Q7. Dưới R4.2 Light-only hiện hành (`h_i ∈ [0.80, 1.20], S_L = 0, gain = 0.18`), có thể làm cửa sổ phát sáng tự nhiên không?**
  **Không (`Level D = 0 / 183`).** Cả lý thuyết (`max = 0.216 · X`, chỉ tăng `+3` đến `+7` mức xám sRGB trên cửa sổ) lẫn thực đo trên 82 cửa sổ Mức C (`lum_r42 / lum_T = 0.951`) đều chứng minh cơ chế Light-only hiện hành không thể làm cửa sổ phát sáng.
- **Q8. Có lý do nào để đề xuất Soft Keep hay hạ cấp `K → L/R` không?**
  **Tuyệt đối KHÔNG.** Hard Keep `K` vừa bảo vệ đặc trưng địa lý cốt lõi (xe cộ, biển hiệu, cột đèn, kết cấu công trình), vừa **vô tình đóng vai trò lá chắn 100%** chặn toàn bộ 40 false positive của SOLO trên dải bản quyền Google và vòng tròn UI! Mở Soft Keep sẽ phá vỡ cam kết bảo toàn địa lý của GeoCERA và làm rò rỉ false positive vào ảnh sinh.
- **Q9. Có nên tiến tới Round 10.1 (experimental localized window emission trong `L`) hay dừng tinh chỉnh Condition D và giữ nguyên R4.2?**
  Đây là **quyết định đánh đổi cần người dùng phê duyệt**, với hai lựa chọn rạch ròi:
  - **Phương án 1 (Khuyến nghị bảo thủ — Giữ `R4.2` cho Condition D, đóng nhánh tinh chỉnh thủ công Night):** Vì `5/10` cảnh Condition D không có cửa sổ Mức C (`D02, D03, D05, D07, D10`) và `1/10` bị false positive ban công (`D06`), nên một module phát sáng cửa sổ chỉ cải thiện trực quan cho **3–4/10** cảnh (`D08, D09, D01`, rất nhẹ ở `D04`), trong khi kéo thêm phụ thuộc mô hình SOLO (~1 GB checkpoint) và rủi ro tạo cửa sổ giả trên ban công kiểu `D06`.
  - **Phương án 2 (Nếu muốn thử nghiệm nghiên cứu sâu hơn — Round 10.1 hẹp, giữ Hard Keep 100%):** Chỉ thử *localized warm emission* trong `window_building ∩ {building, house, storefront} ∩ L` với kiểm soát chặt (ngưỡng diện tích + độ tin cậy + giảm tác động khi mask bị cắt dọc kiểu ban công + giữ nguyên `Keep error = 0` và `UI byte-exact`) trên đúng 10 slot `D01–D10`, so sánh paired với `R4.2` trước khi cân nhắc bất kỳ quyết định nào.
- **Q10. Khác biệt rạch ròi giữa dữ liệu đo, quan sát trực quan, giả thuyết và đề xuất?**
  - **Dữ liệu đo (định lượng, tái lập 100%):** Mọi con số trong Mục 1–3 và 5 file CSV (`183` A, `83` B, `82` C, `0` D, `f_R = 0.000`, `lum_r42/lum_T = 0.9509`, `37/38` `advertisement` trong `y0>=640, x0>=1200`, `0` pixel kênh `10..12`, `6.39s` GPU, `1.09 GB` VRAM).
  - **Quan sát trực quan (`agent_qualitative_review_not_human_eval`):** Xác nhận bản chất ban công gỗ ở `D06`, khe rào ở `D01 #30`, chất lượng sắc nét của cửa sổ `D08`/`D09`/`D01`, và bỏ sót đèn xe máy ở `D05` — không thay thế đánh giá người thật hay ground-truth IoU/F1.
  - **Giả thuyết:** (i) Rằng việc thêm bộ lọc hình thái/bề mặt có thể tách ban công gỗ (`D06`) khỏi cửa kính thật; (ii) rằng phát sáng cục bộ trên 3–4/10 cảnh đô thị sẽ cải thiện cảm nhận ban đêm mà không làm giảm DINOv3/Depth.
  - **Đề xuất:** Giữ `R4.2` làm baseline chính thức; dừng ở Round 10.0 để người dùng chọn giữa Phương án 1 (đóng tinh chỉnh Night) hoặc Phương án 2 (mở Round 10.1 hẹp, giữ Hard Keep tuyệt đối).

---

## 6. Kiểm toán chi phí GPU, Cache và Khả năng tái lập

- **Cache reuse:** `10/10` ảnh gốc `Original X`, `Exposure T`, `R4.2 Final` (khớp bit-exact `parity-per-slot.csv`), Stage 1 segmentation, Stage 2 evidence/XAI, và Depth Anything V2 được tái sử dụng đọc-only. Cache SOLO riêng (`logits_f16`, `pred_id`, `new_id`, `pred_conf`, `fg_prob`, `instance_map`, metadata SHA-256) lưu cô lập tại `/tmp/geocera-r10-659443856/cache/` trên `h200node01` (không commit checkpoint hay raw logits lên GitHub).
- **Tổng chi phí Slurm (bao gồm cả 4 job lỗi khi dò pickle/script):** `10` job trên `h200node01` (`mig1-18`), tổng wall time **`637 giây`** (**`0.1769` MIG-device-hours**). Trong đó riêng job chạy chính thức `518467` hết `129 giây` wall time (`0.0358` MIG-h), và **thuần túy SOLO GPU inference cho 10 ảnh native `1536×662` chỉ tốn `6.39 giây` (`0.0018` MIG-h, peak VRAM `1.09 GB`)**. Xem đầy đủ tại [`gpu-accounting.csv`](./gpu-accounting.csv) và [`reproducibility.json`](./reproducibility.json).
- **Tệp dữ liệu & công cụ liên kết:**
  - Gallery tương tác (overlay toggle + 1:1 zoom): [`index.html`](./index.html)
  - Bảng dữ liệu: [`per-slot.csv`](./per-slot.csv), [`per-class.csv`](./per-class.csv), [`per-instance.csv`](./per-instance.csv), [`permission-summary.csv`](./permission-summary.csv), [`coverage-sensitivity.csv`](./coverage-sensitivity.csv), [`visual-review.csv`](./visual-review.csv), [`gpu-accounting.csv`](./gpu-accounting.csv)
  - Giao thức & tái lập: [`protocol-manifest.json`](./protocol-manifest.json), [`smoke-summary.json`](./smoke-summary.json), [`reproducibility.json`](./reproducibility.json)
  - Đủ 10 board 12 panel: [`D01`](./boards/D01.jpg), [`D02`](./boards/D02.jpg), [`D03`](./boards/D03.jpg), [`D04`](./boards/D04.jpg), [`D05`](./boards/D05.jpg), [`D06`](./boards/D06.jpg), [`D07`](./boards/D07.jpg), [`D08`](./boards/D08.jpg), [`D09`](./boards/D09.jpg), [`D10`](./boards/D10.jpg)
  - Đủ 10 bảng crop 1:1 native: [`D01`](./highlights/D01_highlight.jpg), [`D02`](./highlights/D02_highlight.jpg), [`D03`](./highlights/D03_highlight.jpg), [`D04`](./highlights/D04_highlight.jpg), [`D05`](./highlights/D05_highlight.jpg), [`D06`](./highlights/D06_highlight.jpg), [`D07`](./highlights/D07_highlight.jpg), [`D08`](./highlights/D08_highlight.jpg), [`D09`](./highlights/D09_highlight.jpg), [`D10`](./highlights/D10_highlight.jpg)
