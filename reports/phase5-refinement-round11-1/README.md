# GeoCERA — Phase 5 Generation Refinement Round 11.1
## Stage 1 Segmentation Coverage, Failure Attribution & Counterfactual Recoverability Audit

> [!IMPORTANT]
> **Audit chỉ đọc thuần CPU (`0.0000 GPU-hours`), không chạy bất kỳ inference model mới nào.**
> Toàn bộ 40 slot B3 đã khóa (`A01–D10`) được tái tạo bit-exact `40/40` so với Round 11.0 (`K/L/R` và `K_hard_unsegmented`) trực tiếp từ cache Stage 0–2 đã khóa trên UIT.
> Round 11.1 **không sửa** core pipeline, `configs/base.json`, `configs/r42.json`, Hard Keep, `K/L/R`, Architecture/Specs/Plan/Tasks hay artifact lịch sử, và **không đụng** thay đổi local / Slurm job Phase 6.
>
> **Cảnh báo phương pháp học bắt buộc:**
> 1. **E3 (`480` điểm phân tầng / `40` slot)** là **gán nhãn trực quan có kiểm soát bởi agent** (`agent_qualitative_visual_annotation_not_human_ground_truth`) từ ảnh native 1:1 — **không phải human ground truth**; tuyệt đối không diễn giải thành `mIoU`, `precision` hay `recall` chuẩn hóa.
> 2. **E6 (`S0–S5`)** chỉ ước lượng diện tích **`potentially_editable_pending_stage2_xai`** (tiềm năng trước Stage 2 XAI). Tuyệt đối không giả định pixel khôi phục sẽ có `u = 0` hay được duyệt vào `L/R` sau bước kiểm tra bằng chứng địa lý.

---

## 0. Tóm tắt điều hành — Trả lời trực tiếp 10 câu hỏi khoa học (`Q1–Q10`)

| Câu hỏi | Kết luận định lượng & trực quan trực tiếp (40 slot B3, mẫu số `A_nonUI = H×W - \|UI\|`) |
| :--- | :--- |
| **Q1. `33.84%` Non-UI unsegmented thực chất chứa những gì?** | Theo kiểm định E3 (`480` điểm phân tầng, ước lượng Horvitz–Thompson, 10.000 cluster bootstrap theo nguồn): **`17.28%` Non-UI** (`51.1%` của unsegmented, CI 95% `[11.84%, 23.51%]`) là **vật thể editable có sẵn trong taxonomy GeoCERA bị Stage 1 bỏ sót** (`tree_vegetation` `7.54%`, `building_house_storefront` `4.70%`, `sidewalk_pavement` `2.94%`, `road_asphalt` `1.06%`, `sky_cloud` `1.05%`). **`5.62%` Non-UI** (`16.6%`) là ngoại cảnh ngoài taxonomy (`wall_fence` `3.21%`, `grass_field` `2.41%`). **`10.94%` Non-UI** (`32.3%`) **phải giữ nguyên `K`** gồm `K_semantic` (`mountain_rock_soil` `5.32%`, `water` `0.14%`) và `K_absolute` (`other_ambiguous` `2.65%` gồm di tích Sphinx/mộ cổ/cầu vượt/privacy blur/UI GUESS chưa che, `indoor_surface` `1.84%` trên `B03`/`D02`, `vehicle_person` `0.63%`, `sign_text_marking_geo` `0.37%`). |
| **Q2. Điểm nghẽn lớn nhất nằm ở GroundingDINO, SAM2, taxonomy hay chính sách bảo vệ?** | **GroundingDINO recall là điểm nghẽn số 1**, kết hợp với lỗi ghép nhãn compound và cơ chế trim `T1`. Trong `33.84%` unsegmented: **`15.21%` Non-UI** nằm hoàn toàn ngoài mọi box `T1/T2/T3` (`14.72%` chỉ nằm trong box chẩn đoán `scene`, `0.49%` ngoài tất cả box), **`16.11%` Non-UI** nằm trong box editable nhưng ngoài mask SAM2 (phần lớn do bounding box trục-chữ-nhật của road/tree/sky quét rộng sang vùng vật thể khác bị detector bỏ sót, cộng thêm một phần biên co hẹp của SAM2), **`2.38%`** trong box non-editable, và chỉ **`0.13%`** là lỗ thủng nội bộ của mask editable. Đáng chú ý, trên toàn 40 ảnh GroundingDINO chỉ bắt được `5` box `building`, `3` box `sidewalk` và `0` box `storefront`, `shop sign`, `traffic sign`, `license plate`, `bollard`. |
| **Q3. Có bao nhiêu diện tích khôi phục *đã xác minh* bằng sửa rule/taxonomy/hole mà không đổi backbone?** | **Chỉ `+1.78%` Non-UI** (CI `[0.27%, 3.91%]`, zero double-counting): `S1` (đồng nghĩa) = **`+0.00%`** (`unknown:text -> written text` vẫn là T1 Keep), `S2` (giải nhãn compound tương thích `unknown:building house` và `unknown:tree vegetation` → `LIGHT`) = **`+1.72%`** (`654,692 px` tập trung ở 6 slot, nổi bật `B02 +27.88%`, `C03 +26.69%`), và `S3` (lỗ SAM2 miss đã xác minh an toàn) = **`+0.06%`** (`24,660 px`). Tóm lại, sửa rule/hole thuần túy chỉ giải quyết **5.3%** bài toán diện tích unsegmented (`1.78% / 33.84%`), dù rất có ích cho thẩm mỹ biên và các ca cực đoan `B02`/`C03`. |
| **Q4. Tiềm năng khôi phục tổng thể (`S5`) đạt bao nhiêu và có vượt xa Soft Keep không?** | **`S5` Conservative** (`S1 ∪ S2 ∪ S3 ∪ S4_cons`, zero double-counting, chỉ dùng đúng taxonomy hiện hành) bổ sung **`+19.02%` Non-UI** (CI `[13.34%, 25.47%]`: `L = +14.59%`, `R = +4.43%`), nâng diện tích tiềm năng từ **`44.17% → 63.19%` Non-UI** (CI `[56.84%, 69.39%]`) — **gấp `4.3×` toàn bộ ứng viên Soft Keep (`K_xai_candidate = 4.44%`)** ở Round 11.0! Riêng Condition B (Light Rain) tăng vọt từ `37.47% → 70.22%` (`+32.75%`). Mức trần lạc quan `S5_opt` (+`wall_fence`/`grass_field`) đạt **`+24.63% → 68.81%`**, nhưng **tối thiểu `31.19%` Non-UI** vẫn là sàn bảo vệ/không thể khôi phục. Mọi pixel khôi phục đều ở trạng thái **`potentially_editable_pending_stage2_xai`**. |
| **Q5. Nguyên nhân thật sự của hiện tượng "polka-dot" & phân mảnh mặt đường ở Round 9/9.1 là gì?** | Xác minh trực tiếp ở mã nguồn `filter_road_marking()` (`src/geocera/models/segmentation.py`) và ảnh native 1:1 (`B02`, `B09`, `C03`): `73` detection vạch kẻ đường được trim (`11.16M px → 556k px`, giữ `4.99%`) bằng ngưỡng độ sáng cục bộ (`bright - bg >= 18 & (white \| yellow)`), vô tình giữ lại hàng trăm đốm sỏi/ánh nắng lốm đốm trên mặt đường (`road marking` median **`348.5` CC**, max **`4,516` CC**, largest-CC ratio **`0.16`**; `unknown:road` median **`150.0` CC**). Sau đó `t1_dilation` bán kính `r_geo = 3 px` phóng to mỗi đốm thành các đảo tròn `T1` ăn mất **`701,216 px`** (`13.2%` toàn bộ diện tích `road`!) — tạo trực tiếp hiệu ứng polka-dot. |
| **Q6. Lỗ thủng nội bộ của SAM2 (`E4`) có an toàn để vá tự động bằng morphology không?** | **KHÔNG được vá mù quáng.** Trong `1,600` lỗ nội bộ của các mask editable: `1,060` lỗ là `hole_suspected_sam2_miss` nhưng tổng diện tích cực nhỏ (`25,970 px` ≈ `0.06%` Non-UI), trong khi **`260` lỗ (`651,982 px`, chiếm `92.9%` tổng diện tích lỗ)** thực chất là vật thể bảo vệ (`T1/UI/Vehicle`), và kiểm tra 1:1 trên **`D01` (Macao)** cho thấy một lỗ `hole_uncertain` màu vàng chính là **biển hiệu cửa hàng tiếng Trung bị GroundingDINO bỏ sót** mà SAM2 lại tự khoét tránh! Do đó chỉ được đóng lỗ siêu nhỏ (`<= 2,500 px`) không chạm `T1/UI/Vehicle`, tuyệt đối không dùng `binary_fill_holes` hay closing bán kính lớn mù quáng. |
| **Q7. Phát hiện lỗi nghiêm trọng nào ở Stage 1 ảnh hưởng trực tiếp tới các Round trước?** | Ba lỗi cơ chế được chứng minh bằng dữ liệu cache: **(i)** `6` detection `T1 unknown:road` trên `5` slot (`292,838 px`) **không hề được trim** vì `filter_road_marking()` yêu cầu chồng lấn `>= 50%` với `T2:road`, nên khi `T2:road` bị miss (`D01` Macao `167,877 px`, `A03` Greenland `54,243 px`, `C08` Egypt `34,308 px`, `A10`) hoặc lệch diện tích (`D09` Guam `34,945 px`), **cả mặt đường bị khóa cứng thành `T1 Hard Keep`**! **(ii)** **`50.98%`** toàn bộ shadow-edge proxy Round 11.0 rơi vào `K_hard_unsegmented` (gấp `9.2×` `K_xai_candidate = 5.51%`). **(iii)** Thanh `GUESS` mờ và dòng bản quyền `© 2021 Google` góc dưới phải nằm ngoài hộp UI mask hiện hành, xuất hiện thành unsegmented trên nhiều slot (`A02`, `A10`, `B03`, `B04`, `C01`, `C06`, `C07`, `D04`, `D05`, `D07`, `D08`, `D09`). |
| **Q8. Tại sao `normal_cos_sim` của Round 11.0 bị suy biến gần `1.0` trên toàn bộ `38/38` bề mặt hữu hạn?** | Đã chứng minh toán học và thực nghiệm (`E7`, `e7-normal-cos-audit.csv`): `depth_norm ∈ [0, 1]` tính trên lưới pixel `1536×662` có độ lớn gradient trung vị **`\|∇depth_norm\| = 0.000835`** (`p95 = 0.003894 ≪ 1.0`). Khi lắp trực tiếp vào `n = (-dz/dx, -dz/dy, 1)`, thành phần `n_z` bị ép `>= 0.9974` ở phân vị 5% trên toàn 40 ảnh, khiến mọi vector pháp tuyến co về `(0, 0, 1)`. Khi chuẩn hóa lại theo độ phân giải `k = min(H, W) = 662`, `normal_cos_sim` tách rõ độ dốc thực và phát hiện **`D08` (Uruguay) tụt xuống `0.4675 < 0.70`** (lẽ ra phải bị loại khỏi cặp đồng phẳng, nhưng công thức chưa scale báo `0.999996`!). |
| **Q9. Phương án cải thiện Stage 1 nào tối ưu về khoa học, an toàn địa lý và bản quyền (`E8`)?** | **Kiến trúc Hybrid có cổng an toàn (Stage 1 giữ GroundingDINO + SAM 2.1 làm lớp bảo vệ chính `T1/person/vehicle`, kết hợp dense semantic segmentation chỉ điền vào phần `K_hard_unsegmented` dưới cổng confidence & conflict + sửa 3 bug rule trong Stage 1).** Trong các backbone mở có sẵn `transformers 4.57.6`: **`Mask2Former-Swin-L` (Mapillary Vistas 65 lớp — street-level gốc, bao phủ đầy đủ `Building/Sidewalk/Vegetation/Wall/Fence/Road/Sky/Traffic Sign/Pole/Vehicle`)** hoặc **`OneFormer-Swin-L` (MIT license sạch hoàn toàn, ADE20K 150 lớp)** là hai ứng viên số 1; **không chọn SegFormer** do giấy phép NVIDIA phi thương mại, và **không thay hoàn toàn GroundingDINO+SAM2** vì mất khả năng open-vocab cho `written text` / `shop sign` / `road marking`. |
| **Q10. Nên làm gì tiếp theo sau Round 11.1?** | **Dừng tại Phase 5 để review.** Nếu người dùng phê duyệt vòng thử nghiệm kế tiếp (`Round 11.2 — Experimental Stage 1 Hybrid Feasibility`), nên ưu tiên theo thứ tự chi phí–hiệu quả: **(1)** Kiểm chứng bản vá zero-model (`S2` compound + xử lý untrimmed `T1 unknown:road` + tinh chỉnh `filter_road_marking` chống polka-dot), **(2)** So sánh thử nghiệm trên đúng 40 slot giữa `Mask2Former (Mapillary Vistas)` vs `OneFormer (ADE20K)` làm dense fallback chỉ trên vùng unsegmented + chạy lại Stage 2 StreetCLIP XAI để đo diện tích editable *thực tế sau XAI* và đảm bảo `T1/sign/text` leak = `0`. **Chưa triển khai Soft Keep** trước khi giải quyết lỗ hổng Stage 1 lớn gấp `4.3×` này. |

---

## 1. Bối cảnh, Phạm vi & Bất biến thực nghiệm

- **Nguồn dữ liệu:** Đúng **40 slot B3 đã khóa** (`A01–A10`, `B01–B10`, `C01–C10`, `D01–D10`) từ [sample.jsonl](../phase5-qualitative-b3/sample.jsonl), nguyên vẹn split, nhãn, `source_id`, `slot_id`, UI mask, Stage 1–2 shared manifest `c2-markings-checked-09fdfda72c90` (`SHA-256 = 6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233`), và kích thước native `1536×662`.
- **Parity bit-exact với Round 11.0:** `40/40` slot khớp từng pixel cho `K`, `L`, `R`, và `K_hard_unsegmented` so với [Round 11.0 e1-per-slot.csv](../phase5-refinement-round11-0/e1-per-slot.csv).
- **Mẫu số thống nhất:** Toàn bộ tỷ lệ diện tích dùng `A_nonUI = H × W - |UI|` (`954,196 px` trên `1536×662`, `|UI| = 62,636 px = 6.16%` full-frame). Báo cáo đồng thời tỷ lệ full-frame (`H × W = 1,016,832 px`), tỷ lệ trong `K_non_ui` và tỷ lệ trong `unsegmented`.
- **Chi phí tài nguyên (`gpu-accounting.csv`):** **`0.0000 GPU-hours` (`0` MIG-device-hours)**, **`0` lượt inference model mới** (SD1.5, ControlNet, GroundingDINO, SAM2, Depth Anything V2, DiffusionRenderer, SOLO, DINOv3, StreetCLIP, DenseSeg đều `= 0`). Do user `binhvp` trên UIT không có Slurm QOS thuần CPU (`sacctmgr` chỉ cấp `mig1-18..mig7-141`), tác vụ đọc-chỉ cache nhẹ (`220.17s` wall-time, peak RSS `594.3 MB`) được chạy trực tiếp trên CPU login node của UIT và tải tarball export đã xác minh `SHA-256` (`fea65825...8bcd286`). Chi tiết trong [gpu-accounting.csv](gpu-accounting.csv) và [reproducibility.json](reproducibility.json).

---

## 2. E1 — Kiểm toán Pipeline, Cấu hình & Phễu Bao phủ Stage 1

### 2.1. Đối chiếu mã nguồn thực thi (`src/geocera/models/segmentation.py`, `evidence/regions.py`, `configs/base.json`)

| Thành phần | Cấu hình thực thi đã xác minh từ code & lock | Ảnh hưởng trực tiếp đến coverage / lỗi |
| :--- | :--- | :--- |
| **GroundingDINO** | `IDEA-Research/grounding-dino-base` (rev `12bdfa3120f3e7ec7b434d90674b3396eccf88eb`), resize `1536×662 → 1333×574` (`short_edge=800, long_edge_max=1333`), `box_threshold=0.35`, `text_threshold=0.25`, **NMS chỉ chạy per-label (`nms_iou=0.50`)** trên 6 prompt tách biệt (`T1`, `T1:road marking.`, `T1:lane marking.`, `T2`, `T3`, `scene`). | Ngưỡng `0.35` cộng với 13 danh từ ghép chung trong 1 chuỗi `T2` gây cạnh tranh attention nghiêm trọng: `building` chỉ xuất hiện `5` lần, `sidewalk` `3` lần, `storefront` `0` lần trên 40 ảnh. |
| **Chuẩn hóa nhãn** | `label if label in terms else f"unknown:{label}"` — mọi cụm ghép token nhiều từ do tokenizer GroundingDINO ghép (`building house`, `tree vegetation`) hoặc cắt bớt (`road`, `text`) đều gắn tiền tố `unknown:` và bị `scoring_regions()` chặn cứng vào `K`. | Sinh `41` detection `unknown:*` trong `T1/T2/T3`, khóa cứng `654,692 px` nhà/cây hợp lệ (`B02`, `C03`, `B07`, `D03`, `A07`, `D09`) và tạo `28` `T1 unknown:road`. |
| **Lọc vạch đường `filter_road_marking`** | Chỉ kích hoạt khi `overlap > 0` VÀ `2*overlap >= mask.sum()` VÀ `2*overlap >= road.sum()`, rồi lọc pixel sáng `bright - bg >= 18 & (white \| yellow)`. | (1) Khi `T2:road` bị miss (`D01`, `A03`, `C08`, `A10`) hoặc lệch diện tích (`D09`), `T1 unknown:road` **không bị trim**, khóa cả mặt đường thành `T1` (`292,838 px` / 6 detection). (2) Khi kích hoạt (`73` lần, `11.16M → 556k px`, giữ `4.99%`), bộ lọc sáng giữ lại hàng trăm hạt sỏi sáng/đá lát gây polka-dot. |
| **SAM 2.1** | `facebook/sam2.1-hiera-large` (rev `665f8e2ad61cf5f53d65644ff27c8ee525124610`), `multimask_output=False`, `max_hole_area=0`, `max_sprinkle_area=0`, ngưỡng `native > 0`. | `661/661` mask đều không rỗng (`empty_mask_action == "none"`), nhưng `max_hole_area=0` và `max_sprinkle_area=0` để lọt `1,060` lỗ siêu nhỏ (`25,970 px`) dọc dây điện, cột hiên, rìa bóng. |
| **Bảo vệ & Stage 2** | `t1_dilation` hình đĩa `r_geo = max(2, round(0.004 × 662)) = 3 px`; ưu tiên xung đột `UI > T1_dilated > Person/Vehicle > Non-editable/Unknown > Road/Sidewalk (1) > Building/Tree (2) > Sky/Cloud (3)`; Stage 2 chia lưới `3×3` khi `area >= 25%`, gắn cờ `too_small` khi `< 0.25%`. | Phóng đại `3 px` quanh các vạch đường phân mảnh làm `t1_dilation_only` (`2.21%` Non-UI) lớn gần bằng `t1_raw` (`2.27%` Non-UI), ăn riêng `701,216 px` khỏi lớp `road`. |
| **Giới hạn truy nguyên cache** | Cache lưu các detection **sau ngưỡng & sau NMS** (`regions`), binary mask đóng gói và `marking_review`. **Không lưu** raw pre-threshold boxes/logits của GroundingDINO hay float logits của SAM2 → ghi rõ **`NA`** trong phễu E1. | Không thể tách trực tiếp box bị rớt dưới ngưỡng `0.35` vs detector hoàn toàn không sinh ứng viên mà không chạy lại inference (ngoài phạm vi Round 11.1). |

### 2.2. Phễu bao phủ Stage 1 → Stage 2 (`e1-pipeline-funnel.csv`)

![Figure 1 — Stage 1 Coverage Funnel](figures/fig1_stage1_coverage_funnel.png)

- **Phễu đối tượng (40 slot):** Raw pre-threshold boxes = **`NA` (không lưu trong cache)** → Accepted boxes = **`661`** (`T1=137`, `T2=316`, `T3=118`, `scene=90`) → Non-scene (`T1+T2+T3`) = **`571`** (`41` nhãn `unknown:*`) → SAM2 non-empty masks = **`661/661` (`0` rỗng)** → Stage 2 scored regions = **`368`** (`37` `too_small`, `0` `insufficient_controls`) → Final Stage 2 permissions = **`53` Keep / `205` Light-only / `110` Inpaint**.
- **Cảnh báo chẩn đoán `scene`:** `scene:indoor room` kích hoạt trên **`40/40` ảnh** (`15.43M px`, `score median = 0.66`), `covered parking lot` trên `20/40`, `unknown:parking lot` trên `15/40`, `car interior` trên `14/40`. Điều này xác nhận prompt `scene` bị false-positive toàn cục nếu không có bộ lọc ngữ cảnh, và giải thích vì sao `14.72%` Non-UI unsegmented rơi vào nhóm `unseg_scene_box_only`.

---

## 3. E2 — Phân rã Bao phủ & Quy gán Nguyên nhân ở mức Pixel

![Figure 2 — Exact Non-UI Allocation and K Decomposition](figures/fig2_k_decomposition_by_condition.png)

### 3.1. Phân hoạch chính xác 100% Non-UI theo Condition & Nhóm (`e2-summary.csv`)

| Phạm vi | `n` | `R` (Inpaint) | `L` (Light) | `K_non_ui` | `K_hard_nui` | `T1 Raw / Dil` | `Person/Veh` | `Unknown` | `K_semantic` | `K_xai` (Cand/Sky) | **`Unsegmented`** (CI 95%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **All** | 40 | 21.37% | 22.81% | 55.83% | 42.75% | 2.27% / 2.21% | 2.72% | 1.72% | 7.43% | 5.65% (4.44 / 1.21) | **33.84%** `[27.76, 40.24]` |
| **Cond A** | 10 | 19.86% | 23.14% | 57.00% | 36.44% | 2.04% / 2.66% | 0.49% | 0.29% | 11.27% | 9.29% (6.89 / 2.40) | **30.95%** `[19.44, 43.39]` |
| **Cond B** | 10 | 17.06% | 20.41% | 62.53% | 56.83% | 1.98% / 2.66% | 2.74% | 3.32% | 1.32% | 4.38% (3.55 / 0.83) | **46.13%** `[32.42, 60.52]` |
| **Cond C** | 10 | 26.34% | 20.15% | 53.51% | 42.63% | 2.02% / 2.01% | 4.94% | 2.67% | 5.62% | 5.26% (4.71 / 0.55) | **30.98%** `[22.86, 39.77]` |
| **Cond D** | 10 | 22.21% | 27.53% | 50.26% | 35.10% | 3.04% / 1.50% | 2.70% | 0.58% | 11.50% | 3.66% (2.62 / 1.04) | **27.29%** `[18.14, 37.98]` |
| **Tail** | 20 | 25.01% | 22.07% | 52.92% | 42.19% | 2.58% / 1.75% | 1.66% | 2.04% | 4.94% | 5.78% (4.79 / 0.99) | **34.17%** `[26.18, 42.64]` |
| **Medium** | 20 | 17.72% | 23.54% | 58.74% | 43.30% | 1.96% / 2.67% | 3.77% | 1.39% | 9.91% | 5.52% (4.10 / 1.43) | **33.50%** `[24.78, 43.13]` |

### 3.2. Phân hoạch rời nhau 5 thành phần bên trong `K_hard_unsegmented = 33.84%` (`reconstructs_unseg_bit_exact = 40/40`)

![Figure 4 — Failure Attribution: Detection vs SAM2 vs Taxonomy vs Safety](figures/fig4_failure_attribution_det_vs_seg_vs_tax.png)

| Nguyên nhân rời nhau (theo thứ tự ưu tiên khóa trước) | Pooled (% Non-UI) | CI 95% (Bootstrap nguồn) | Tỷ trọng trong Unseg | Diễn giải kỹ thuật thận trọng |
| :--- | :---: | :---: | :---: | :--- |
| 1. `unseg_internal_hole_editable` | **0.13%** | `[0.09%, 0.18%]` | 0.4% | Lỗ nhỏ lọt giữa mask editable (chủ yếu SAM2 miss + 1 phần occluder chưa gán nhãn). |
| 2. `unseg_inside_editable_box_outside_mask` | **16.11%** | `[13.04%, 19.37%]` | 47.6% | **Không mặc định toàn bộ là lỗi SAM2!** Do box chữ nhật của `road`, `sky`, `tree` quét rộng qua vùng góc/lề chứa tường, cỏ, vỉa hè, nhà bị GroundingDINO bỏ sót; một phần nhỏ hơn là SAM2 dừng sớm ở mép mái/bóng. |
| 3. `unseg_inside_noneditable_box_outside_mask` | **2.38%** | `[1.31%, 3.64%]` | 7.0% | Vùng nền nằm trong góc hộp chữ nhật của `car`, `T1`, `mountain`, `unknown`. |
| 4. `unseg_scene_box_only` | **14.72%** | `[9.00%, 21.10%]` | 43.5% | **Không có bất kỳ box `T1/T2/T3` nào bao phủ** (chỉ nằm trong box chẩn đoán toàn khung `scene:indoor room`). |
| 5. `unseg_outside_all_boxes` | **0.49%** | `[0.36%, 0.64%]` | 1.4% | Hoàn toàn ngoài mọi box kể cả `scene`. |
| **Tổng `K_hard_unsegmented`** | **33.84%** | `[27.76%, 40.24%]` | **100.0%** | **Tổng `Ngoài box T1/T2/T3` = `15.21%` Non-UI (`44.9%` của unsegmented).** |

---

## 4. E3 — Nội dung Ngữ nghĩa Thực sự trong Vùng Unsegmented (480 Điểm Phân tầng)

> [!NOTE]
> Toàn bộ `480` điểm (`40` slot × `12` điểm: `9` điểm từ tầng connected component lớn `>= 2,000 px`, `3` điểm từ tầng nhỏ `< 2,000 px`, `root_seed = 42`) đã được agent kiểm tra trực quan trực tiếp trên `40` contact sheet [e3_points/](e3_points/) với crop native 1:1 `192×192` có tâm ngắm mở bán kính `4 px` (không che pixel mục tiêu) và ghi đầy đủ vào [e3-point-annotations.csv](e3-point-annotations.csv) (`agent_qualitative_visual_annotation_not_human_ground_truth`).

![Figure 3 — E3 Unsegmented Semantic Composition](figures/fig3_e3_unsegmented_semantic_composition.png)

| Hạng mục E3 (`13` lớp khóa) | Nhóm chính sách | Số điểm (`n/480`) | Pooled `% Non-UI` | CI 95% Bootstrap nguồn | `% trong Unseg` | Within-slot SE (`% NUI`) | LOSO Macro `[min, max]` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`tree_vegetation`** | **Editable (S4 cons → L)** | 85 | **7.54%** | `[3.98%, 12.14%]` | 22.27% | 0.66% | `[5.73%, 7.73%]` |
| `mountain_rock_soil` | Semantic Keep (`K_sem`) | 64 | **5.32%** | `[2.11%, 9.62%]` | 15.72% | 0.51% | `[3.87%, 5.45%]` |
| **`building_house_storefront`** | **Editable (S4 cons → L)** | 54 | **4.70%** | `[1.67%, 8.89%]` | 13.89% | 0.49% | `[3.13%, 4.82%]` |
| `wall_fence` | Optimistic Extra (`S4 opt → L`) | 36 | **3.21%** | `[1.60%, 5.06%]` | 9.49% | 0.53% | `[2.73%, 3.29%]` |
| **`sidewalk_pavement`** | **Editable (S4 cons → L/R)** | 37 | **2.94%** | `[1.38%, 4.75%]` | 8.68% | 0.49% | `[2.45%, 3.01%]` |
| `other_ambiguous` | Absolute Keep (`K_abs`) | 46 | **2.65%** | `[1.07%, 4.52%]` | 7.82% | 0.46% | `[2.10%, 2.72%]` |
| `grass_field` | Optimistic Extra (`S4 opt → L`) | 39 | **2.41%** | `[1.01%, 4.10%]` | 7.12% | 0.40% | `[1.89%, 2.47%]` |
| `indoor_surface` | Absolute Keep (`K_abs`) | 16 | **1.84%** | `[0.00%, 4.60%]` | 5.43% | 0.31% | `[0.93%, 1.88%]` |
| **`road_asphalt`** | **Editable (S4 cons → L/R)** | 29 | **1.06%** | `[0.39%, 1.85%]` | 3.13% | 0.32% | `[0.85%, 1.09%]` |
| **`sky_cloud`** | **Editable (S4 cons → R)** | 46 | **1.05%** | `[0.50%, 1.69%]` | 3.09% | 0.33% | `[0.86%, 1.07%]` |
| `vehicle_person` | Absolute Keep (`K_abs`) | 19 | **0.63%** | `[0.21%, 1.13%]` | 1.85% | 0.20% | `[0.47%, 0.64%]` |
| `sign_text_marking_geo` | Absolute Keep (`K_abs`) | 7 | **0.37%** | `[0.03%, 0.84%]` | 1.10% | 0.21% | `[0.21%, 0.38%]` |
| `water` | Semantic Keep (`K_sem`) | 2 | **0.14%** | `[0.00%, 0.41%]` | 0.40% | 0.09% | `[0.00%, 0.14%]` |
| **TỔNG CỘNG** | **4 nhóm chính sách** | **480** | **33.84%** | — | **100.00%** | — | — |

**Phát hiện trực quan nổi bật từ kiểm tra 40/40 ảnh:**
- **Hơn một nửa (`51.1%`) vùng unsegmented là lỗi bỏ sót thực sự đối với đúng taxonomy sẵn có**, tập trung cực mạnh ở **Condition B (`29.39%` Non-UI)** như rừng cây `B08` (Slovenia, `87.9%` Non-UI unsegmented vì GroundingDINO chỉ bắt đúng 1 box đường), toàn bộ dãy nhà gỗ `B06` (Reunion, `74.4%` unsegmented), khách sạn & vỉa hè `B07` (Andorra), sân bê tông `B05` (American Samoa), vỉa hè `B10` (Estonia), `D01` (Macao), `D04` (Montenegro), `D08` (Uruguay).
- **Ngược lại, `32.3%` vùng unsegmented (`10.94%` Non-UI) là vùng KHÔNG ĐƯỢC PHÉP SỬA:** núi đá granite Greenland (`A03`), vách đá Albania (`C04`), đèo Bhutan (`D03`), **bảo tàng trong nhà Trung Quốc (`B03`)**, **mái vòm đường đua F1 UAE (`D02`)**, **tượng Nhân sư & đám đông du khách Ai Cập (`C08`)**, **nghĩa trang & pháo đài cổ Pakistan (`D07`)**, vùng **privacy-blur của StreetView (`D05`)**, và **thanh UI `GUESS` / `© 2021 Google` góc dưới phải** chưa được hộp UI mask Stage 0 phủ hết!

---

## 5. E4 & E5 — Chất lượng Mask, Phân mảnh, Lỗ thủng & Taxonomy/Compound Labels

### 5.1. Phân mảnh Mask & Phân loại Lỗ thủng (`e4-per-mask.csv`, `e4-per-hole.csv`, `e4-focus-10slots.csv`)

![Figure 5 — E4 Mask Fragmentation, Hole Taxonomy and Closing Sensitivity](figures/fig5_e4_fragmentation_and_hole_distribution.png)

| Lớp ngữ nghĩa | Số mask (`n`) | Mask phân mảnh bất thường | Median CC (Max CC) | Largest-CC Ratio (Med) | Số lỗ (`Tổng px`) | Mất diện tích do `T1 dilation` | Mất do `XAI Keep` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `road marking` (T1) | 28 | **27 / 28** | **348.5** (`4,516`) | **0.16** | 1,135 (`10,258`) | 0 | 0 |
| `unknown:road` (T1) | 28 | **24 / 28** | **150.0** (`3,656`) | **0.23** | 628 (`8,590`) | 0 | 0 |
| `lane marking` (T1) | 53 | **27 / 53** | 2.0 (`3,659`) | 1.00 | 727 (`7,331`) | 0 | 0 |
| `road` (T2) | 34 | 13 / 34 | 6.0 (`61`) | 1.00 | 411 (`292,839`) | **`701,216 px`** | `528,171 px` |
| `building` (T2) | 5 | **5 / 5** | **68.0** (`567`) | 1.00 | 717 (`64,682`) | 819 | `40,234 px` |
| `house` (T2) | 44 | 9 / 44 | 1.0 (`170`) | 1.00 | 123 (`15,387`) | 2,306 | `519,572 px` |
| `sky` (T3) | 38 | 7 / 38 | 2.0 (`86`) | 1.00 | 179 (`202,098`) | 1,184 | `435,352 px` |
| `tree` (T2) | 112 | 8 / 112 | 1.0 (`38`) | 1.00 | 130 (`65,223`) | 1,370 | `386,450 px` |

- **Phân loại toàn bộ `1,600` lỗ nội bộ trên mask editable:**
  - `hole_protected_object`: `260` lỗ — **`651,982 px` (`92.9%` diện tích lỗ)** (xe, người, cột, UI, vạch đường T1).
  - `hole_suspected_sam2_miss`: `1,060` lỗ — **`25,970 px` (`3.7%` diện tích lỗ)**, sau loại giao `S1/S2/K_sem/K_abs` còn `S3 = 24,660 px` (**`0.06%` Non-UI**).
  - `hole_uncertain`: `35` lỗ — `13,333 px` (bao gồm biển hiệu tiếng Trung chưa bị GroundingDINO bắt trên `D01`!).
  - `hole_other_semantic_occluder`: `245` lỗ — `10,655 px`.
- **Kiểm định morphology closing chẩn đoán (tuyệt đối không vượt qua `T1/UI/Vehicle`):** `r = 1×r_geo (3 px)` thêm `0.15%` Non-UI (`58,854 px`), `2× (6 px)` thêm `0.44%` (`168,538 px`), `4× (12 px)` thêm `0.85%` (`326,026 px`) — chứng tỏ **morphology closing không thể giải quyết `33.84%` unsegmented**, đồng thời có rủi ro lấp nhầm chi tiết kiến trúc/biển hiệu chưa phát hiện khi tăng bán kính.

### 5.2. Kiểm toán Taxonomy & Nhãn Compound (`e5-phrase-inventory.csv`, `e5-taxonomy-recovery.csv`)

| Tier | Nhãn `unknown:*` xuất hiện trong 40 slot | Detections (Slots) | Tổng diện tích mask | Quy tắc xác định `S1 / S2` | Khôi phục editable? |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `T2` | **`unknown:building house`** | `7` (`4` slots: `A07, B02, B07, C03`) | `598,382 px` | `S2`: cả `building` & `house` cùng thuộc `LIGHT` | **CÓ → `LIGHT`** (`+1.57%` NUI) |
| `T2` | **`unknown:tree vegetation`** | `2` (`2` slots: `D03, D09`) | `58,694 px` | `S2`: cả `tree` & `vegetation` cùng thuộc `LIGHT` | **CÓ → `LIGHT`** (`+0.15%` NUI) |
| `T1` | `unknown:road` | `28` (`25` slots; **`6` chưa trim!**) | `457,473 px` | Strictest-wins: giữ `T1_keep` (nhưng lộ lỗi trim ở `D01, A03, D09, C08, A10`!) | **KHÔNG tự nâng quyền** |
| `T1` | `unknown:text` | `3` (`3` slots) | `7,030 px` | `S1`: ánh xạ đồng nghĩa → `written text` (T1 Keep) | **KHÔNG** (`T1_keep`) |
| `T1` | `unknown:traffic sign street sign` | `1` (`1` slot) | `1,859 px` | `S1`: ánh xạ đồng nghĩa → `street sign` (T1 Keep) | **KHÔNG** (`T1_keep`) |
| `scene` | `unknown:parking lot` | `15` (`15` slots) | `2,718,460 px` | Chẩn đoán `scene` (không tạo mask) | **KHÔNG** |

- **Tác động cục bộ cực mạnh của `S2`:** Tuy trung bình toàn tập chỉ `+1.72%` Non-UI, `S2` giải phóng đúng **`100.0%` toàn bộ `K_hard_unknown_empty` (`654,692 px`)** tập trung tại `B02` (**`+27.88%`** Non-UI), `C03` (**`+26.69%`** Non-UI — nguyên tòa chung cư trung tâm!), `B07` (`+5.33%`), `D03` (`+3.23%`), `A07` (`+2.92%`), và `D09` (`+2.56%`).
- **Phát hiện 6 ca `T1 unknown:road` chưa được trim (`292,838 px`):** `D01` Macao (`167,877 px`, `has_t2_road=False` — khóa trọn mặt đường!), `A03` Greenland (`54,243 px`, `has_t2_road=False`), `D09` Guam (`34,945 px`, `has_t2_road=True` nhưng trượt ngưỡng chồng lấn `>= 50%`), `C08` Egypt (`34,308 px`, `has_t2_road=False`), và `A10` Mongolia (`1,465 px`, 2 patch nhỏ).

---

## 6. E6 — Kịch bản Khôi phục Phản thực (`S0–S5`, Zero Double-Counting)

> [!WARNING]
> **Nguyên tắc chống đếm trùng & giới hạn khoa học:**
> - Trong `S5 = S1 ∪ S2 ∪ S3 ∪ S4`, phần lỗ `S3` nằm bên trong `K_hard_unsegmented` (`s3_hole_in_unseg_px`) được trừ tỷ lệ chính xác `(unseg - s3_in_unseg) / unseg` trước khi cộng `S4`, đảm bảo **zero double-counting**.
> - Mọi diện tích tăng thêm từ `S1–S5` đều mang nhãn **`potentially_editable_pending_stage2_xai`**: phải đi qua Stage 2 StreetCLIP contrastive scoring trước khi biết tỷ lệ thực tế lọt vào `L/R` (hiện tại B3 XAI giữ lại khoảng `11.3%` diện tích editable qua ngưỡng `u > 1.0`).

![Figure 6 — E6 Counterfactual Recoverability S0-S5](figures/fig6_e6_recoverability_scenarios_s0_s5.png)
![Figure 7 — Protection Floor vs Potential Editable Coverage](figures/fig7_protection_vs_potential_edit_coverage.png)

| Kịch bản | Bản chất bằng chứng | Pooled Gain (`% Non-UI`) | CI 95% Bootstrap | Tổng Tiềm năng (`% Non-UI`) | Trần `L` / `R` tăng thêm | LOSO `[min, max]` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`S0` Hiện hành** | Đã xác minh (sau Stage 2 XAI) | — | `[38.93%, 49.34%]` | **44.17%** | `L=22.81%`, `R=21.37%` | `[43.20%, 45.04%]` |
| **`+S1` Synonym** | Đã xác minh (0 model mới) | **+0.00%** | `[0.00%, 0.00%]` | 44.17% | `0.00% / 0.00%` | `[0.00%, 0.00%]` |
| **`+S2` Compound** | Đã xác minh (0 model mới) | **+1.72%** | `[0.21%, 3.83%]` | 45.89% | `+1.72% / 0.00%` | `[1.04%, 1.76%]` |
| **`+S3` SAM2 Holes** | Đã xác minh (0 model mới) | **+0.06%** | `[0.04%, 0.10%]` | 44.24% | `+0.05% / +0.02%` | `[0.06%, 0.07%]` |
| **`Verified S1+S2+S3`** | **Tổng đã xác minh (0 model mới)** | **+1.78%** | `[0.27%, 3.91%]` | **45.96%** | `+1.76% / +0.02%` | `[1.11%, 1.83%]` |
| **`S4` Conservative** | Ước lượng E3 (đúng taxonomy cũ) | **+17.28%** | `[11.84%, 23.51%]` | 61.45% | `+12.85% / +4.43%` | `[15.72%, 17.72%]` |
| **`S5` Conservative** | **Hợp rời nhau `S1∪S2∪S3∪S4_cons`** | **+19.02%** | `[13.34%, 25.47%]` | **63.19%** `[56.84, 69.39]` | `+14.59% / +4.43%` | `[17.50%, 19.50%]` |
| **`S5` Optimistic** | **Cận trên (+`wall_fence`, `grass_field`)** | **+24.63%** | `[18.72%, 31.07%]` | **68.81%** `[61.92, 75.17]` | `+20.21% / +4.43%` | `[23.26%, 25.26%]` |
| **Unseg Keep Floor** | Ước lượng E3 (cấm sửa) | — | — | **10.94%** (`5.45%` Sem + `5.48%` Abs) | Luôn là `K` | — |

---

## 7. E7 — Quy gán Lỗi Liên Vòng (Round 6–11.0) & Kiểm toán Suy biến `normal_cos_sim`

![Figure 8 — E7 Cross-Round Attribution and normal_cos_sim Proof](figures/fig8_e7_cross_round_failure_attribution.png)

### 7.1. Ma trận quy gán các ca thất bại từ Round 6–11.0 (`e7-cross-round-matrix.csv`)

| Vòng trước | Hiện tượng thất bại đã quan sát | Nguyên nhân gốc ở Stage 1 đã xác minh | Bằng chứng định lượng & trực quan |
| :--- | :--- | :--- | :--- |
| **Round 6 / 6.1** (Relighting A/C) | Độ phủ relighting thấp, tương phản gắt giữa trời mới và nhà/nền cũ | Bỏ sót nhà/cây/vỉa hè/tường vào `K_hard_unsegmented` (`31.0%` trên A/C) | **`50.98%`** toàn bộ shadow-edge proxy rơi vào `K_hard_unsegmented` (gấp `9.2×` `K_xai_candidate = 5.51%`). |
| **Round 8 / 8.1** (Sky A/C) | `C03`/`C06` có `0%` sky editable; `A03`/`A04` thiếu đồng bộ tiền cảnh | `C03` (phố Lebanon): dải trời hẹp bị khóa bởi **`K_xai_sky = 5.5%`** (không phải miss!). `C06` (hẻm núi Puerto Rico): tán rừng che kín trời + `46.1%` `K_semantic` núi đá. `A03`: `62.5%` núi đá granite. | Xác minh trực tiếp trên bảng chẩn đoán `C03_board.jpg` và `A03_board.jpg`. |
| **Round 9 / 9.1** (Light Rain B) | Mặt đường ướt lốm đốm "polka-dot", độ phủ phản chiếu đứt gãy | `filter_road_marking` giữ các hạt sỏi/đá sáng (`road marking` median `348.5` CC) + `3 px` T1 dilation ăn `701,216 px` mặt đường (`B02`, `B09`, `C03`) | Xem crop native 1:1 `B02_crop_1to1.jpg` và `B09_crop_1to1.jpg` bên dưới. |
| **Round 10.0 / 10.1** (SOLO Night D) | `65.4%` pixel cửa sổ SOLO phát hiện rơi vào `K`; độ phủ ambient night `L` thấp | GroundingDINO chỉ bắt được `5` box `building` toàn tập + bỏ sót toàn bộ mặt tiền phố (`B06`, `D04`, `D05`) và khóa trọn đường `D01` bằng `T1 unknown:road` (`167,877 px`) | `S5_cons` trên Cond D bổ sung `+13.54%` Non-UI (chủ yếu mặt tiền nhà & vỉa hè). |
| **Round 11.0** (Soft Keep) | `K_xai_candidate` chỉ `4.44%` Non-UI; `normal_cos_sim` suy biến ≈ `1.0` | Khoảng trống Stage 1 lớn gấp **`7.6×`** toàn bộ ứng viên Soft Keep (`33.84%` vs `4.44%`) và tiềm năng khôi phục `S5_cons` lớn gấp **`4.3×`** (`19.02%` vs `4.44%`). | Xem chứng minh toán học mục 7.2. |

### 7.2. Chứng minh toán học & thực nghiệm sự suy biến của `normal_cos_sim` ở Round 11.0 (`e7-normal-cos-audit.csv`)

Trong `detect_paired_lit_shade_surfaces()` của Round 11.0, độ sâu chuẩn hóa `depth_norm ∈ [0, 1]` được lấy đạo hàm Sobel theo bước pixel `1 px` rồi tạo pháp tuyến `n = (-dz/dx, -dz/dy, 1) / ||·||`:
- Trên toàn 40 ảnh `1536×662`, độ lớn gradient trung vị là **`|∇depth_norm| = 0.000835`** (`p95 = 0.003894`), tức nhỏ hơn thành phần `z = 1` tới **~1,200 lần**!
- Hệ quả: phân vị 5% của `n_z` (chưa scale) trên cả 40 ảnh đều `>= 0.997443`, ép mọi cặp bề mặt lit/shade về `cos(n_lit, n_shade) ≈ 1.000000` (`min = 0.99999571` trên 15 slot đủ điều kiện ở Round 11.0, `0/86` bề mặt từng bị loại bởi kiểm tra coplanarity `>= 0.70`).
- Khi nhân gradient theo thang độ phân giải `k = min(H, W) = 662` (`n_scaled = (-k·dz/dx, -k·dz/dy, 1)`), phân vị 5% của `n_z` tách về trung vị `0.3617`, và **`D08` (Uruguay) tụt xuống `normal_cos_sim = 0.4675 < 0.70`** (Figure 8B) — chứng minh kiểm tra coplanarity của Round 11.0 thực chất đã bị vô hiệu hóa bởi sai lệch tỷ lệ đơn vị và **không được dùng làm bằng chứng hình học đáng tin cậy**.

---

## 8. Trực quan hóa Tiêu biểu (Bảng Chẩn đoán & Crop Native 1:1)

Mở toàn bộ 40 slot với thanh trượt so sánh 12 góc nhìn và zoom native `1536×662` tại **[Interactive HTML Gallery (index.html)](index.html)** (và toàn bộ 40 contact sheet 480 điểm tại [e3_points/](e3_points/)).

### 8.1. Các ca thất bại điển hình của Stage 1 (Boards 8-panel)

- **`B06` (Reunion — Cond B):** `Unseg = 74.4%` Non-UI do GroundingDINO bỏ sót toàn bộ dãy nhà gỗ hai bên phố (`S5_cons` nâng `15.9% → 90.3%` tiềm năng trước XAI).
![B06 Board](boards/B06_board.jpg)

- **`B08` (Slovenia — Cond B):** `Unseg = 87.9%` Non-UI — GroundingDINO chỉ bắt đúng 1 box đường sỏi, bỏ sót hoàn toàn khu rừng xung quanh (`S5_cons` nâng `10.2% → 88.4%`).
![B08 Board](boards/B08_board.jpg)

- **`C03` (Lebanon — Cond C):** Ba lỗi cùng lúc: (1) nguyên chung cư giữa khung bị khóa vàng `K_unknown` bởi `T2 unknown:building house` (`S2` khôi phục ngay **`+26.69%`** không cần model mới!), (2) mặt đường lát đá bị confetti vàng từ `filter_road_marking + 3px dilation`, (3) dải trời hẹp phía trên thực chất bị khóa bởi `K_xai_sky` (`5.5%`).
![C03 Board](boards/C03_board.jpg)

- **`D01` (Macao — Cond D):** Cả mặt đường nhựa lớn biến thành màu đỏ **`T1 Hard Keep` (`167,877 px`)** do `T2:road` bị miss làm `T1 unknown:road` không được trim; đồng thời toàn bộ vỉa hè rộng bên phải bị unsegmented (`28.2%` Non-UI).
![D01 Board](boards/D01_board.jpg)

- **`A03` (Greenland — Cond A — Ca đối chứng không thể khôi phục!):** `Unseg = 62.5%` Non-UI nhưng **hầu như 100% là núi đá granite & đường ống công nghiệp** (`S5_cons` gain `≈ 0%` — không được ép sửa!). Đồng thời đường sỏi nhỏ ở giữa đáy khung bị khóa đỏ bởi `T1 unknown:road` chưa trim (`54,243 px`).
![A03 Board](boards/A03_board.jpg)

### 8.2. Bằng chứng phóng đại Native 1:1 (Polka-dot T1 & Rủi ro vá lỗ mù quáng)

- **`B02` (Palestine — 1:1):** Hàng chục đảo tròn xám (`T1` trim từ sỏi sáng + `3px` dilation) đục lỗ mặt đường xanh `R` → nguyên nhân trực tiếp của lỗi polka-dot ở Round 9/9.1; phần vàng phía trên là `T2 unknown:building house` (`+27.88%`).
![B02 Crop 1:1](highlights/B02_crop_1to1.jpg)

- **`B09` (Aland — 1:1):** Các đốm xám nhỏ rải rác trên mặt đường nhựa `R` và các lỗ cyan sát rìa hộp UI dưới phải.
![B09 Crop 1:1](highlights/B09_crop_1to1.jpg)

- **`D01` (Macao — 1:1 — Cảnh báo an toàn hole-filling!):** Lỗ màu vàng (`hole_uncertain`) phía trên trái là **biển hiệu cửa hàng tiếng Trung bị GroundingDINO bỏ sót** nhưng được SAM2 tự khoét rỗng — minh chứng trực quan vì sao **cấm dùng `binary_fill_holes` mù quáng**!
![D01 Crop 1:1](highlights/D01_crop_1to1.jpg)

- **`D08` (Uruguay — 1:1):** Các lỗ cyan rải rác trong hàng cột kiến trúc mặt tiền (SAM2 miss), dải cam dọc mép mái nhà + toàn bộ vỉa hè gạch xám bên dưới bị bỏ sót.
![D08 Crop 1:1](highlights/D08_crop_1to1.jpg)

---

## 9. E8 — Nghiên cứu Giải pháp Dense Segmentation & Đánh giá Kiến trúc Hybrid

### 9.1. So sánh khách quan các hướng nâng cấp Stage 1 (đã kiểm tra khả dụng với `transformers 4.57.6` trên UIT)

| Phương án | Checkpoint tiêu biểu & Nguồn | Taxonomy & Phù hợp Street-Level | Giấy phép (License) | Rủi ro Domain Shift & T1 Safety | Chi phí suy luận ước tính (MIG 18 GB, `1536×662`) | Đánh giá khách quan |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **A. Vá luật Zero-Backbone (`S2` + trim `unknown:road` + tinh chỉnh `filter_road_marking`)** | Giữ nguyên GDINO + SAM 2.1 | Không đổi taxonomy | Apache-2.0 | **An toàn nhất**, giữ nguyên bảo vệ `T1` | **0 VRAM thêm**, ~0 ms thêm | Cần làm **ngay đầu tiên** để sửa bug `D01/A03/B02/C03/polka-dot`, nhưng diện tích khôi phục xác minh chỉ `+1.78%` (+`~0.7%` đường bị khóa nhầm) — **không đủ giải quyết `17.28%` detector miss**. |
| **B. Mask2Former (Mapillary Vistas)** | `facebook/mask2former-swin-large-mapillary-vistas-semantic` (có sẵn trong `transformers`) | **65 lớp street-level gốc** (`Road`, `Sidewalk`, `Building`, `Wall`, `Fence`, `Vegetation`, `Terrain`, `Sky`, `Traffic Sign`, `Pole`, `Lane Marking`, `Car`, `Person`, `Water`) — khớp sát nhất với GeoCERA! | Code MIT; kiểm tra điều khoản trọng số Mapillary Vistas (nghiên cứu học thuật OK, thương mại cần xem kỹ) | **Domain shift thấp nhất** (huấn luyện trực tiếp trên ảnh đường phố toàn cầu đa quốc gia giống StreetView!). Thiếu lớp open-vocab như `shop sign`/`written text`. | ~2.5–3.5 GB VRAM, ~0.25–0.45s/ảnh (nhanh hơn nhiều so với chạy lại GDINO+SAM2) | **Ứng viên mạnh nhất về độ khớp miền đường phố & mật độ phủ kín 100% pixel** khi chạy dưới vai trò fallback sau lớp bảo vệ T1. |
| **C. OneFormer (ADE20K / Cityscapes)** | `shi-labs/oneformer_ade20k_swin_large` (có sẵn trong `transformers`) | 150 lớp tổng quát (`building`, `house`, `tree`, `grass`, `mountain`, `rock`, `water`, `sidewalk`, `wall`, `fence`, `signboard`, `road`, `sky`) | **MIT License sạch hoàn toàn** (cả code lẫn weights) | Domain shift trung bình (ADE20K trộn indoor + outdoor; thực tế lại có lợi để nhận diện `indoor_surface` trên `B03`/`D02`!). Yếu hơn Mapillary về `road marking`/`pole`. | ~3.0–4.5 GB VRAM, ~0.35–0.60s/ảnh | **Ứng viên sạch license nhất**, đặc biệt hữu ích làm đối chứng cùng Mask2Former Mapillary Vistas. |
| **D. SegFormer-B5** | `nvidia/segformer-b5-finetuned-ade-640-640` / `cityscapes-1024-1024` | ADE20K (150) hoặc Cityscapes (19 lớp hẹp — thiếu `mountain`/`soil`/`water`/`house`) | **NVIDIA Source Code License (Phi thương mại!)** | Cityscapes quá hẹp cho ảnh nông thôn/núi toàn cầu; giấy phép hạn chế. | ~2 GB VRAM, ~0.15s/ảnh | **Không khuyến nghị** làm kiến trúc chính do hạn chế license và độ phân giải biên kém hơn Mask2Former/OneFormer. |
| **E. Open-Vocab Dense (CAT-Seg / SAN / FC-CLIP)** | Repo ngoài (`cvlab-kaist/CAT-Seg`, `MendelXu/SAN`, `bytedance/fc-clip`) | Vocabulary tự do theo CLIP | Phụ thuộc nhiều tầng license (MIT/Apache + CLIP/Detectron2) | Độ ổn định biên kém hơn Mask2Former supervised trên đường phố, chi phí tích hợp môi trường offline cao hơn. | ~4–7 GB VRAM, ~0.5–1.2s/ảnh | Chưa cần thiết khi Mask2Former/OneFormer đã phủ trọn `9/9` lớp editable + `wall/fence/grass/mountain/water`. |
| **F. Tối ưu prompt / tách prompt GroundingDINO + SAM 2.1** | Giữ nguyên checkpoint khóa | Tách riêng prompt `building. house. storefront.` và `sidewalk.` khỏi chuỗi 13 từ `T2` | Apache-2.0 | **Giảm cạnh tranh attention**, không thêm backbone mới, nhưng vẫn có thể bỏ sót kiến trúc lạ / cây rậm và tăng thời gian chạy GDINO+SAM2 gấp 2–3×. | ~4–6 GB VRAM, tăng thời gian chạy Stage 1 | **Rất đáng kiểm chứng đối chứng** cùng phương án Hybrid để chứng minh liệu tách prompt GDINO có đủ hay thực sự cần dense fallback. |

### 9.2. Phản biện thẳng thắn Kiến trúc Hybrid (Ưu & Nhược điểm)

**Thiết kế Hybrid đề xuất để kiểm chứng thực nghiệm (KHÔNG áp dụng mù quáng):**
1. **Giữ GroundingDINO + SAM 2.1 làm Primary Safety Guard:** Mọi pixel thuộc `UI`, `T1` (đã sửa lỗi trim `unknown:road` và kiểm soát hạt sỏi polka-dot), `person/vehicle`, hoặc đã được GDINO+SAM2 gán nhãn rõ ràng **giữ nguyên tuyệt đối** — bảo toàn khả năng phát hiện open-vocab cho `written text`, `shop sign`, `license plate`, `road marking`.
2. **Dense Fallback CHỈ chạy trên vùng `K_hard_unsegmented` (`33.84%`):**
   - Ánh xạ bảo thủ: chỉ gán nhãn editable khi xác suất softmax `p_max >= τ_conf` (ví dụ `0.70–0.80`) VÀ không thuộc bất kỳ lớp bảo vệ nào của dense model (`traffic sign`, `pole`, `traffic light`, `person`, `vehicle`, `bike`, `banner/signboard`, `mountain`, `water`, `indoor`).
   - **Cổng tăng cường bảo vệ (`Strictest-Wins`):** Nếu dense model phát hiện `traffic sign`, `pole`, `person`, `vehicle` tại một pixel mà GroundingDINO từng bỏ sót (như du khách ở `C08`, biển hiệu tiếng Trung ở `D01`, xe máy ở `C10`, cột đèn ở `C01`), pixel đó được **khóa cứng thêm vào `K_hard`** — biến dense model thành **lớp bảo vệ thứ hai** thay vì chỉ mở rộng diện tích sửa!
3. **Điểm yếu & rủi ro phải kiểm chứng:**
   - Tăng thêm 1 checkpoint trong model lock & ~0.35s/ảnh ở Stage 1.
   - Rủi ro nhận nhầm công trình di sản (`C08` tượng Nhân sư, `D07` pháo đài/mộ cổ) thành `building`/`wall` nếu không có cổng entropy/confidence và kiểm định lại bằng Stage 2 B3 XAI.
   - **Mọi vùng mới khôi phục BẮT BUỘC phải đi qua Stage 2 StreetCLIP contrastive scoring**; một phần diện tích nhà/mặt tiền mang đặc trưng địa lý cao chắc chắn sẽ tiếp tục bị XAI giữ lại ở `K_xai` (làm tăng nhẹ số lượt forward StreetCLIP ở Stage 2).

---

## 10. Hạn chế của Round 11.1 & Đề xuất Tiếp theo

1. **Hạn chế trung thực:**
   - **E3 là agent visual annotation (`480` điểm / `40` slot), không phải human ground truth**; sai số trong-slot (`wSE ≈ 0.20–0.66%` Non-UI) và khoảng tin cậy bootstrap liên nguồn (`[11.84%, 23.51%]` cho `S4_cons`) phản ánh độ biến thiên cao giữa 40 cảnh đường phố khác nhau.
   - **Không thể tách `GDINO pre-threshold drop` vs `zero proposal`** vì cache Stage 1 không lưu raw boxes trước ngưỡng `0.35`.
   - **E6 chưa đo độ suy giảm sau Stage 2 XAI** vì Round 11.1 tuân thủ nghiêm lệnh `0` lượt inference model mới.
   - Nghiên cứu này dừng trên đúng **40 slot B3 đã khóa**, chưa mở rộng sang 48 ảnh held-out hay thay đổi bất kỳ thành phần core nào.
2. **Đề xuất lộ trình hợp lý cho quyết định review của người dùng:**
   - **Chưa ưu tiên triển khai Soft Keep** ở thời điểm này (`4.44%` Non-UI ứng viên vs `19.02%` tiềm năng khôi phục Stage 1).
   - **Nếu tiếp tục tinh chỉnh Stage 1 (`Round 11.2 — Experimental Stage 1 Hybrid & Prompt-Split Ablation` trên đúng 40 slot):** So sánh đối đầu có kiểm soát giữa 3 nhánh độc lập:
     1. **H0 (Rule-only Fix, 0 backbone mới):** `S2` compound + sửa `T1 unknown:road` khi thiếu `T2:road` + tinh chỉnh bộ lọc polka-dot `filter_road_marking` + mở rộng nhẹ UI mask che thanh `GUESS`/`© Google`.
     2. **H1 (GDINO Prompt-Split, 0 backbone mới):** H0 + tách prompt `T2` để kiểm chứng xem recall `building`/`sidewalk`/`tree` tăng được bao nhiêu mà không cần thêm model.
     3. **H2 (Hybrid Dense Fallback):** H0 + `Mask2Former (Mapillary Vistas)` (và đối chứng `OneFormer ADE20K`) chỉ điền vào `K_hard_unsegmented` với confidence/safety gate + chạy đầy đủ Stage 2 StreetCLIP XAI để đo diện tích `L/R` *thực tế sau XAI* và kiểm tra `0` rò rỉ trên `C08` (Sphinx/du khách), `D01` (biển hiệu), `B03` (bảo tàng), `D02` (đường đua F1).

---

## 11. Chỉ mục Artifact & Khả năng Tái lập

- **Interactive 12-View Gallery:** [index.html](index.html)
- **Cấu hình & Tái lập:** [configs/round11_1_experimental.json](../../configs/round11_1_experimental.json), [e1-config-audit.json](e1-config-audit.json), [reproducibility.json](reproducibility.json), [gpu-accounting.csv](gpu-accounting.csv)
- **Bảng dữ liệu CSV đầy đủ:**
  - E1: [e1-pipeline-funnel.csv](e1-pipeline-funnel.csv)
  - E2: [e2-per-slot.csv](e2-per-slot.csv), [e2-summary.csv](e2-summary.csv)
  - E3: [e3-unsegmented-components.csv](e3-unsegmented-components.csv), [e3-sampled-points.csv](e3-sampled-points.csv), [e3-point-annotations.csv](e3-point-annotations.csv), [e3-per-slot-estimates.csv](e3-per-slot-estimates.csv), [e3-summary-ht.csv](e3-summary-ht.csv)
  - E4: [e4-per-mask.csv](e4-per-mask.csv), [e4-per-hole.csv](e4-per-hole.csv), [e4-per-slot-summary.csv](e4-per-slot-summary.csv), [e4-focus-10slots.csv](e4-focus-10slots.csv)
  - E5: [e5-phrase-inventory.csv](e5-phrase-inventory.csv), [e5-taxonomy-recovery.csv](e5-taxonomy-recovery.csv)
  - E6: [e6-per-slot-recoverability.csv](e6-per-slot-recoverability.csv), [e6-summary-recoverability.csv](e6-summary-recoverability.csv)
  - E7 & Visual Review: [e7-shadow-unseg-attribution.csv](e7-shadow-unseg-attribution.csv), [e7-normal-cos-audit.csv](e7-normal-cos-audit.csv), [e7-cross-round-matrix.csv](e7-cross-round-matrix.csv), [visual-review.csv](visual-review.csv)
- **8 Biểu đồ khoa học:** [figures/](figures/) | **40 Diagnostic Boards:** [boards/](boards/) | **16 Native 1:1 Highlights:** [highlights/](highlights/) | **40 E3 Contact Sheets (480 điểm):** [e3_points/](e3_points/)
