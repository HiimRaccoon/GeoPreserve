# GeoCERA — Mô phỏng routing với ba chính sách Caution Flag

**Đề xuất C2 cho vòng xác nhận tiếp theo.** Với B3, C2 tăng số slot mưa từ **27 (1,14%)** lên **92 (3,87%)** và hạ Exposure Only từ **61,25%** xuống **57,89%**. C2 tiếp tục giới hạn Inpaint đường và vỉa hè khi margin không dương. Cấu hình chính thức vẫn dùng C0 trong lúc chờ review.

## Phạm vi và cách tính

- Job UIT `482662` hoàn tất với exit `0:0` sau 142 giây, cấp 2 CPU và 8 GiB RAM, không cấp GPU. Mã chạy ở commit `7da1420`. Đọc dữ liệu Stage 1–2 đã khóa và chỉ mở PNG Train để tính median `Y′` trước gain cho D. Job không khởi tạo model, sinh ảnh hay huấn luyện.
- Mỗi policy và biến thể dùng đủ **2.377 slot, 1.323 nguồn Train**. Tail gồm **864 slot, 216 nguồn**. Medium gồm **1.513 slot, 1.107 nguồn**. Dùng nguyên requested condition, hoán vị nguồn và noise seed trong slot lock. Toàn bộ slot có yêu cầu A/B/C/D lần lượt **597 / 596 / 594 / 590**.
- Mặt nạ quyền được dựng từ các vùng hiệu lực đã chấm ở Stage 2. Giữ T1, UI, vùng cấm và Uninformative Flag. Khi các vùng giao nhau, chọn quyền thấp nhất. Giữ kiểm tra diện tích theo loại vùng, tỷ lệ cảnh có mái và điều kiện sáng D. Kiểm tra mask sửa còn pixel khi lấy mẫu nearest ở latent stride 8, sau zero-pad phải và dưới như adapter hiện tại.
- Mỗi nguồn xét slot theo `slot_index`. Ưu tiên mã yêu cầu khả thi. Khi phải đổi mã, duyệt từ vị trí liền sau mã yêu cầu, vòng lại theo `condition_order` đã khóa và ưu tiên mã khả thi chưa thực thi cho nguồn đó. Exposure Only được chọn khi cả bốn mã đều không khả thi. Mô phỏng chỉ xét khả thi trước sinh. Các cột không đánh giá gain hoặc chất lượng ảnh đầu ra. [Quy tắc routing V.1–V.3](../../GeoCERA_Architecture_Pipeline_VI.md#v-stage-3--evidence-guided-diffusion-inpainting)
- Tỷ lệ executed condition và Exposure Only lấy tổng slot của nhóm làm mẫu số. Diện tích K/L/R là trung bình phần diện tích trên mỗi slot. Exposure Only được tính K=100%, L=R=0% vì toàn ảnh lấy từ tham chiếu sau gain. CSV cũng cho trung bình riêng trên các slot diffusion dự kiến. Nguồn đủ điều kiện mưa là nguồn duy nhất qua kiểm tra B, bất kể mã được yêu cầu hay thực thi.
- Tỷ lệ pixel khác quyền lấy tổng pixel theo slot làm mẫu số. Cột “Bất kỳ” đếm pixel có ít nhất một cặp biến thể khác quyền. Bảng chính dùng mã thực thi riêng của từng biến thể, gồm cả fallback. CSV có thêm phép so tại cùng mã yêu cầu để tách phần khác quyền khỏi hiệu ứng đổi mã.

| Policy | Khi đường và vỉa hè chịu trần do caution |
|---|---|
| C0 | Dùng nguyên quyền theo vùng đã khóa ở Phase 4. |
| C1 | B1 dùng nguyên C0. Với B2/B3 ở B/C/D, bỏ trần do caution trên vùng có `u ≤ 0,25`, đủ ít nhất bốn đối chứng và đạt ngưỡng diện tích của Phase 4. |
| C2 | Giữ trần Light only do caution khi margin `≤ 0`. Ở margin dương, top-1 mismatch và weak confuser không hạ thêm quyền. Quy tắc áp dụng cho B1/B2/B3. |

## Kết quả executed condition

Mỗi ô ghi số slot và tỷ lệ trong nhóm. B là mưa nhẹ. A là âm u, C là chạng vạng và D là cảnh đêm.

| Nhóm | Policy | Biến thể | A | B | C | D | Exposure Only |
|---|---|---|---:|---:|---:|---:|---:|
| All | C0 | B1 | 381 (16,03%) | 40 (1,68%) | 372 (15,65%) | 363 (15,27%) | 1.221 (51,37%) |
| All | C0 | B2 | 297 (12,49%) | 31 (1,30%) | 298 (12,54%) | 294 (12,37%) | 1.457 (61,30%) |
| All | C0 | B3 | 302 (12,71%) | 27 (1,14%) | 294 (12,37%) | 298 (12,54%) | 1.456 (61,25%) |
| All | C1 | B1 | 381 (16,03%) | 40 (1,68%) | 372 (15,65%) | 363 (15,27%) | 1.221 (51,37%) |
| All | C1 | B2 | 284 (11,95%) | 115 (4,84%) | 303 (12,75%) | 313 (13,17%) | 1.362 (57,30%) |
| All | C1 | B3 | 290 (12,20%) | 107 (4,50%) | 312 (13,13%) | 308 (12,96%) | 1.360 (57,21%) |
| All | C2 | B1 | 358 (15,06%) | 121 (5,09%) | 364 (15,31%) | 349 (14,68%) | 1.185 (49,85%) |
| All | C2 | B2 | 286 (12,03%) | 98 (4,12%) | 309 (13,00%) | 310 (13,04%) | 1.374 (57,80%) |
| All | C2 | B3 | 292 (12,28%) | 92 (3,87%) | 310 (13,04%) | 307 (12,92%) | 1.376 (57,89%) |
| Tail | C0 | B1 | 143 (16,55%) | 21 (2,43%) | 153 (17,71%) | 131 (15,16%) | 416 (48,15%) |
| Tail | C0 | B2 | 112 (12,96%) | 15 (1,74%) | 128 (14,81%) | 109 (12,62%) | 500 (57,87%) |
| Tail | C0 | B3 | 115 (13,31%) | 14 (1,62%) | 126 (14,58%) | 113 (13,08%) | 496 (57,41%) |
| Tail | C1 | B1 | 143 (16,55%) | 21 (2,43%) | 153 (17,71%) | 131 (15,16%) | 416 (48,15%) |
| Tail | C1 | B2 | 107 (12,38%) | 43 (4,98%) | 131 (15,16%) | 119 (13,77%) | 464 (53,70%) |
| Tail | C1 | B3 | 109 (12,62%) | 44 (5,09%) | 130 (15,05%) | 121 (14,00%) | 460 (53,24%) |
| Tail | C2 | B1 | 136 (15,74%) | 47 (5,44%) | 147 (17,01%) | 130 (15,05%) | 404 (46,76%) |
| Tail | C2 | B2 | 107 (12,38%) | 37 (4,28%) | 128 (14,81%) | 116 (13,43%) | 476 (55,09%) |
| Tail | C2 | B3 | 110 (12,73%) | 35 (4,05%) | 129 (14,93%) | 118 (13,66%) | 472 (54,63%) |
| Medium | C0 | B1 | 238 (15,73%) | 19 (1,26%) | 219 (14,47%) | 232 (15,33%) | 805 (53,21%) |
| Medium | C0 | B2 | 185 (12,23%) | 16 (1,06%) | 170 (11,24%) | 185 (12,23%) | 957 (63,25%) |
| Medium | C0 | B3 | 187 (12,36%) | 13 (0,86%) | 168 (11,10%) | 185 (12,23%) | 960 (63,45%) |
| Medium | C1 | B1 | 238 (15,73%) | 19 (1,26%) | 219 (14,47%) | 232 (15,33%) | 805 (53,21%) |
| Medium | C1 | B2 | 177 (11,70%) | 72 (4,76%) | 172 (11,37%) | 194 (12,82%) | 898 (59,35%) |
| Medium | C1 | B3 | 181 (11,96%) | 63 (4,16%) | 182 (12,03%) | 187 (12,36%) | 900 (59,48%) |
| Medium | C2 | B1 | 222 (14,67%) | 74 (4,89%) | 217 (14,34%) | 219 (14,47%) | 781 (51,62%) |
| Medium | C2 | B2 | 179 (11,83%) | 61 (4,03%) | 181 (11,96%) | 194 (12,82%) | 898 (59,35%) |
| Medium | C2 | B3 | 182 (12,03%) | 57 (3,77%) | 181 (11,96%) | 189 (12,49%) | 904 (59,75%) |

## Ma trận requested → executed

Các cột là mã yêu cầu. Mỗi ô là một hàng của ma trận theo thứ tự **A / B / C / D / Exposure Only**. CSV có cả tỷ lệ theo tổng yêu cầu của từng hàng.

| Nhóm | Policy | Biến thể | Yêu cầu A | Yêu cầu B | Yêu cầu C | Yêu cầu D |
|---|---|---|---|---|---|---|
| All | C0 | B1 | 290 / 0 / 1 / 1 / 305 | 91 / 40 / 87 / 67 / 311 | 0 / 0 / 283 / 0 / 311 | 0 / 0 / 1 / 295 / 294 |
| All | C0 | B2 | 228 / 2 / 4 / 4 / 359 | 69 / 29 / 73 / 55 / 370 | 0 / 0 / 221 / 0 / 373 | 0 / 0 / 0 / 235 / 355 |
| All | C0 | B3 | 228 / 0 / 3 / 4 / 362 | 74 / 27 / 69 / 55 / 371 | 0 / 0 / 222 / 0 / 372 | 0 / 0 / 0 / 239 / 351 |
| All | C1 | B1 | 290 / 0 / 1 / 1 / 305 | 91 / 40 / 87 / 67 / 311 | 0 / 0 / 283 / 0 / 311 | 0 / 0 / 1 / 295 / 294 |
| All | C1 | B2 | 228 / 8 / 10 / 11 / 340 | 56 / 107 / 50 / 42 / 341 | 0 / 0 / 243 / 0 / 351 | 0 / 0 / 0 / 260 / 330 |
| All | C1 | B3 | 228 / 7 / 12 / 8 / 342 | 62 / 100 / 54 / 40 / 340 | 0 / 0 / 246 / 0 / 348 | 0 / 0 / 0 / 260 / 330 |
| All | C2 | B1 | 290 / 4 / 4 / 2 / 297 | 68 / 117 / 66 / 44 / 301 | 0 / 0 / 293 / 0 / 301 | 0 / 0 / 1 / 303 / 286 |
| All | C2 | B2 | 228 / 7 / 9 / 11 / 342 | 58 / 91 / 58 / 42 / 347 | 0 / 0 / 242 / 0 / 352 | 0 / 0 / 0 / 257 / 333 |
| All | C2 | B3 | 228 / 6 / 12 / 8 / 343 | 64 / 86 / 57 / 42 / 347 | 0 / 0 / 241 / 0 / 353 | 0 / 0 / 0 / 257 / 333 |
| Tail | C0 | B1 | 112 / 0 / 0 / 0 / 104 | 31 / 21 / 40 / 20 / 104 | 0 / 0 / 112 / 0 / 104 | 0 / 0 / 1 / 111 / 104 |
| Tail | C0 | B2 | 87 / 1 / 2 / 1 / 125 | 25 / 14 / 35 / 17 / 125 | 0 / 0 / 91 / 0 / 125 | 0 / 0 / 0 / 91 / 125 |
| Tail | C0 | B3 | 87 / 0 / 2 / 3 / 124 | 28 / 14 / 32 / 18 / 124 | 0 / 0 / 92 / 0 / 124 | 0 / 0 / 0 / 92 / 124 |
| Tail | C1 | B1 | 112 / 0 / 0 / 0 / 104 | 31 / 21 / 40 / 20 / 104 | 0 / 0 / 112 / 0 / 104 | 0 / 0 / 1 / 111 / 104 |
| Tail | C1 | B2 | 87 / 5 / 5 / 3 / 116 | 20 / 38 / 26 / 16 / 116 | 0 / 0 / 100 / 0 / 116 | 0 / 0 / 0 / 100 / 116 |
| Tail | C1 | B3 | 87 / 5 / 5 / 4 / 115 | 22 / 39 / 24 / 16 / 115 | 0 / 0 / 101 / 0 / 115 | 0 / 0 / 0 / 101 / 115 |
| Tail | C2 | B1 | 112 / 3 / 0 / 0 / 101 | 24 / 44 / 31 / 16 / 101 | 0 / 0 / 115 / 0 / 101 | 0 / 0 / 1 / 114 / 101 |
| Tail | C2 | B2 | 87 / 4 / 3 / 3 / 119 | 20 / 33 / 28 / 16 / 119 | 0 / 0 / 97 / 0 / 119 | 0 / 0 / 0 / 97 / 119 |
| Tail | C2 | B3 | 87 / 3 / 4 / 4 / 118 | 23 / 32 / 27 / 16 / 118 | 0 / 0 / 98 / 0 / 118 | 0 / 0 / 0 / 98 / 118 |
| Medium | C0 | B1 | 178 / 0 / 1 / 1 / 201 | 60 / 19 / 47 / 47 / 207 | 0 / 0 / 171 / 0 / 207 | 0 / 0 / 0 / 184 / 190 |
| Medium | C0 | B2 | 141 / 1 / 2 / 3 / 234 | 44 / 15 / 38 / 38 / 245 | 0 / 0 / 130 / 0 / 248 | 0 / 0 / 0 / 144 / 230 |
| Medium | C0 | B3 | 141 / 0 / 1 / 1 / 238 | 46 / 13 / 37 / 37 / 247 | 0 / 0 / 130 / 0 / 248 | 0 / 0 / 0 / 147 / 227 |
| Medium | C1 | B1 | 178 / 0 / 1 / 1 / 201 | 60 / 19 / 47 / 47 / 207 | 0 / 0 / 171 / 0 / 207 | 0 / 0 / 0 / 184 / 190 |
| Medium | C1 | B2 | 141 / 3 / 5 / 8 / 224 | 36 / 69 / 24 / 26 / 225 | 0 / 0 / 143 / 0 / 235 | 0 / 0 / 0 / 160 / 214 |
| Medium | C1 | B3 | 141 / 2 / 7 / 4 / 227 | 40 / 61 / 30 / 24 / 225 | 0 / 0 / 145 / 0 / 233 | 0 / 0 / 0 / 159 / 215 |
| Medium | C2 | B1 | 178 / 1 / 4 / 2 / 196 | 44 / 73 / 35 / 28 / 200 | 0 / 0 / 178 / 0 / 200 | 0 / 0 / 0 / 189 / 185 |
| Medium | C2 | B2 | 141 / 3 / 6 / 8 / 223 | 38 / 58 / 30 / 26 / 228 | 0 / 0 / 145 / 0 / 233 | 0 / 0 / 0 / 160 / 214 |
| Medium | C2 | B3 | 141 / 3 / 8 / 4 / 225 | 41 / 54 / 30 / 26 / 229 | 0 / 0 / 143 / 0 / 235 | 0 / 0 / 0 / 159 / 215 |

## Diện tích quyền và số nguồn đủ điều kiện mưa

| Nhóm | Policy | Biến thể | Keep | Light only | Inpaint | Nguồn đủ điều kiện B |
|---|---|---|---:|---:|---:|---:|
| All | C0 | B1 | 77,93% | 10,47% | 11,60% | 94/1.323 |
| All | C0 | B2 | 84,78% | 7,11% | 8,10% | 66/1.323 |
| All | C0 | B3 | 84,17% | 7,50% | 8,32% | 54/1.323 |
| All | C1 | B1 | 77,93% | 10,47% | 11,60% | 94/1.323 |
| All | C1 | B2 | 83,40% | 6,98% | 9,63% | 217/1.323 |
| All | C1 | B3 | 82,78% | 7,43% | 9,79% | 196/1.323 |
| All | C2 | B1 | 77,33% | 9,47% | 13,20% | 269/1.323 |
| All | C2 | B2 | 83,53% | 7,06% | 9,40% | 195/1.323 |
| All | C2 | B3 | 82,98% | 7,44% | 9,57% | 175/1.323 |
| Tail | C0 | B1 | 77,11% | 10,79% | 12,10% | 21/216 |
| Tail | C0 | B2 | 83,82% | 7,55% | 8,63% | 14/216 |
| Tail | C0 | B3 | 82,97% | 8,08% | 8,95% | 14/216 |
| Tail | C1 | B1 | 77,11% | 10,79% | 12,10% | 21/216 |
| Tail | C1 | B2 | 82,55% | 7,49% | 9,95% | 38/216 |
| Tail | C1 | B3 | 81,78% | 7,91% | 10,31% | 39/216 |
| Tail | C2 | B1 | 76,71% | 10,06% | 13,24% | 44/216 |
| Tail | C2 | B2 | 83,02% | 7,38% | 9,60% | 33/216 |
| Tail | C2 | B3 | 82,25% | 7,91% | 9,84% | 32/216 |
| Medium | C0 | B1 | 78,40% | 10,29% | 11,31% | 73/1.107 |
| Medium | C0 | B2 | 85,33% | 6,86% | 7,80% | 52/1.107 |
| Medium | C0 | B3 | 84,86% | 7,18% | 7,97% | 40/1.107 |
| Medium | C1 | B1 | 78,40% | 10,29% | 11,31% | 73/1.107 |
| Medium | C1 | B2 | 83,88% | 6,68% | 9,44% | 179/1.107 |
| Medium | C1 | B3 | 83,35% | 7,16% | 9,49% | 157/1.107 |
| Medium | C2 | B1 | 77,68% | 9,14% | 13,18% | 225/1.107 |
| Medium | C2 | B2 | 83,82% | 6,88% | 9,29% | 162/1.107 |
| Medium | C2 | B3 | 83,40% | 7,17% | 9,42% | 143/1.107 |

## Tỷ lệ pixel khác quyền sau routing

| Nhóm | Policy | B1–B2 | B1–B3 | B2–B3 | Bất kỳ |
|---|---|---:|---:|---:|---:|
| All | C0 | 7,82% | 7,29% | 6,14% | 10,45% |
| All | C1 | 8,81% | 8,30% | 6,48% | 11,43% |
| All | C2 | 7,50% | 7,02% | 6,33% | 10,18% |
| Tail | C0 | 7,84% | 7,13% | 6,10% | 10,33% |
| Tail | C1 | 8,67% | 8,01% | 6,07% | 11,10% |
| Tail | C2 | 7,61% | 6,96% | 6,24% | 10,17% |
| Medium | C0 | 7,80% | 7,38% | 6,17% | 10,52% |
| Medium | C1 | 8,89% | 8,47% | 6,72% | 11,62% |
| Medium | C2 | 7,43% | 7,06% | 6,38% | 10,18% |

## Nhận xét và đề xuất

- **C0 — Original.** Giữ trần Light only cho đường và vỉa hè khi có bất kỳ lý do caution nào. Đây là mốc bảo thủ nhất về độ phủ mưa. Với B3, chỉ **27/596** yêu cầu mưa giữ được mã B, **54/1.323** nguồn đủ điều kiện mưa và **1.456/2.377** slot đi sang Exposure Only.
- **C1 — Soft Caution.** B1 khớp C0 ở mọi thống kê. Nới theo bằng chứng từng vùng giúp B3 có **107 slot mưa**, **196 nguồn đủ điều kiện** và **1.360 fallback**, tốt nhất trong ba policy xét riêng độ phủ B3. Tuy nhiên, **25/107** slot mưa B3 và **26/115** slot mưa B2 đến từ nguồn có margin không dương. Tỷ lệ pixel khác quyền ở ít nhất một cặp biến thể tăng lên **11,43%**, so với **10,45%** ở C0. C1 phù hợp nếu ưu tiên giữ nguyên B1 và ưu tiên độ phủ mưa, với đánh đổi là chấp nhận trường hợp margin không dương có bằng chứng vùng yếu.
- **C2 — Hierarchical Caution.** Cùng quy tắc cấp ảnh cho B1/B2/B3 và vẫn giữ giới hạn theo bằng chứng vùng ở B2/B3. B3 có **92 slot mưa**, trong đó **86/596** yêu cầu B giữ mã B, với **175 nguồn đủ điều kiện** và **1.376 fallback**. Tất cả slot mưa B2/B3 có margin dương. B1 cũng đổi route, với **121 slot mưa** so với **40** ở C0. Tỷ lệ pixel khác quyền ở ít nhất một cặp giảm còn **10,18%**.
- **Đề xuất C2 để review.** So với C1, C2 mất **15 slot mưa B3** và có thêm **16 fallback**, đổi lại giữ nguyên giới hạn khi ảnh nguồn có margin không dương và dùng cùng chính sách caution cho cả ba ablation. Trên B3, mức giảm fallback so với C0 xuất hiện ở cả Tail (**496 → 472**) và Medium (**960 → 904**). Nếu chọn C2, cần chốt cùng policy cho B1–B3 trước khi chạy pilot. Các kết quả hiện tại đo khả thi routing và diện tích quyền, chưa đo chất lượng cảnh mưa hay F1.

## Dữ liệu và tái lập

- [routing-summary.csv](routing-summary.csv) có số lượng, tỷ lệ, diện tích và số nguồn mưa theo nhóm/policy/biến thể. Các cột `nonpositive_margin` tách riêng nguồn khả thi và slot mưa thực thi có margin không dương.
- [requested-to-executed.csv](requested-to-executed.csv) chứa 540 ô chuyển mã.
- [pixel-disagreement.csv](pixel-disagreement.csv) chứa 72 hàng cho các cặp và cột bất kỳ, theo mã thực thi và theo cùng mã yêu cầu. Các tỷ lệ trong CSV nằm trên thang 0–1.
- [Script tái lập](../../scripts/diagnose_caution.py) xác minh completion marker, checksum của shared manifest, split và slot lock, model lock, cấu hình, và hash từng blob được đọc. Đã kiểm tra độc lập tổng các hàng ma trận, đối chiếu cộng gộp Tail/Medium và xác nhận B1 C0/C1 trùng nhau.

| Đầu vào khóa | SHA-256 |
|---|---|
| Split lock UI-masked | `057e29c0a7185f8a7346496f0be854e4ff60b51625fe0f813baccde06f98ae82` |
| Slot plan | `474d7f99d31fa09849ae37b7c59c6679bf3942af5299d237929f9a0dadb76e53` |
| Shared manifest Phase 4 | `60d9d433b84a02060f2c451090c39dd5a2ce29ddcd812b5610dc2d04cc512abc` |
| Model lock | `4b53e188973bdbbf188920a4971dece1e11777bef724db2e041d137501baa29d` |
