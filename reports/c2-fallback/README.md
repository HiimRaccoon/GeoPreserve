# GeoCERA — Nguyên nhân Exposure Only và độ nhạy ngưỡng Inpaint với C2

**Covered scene chi phối fallback.** Ở ngưỡng 5%, **1.091/1.376 slot B3 fallback (79,29%)** có hợp mask cảnh có mái chiếm ít nhất 50% ảnh. Tắt riêng cổng này trong phép đối chứng khôi phục route cho **892 slot**. Hạ riêng ngưỡng Inpaint từ 5% xuống 1% khôi phục **45 slot B3**, gồm 24 Tail và 21 Medium.

## Phạm vi và phép đối chứng

- Job UIT `482664` hoàn tất trong **152 giây**, exit `0:0`, với 2 CPU và 8 GiB RAM. Mã chạy ở commit `e357251`. Mô phỏng C2 trên đủ **2.377 slot**, gồm **864 Tail** và **1.513 Medium**, từ **1.323 nguồn Train** UI-masked. PNG Train chỉ được đọc để tính độ sáng trước gain cho D. Job đọc cache Stage 1–2 và không tải model vào bộ nhớ, sinh ảnh hay train.
- Ngưỡng 5% khớp [mô phỏng C2 trước đó](../caution-routing/README.md) ở số slot thực thi A/B/C/D, Exposure Only, diện tích Inpaint và số pixel khác quyền cho cả ba nhóm. Sweep chỉ đổi `min_inpaint_fraction` từ 1% đến 5%. Giữ `min_edit_fraction = 5%`, T1, UI, cảnh có mái, độ sáng, kiểm tra latent, các quyền C2, mã yêu cầu, slot và seed. Dùng cùng thứ tự routing với báo cáo trước.
- **Dấu hiệu quan sát** đếm trên các slot fallback ở 5%. Một slot có thể xuất hiện ở nhiều dòng. “Inpaint đúng loại” là phần R với nhãn mà từng mã yêu cầu. “Semantic Prior có mặt” gộp trần ngữ nghĩa và phần pixel đích mất qua hình học. Các trần XAI, Caution và Uninformative có thể cùng tác động hoặc bị một trần khác che lấp.
- **Bỏ riêng một ràng buộc** đếm slot có ít nhất một mã khả thi sau khi chỉ bỏ ràng buộc đó. Riêng đối chứng bỏ ngưỡng Inpaint vẫn đòi ít nhất một pixel Inpaint đúng loại. Bỏ trần ngữ nghĩa chỉ xét mặt nạ đã có điểm và giữ loại vùng bắt buộc của từng mã. Dòng “giới hạn trên hình học” cho phép bổ sung pixel đích đã phát hiện nhưng chưa được chấm, ngoài UI/T1, với giả định lạc quan về XAI. Caution và Uninformative vẫn áp dụng cho pixel bổ sung. Đây là giới hạn trên cho phần hình học được thử.
- **Nguyên nhân chính** phân loại mỗi slot đúng một lần. Ưu tiên covered scene, rồi thiếu detection hoặc mask đích rỗng. Các slot còn lại được phân theo ràng buộc duy nhất có thể khôi phục route, nhiều ràng buộc có thể khôi phục riêng, hoặc chỉ khôi phục khi bỏ đồng thời các ràng buộc đã kiểm tra. Nhóm mà chỉ giới hạn trên hình học khôi phục được được ghi riêng. “Chỉ bỏ đồng thời” ở bảng đóng góp vẫn có thể bao gồm slot đã gán nguyên nhân chính là covered scene.

## Dấu hiệu trên các slot fallback ở 5%

Mỗi ô ghi số slot và tỷ lệ trên tổng fallback của biến thể. Mẫu số B1/B2/B3 lần lượt là **1.185 / 1.374 / 1.376 slot**. CSV có thêm tỷ lệ trên toàn bộ slot và tách riêng Tail/Medium. “Nguyên nhân khác” gồm mask đích rỗng, toàn bộ pixel đích bị bảo vệ, thiếu E, latent rỗng hoặc độ sáng chặn D.

| Dấu hiệu | B1 | B2 | B3 |
|---|---:|---:|---:|
| Thiếu cả bốn nhãn đích từ detector | 54 (4,56%) | 54 (3,93%) | 54 (3,92%) |
| Có detection nhưng mask đích rỗng | 0 (0,00%) | 0 (0,00%) | 0 (0,00%) |
| Toàn bộ pixel đích nằm trong vùng bảo vệ | 14 (1,18%) | 14 (1,02%) | 14 (1,02%) |
| Inpaint đúng loại <5% với mọi mã | 221 (18,65%) | 505 (36,75%) | 484 (35,17%) |
| Inpaint đúng loại bằng 0 với mọi mã | 88 (7,43%) | 341 (24,82%) | 349 (25,36%) |
| Semantic Prior có mặt | 1.050 (88,61%) | 1.235 (89,88%) | 1.232 (89,53%) |
| Mất pixel đích qua hình học Semantic Prior | 278 (23,46%) | 335 (24,38%) | 337 (24,49%) |
| Trần ngữ nghĩa có mặt | 1.049 (88,52%) | 1.234 (89,81%) | 1.231 (89,46%) |
| Trần XAI có mặt | 0 (0,00%) | 1.281 (93,23%) | 1.285 (93,39%) |
| Trần Caution có mặt | 125 (10,55%) | 147 (10,70%) | 152 (11,05%) |
| Trần Uninformative có mặt | 1 (0,08%) | 1 (0,07%) | 1 (0,07%) |
| Covered scene ≥50% | 1.091 (92,07%) | 1.091 (79,40%) | 1.091 (79,29%) |
| E <5% với mọi mã | 49 (4,14%) | 106 (7,71%) | 85 (6,18%) |
| Mask E rỗng ở latent với mọi mã | 18 (1,52%) | 40 (2,91%) | 31 (2,25%) |
| Độ sáng chặn D | 30 (2,53%) | 34 (2,47%) | 34 (2,47%) |
| Ít nhất một nguyên nhân khác | 87 (7,34%) | 145 (10,55%) | 127 (9,23%) |

## Nguyên nhân chính ở 5%

| Nguyên nhân chính | B1 | B2 | B3 |
|---|---:|---:|---:|
| Covered scene ≥50% | 1.091 (92,07%) | 1.091 (79,40%) | 1.091 (79,29%) |
| Thiếu cả bốn nhãn đích từ detector | 19 (1,60%) | 19 (1,38%) | 19 (1,38%) |
| Ngưỡng diện tích Inpaint | 47 (3,97%) | 32 (2,33%) | 32 (2,33%) |
| Trần Caution có mặt | 1 (0,08%) | 5 (0,36%) | 6 (0,44%) |
| Nhiều ràng buộc có thể cứu riêng | 11 (0,93%) | 65 (4,73%) | 65 (4,72%) |
| Chỉ khôi phục khi bỏ nhiều ràng buộc | 13 (1,10%) | 29 (2,11%) | 29 (2,11%) |
| Toàn bộ pixel đích nằm trong vùng bảo vệ | 3 (0,25%) | 3 (0,22%) | 3 (0,22%) |
| Trần XAI có mặt | 0 (0,00%) | 130 (9,46%) | 131 (9,52%) |

## Mức đóng góp khi bỏ từng ràng buộc

Mỗi ô ghi số slot được khôi phục route và tỷ lệ trên tổng fallback. Các cột có thể cùng tính một slot. Các phép bỏ riêng trần ngữ nghĩa trên mask đã chấm, Uninformative, ngưỡng E, latent và độ sáng D đều khôi phục **0 slot** khi giữ mọi ràng buộc còn lại. Kết quả bằng 0 vẫn được ghi đầy đủ trong CSV. Độ sáng chỉ chặn D, trong khi C dùng cùng yêu cầu hình học.

| Nhóm | Biến thể | Bỏ covered | Bỏ ngưỡng Inpaint | Bỏ XAI | Bỏ caution | Chỉ bỏ đồng thời | Giới hạn trên hình học |
|---|---|---:|---:|---:|---:|---:|---:|
| All | B1 | 964 (81,35%) | 58 (4,89%) | 0 (0,00%) | 12 (1,01%) | 90 (7,59%) | 11 (0,93%) |
| All | B2 | 869 (63,25%) | 86 (6,26%) | 189 (13,76%) | 28 (2,04%) | 201 (14,63%) | 13 (0,95%) |
| All | B3 | 892 (64,83%) | 80 (5,81%) | 191 (13,88%) | 29 (2,11%) | 178 (12,94%) | 12 (0,87%) |
| Tail | B1 | 304 (75,25%) | 32 (7,92%) | 0 (0,00%) | 8 (1,98%) | 36 (8,91%) | 4 (0,99%) |
| Tail | B2 | 256 (53,78%) | 52 (10,92%) | 72 (15,13%) | 16 (3,36%) | 88 (18,49%) | 4 (0,84%) |
| Tail | B3 | 272 (57,63%) | 48 (10,17%) | 68 (14,41%) | 16 (3,39%) | 72 (15,25%) | 4 (0,85%) |
| Medium | B1 | 660 (84,51%) | 26 (3,33%) | 0 (0,00%) | 4 (0,51%) | 54 (6,91%) | 7 (0,90%) |
| Medium | B2 | 613 (68,26%) | 34 (3,79%) | 117 (13,03%) | 12 (1,34%) | 113 (12,58%) | 9 (1,00%) |
| Medium | B3 | 620 (68,58%) | 32 (3,54%) | 123 (13,61%) | 13 (1,44%) | 106 (11,73%) | 8 (0,88%) |

Ở B3, trần XAI có mặt trên **1.285** slot fallback, nhưng chỉ bỏ XAI khôi phục được **191** slot. Chỉ bỏ Caution khôi phục **29** slot. Có **484** slot B3 thiếu diện tích Inpaint đúng loại ở mọi mã, gồm **349** slot có diện tích bằng 0. Các số này giải thích vì sao tần suất xuất hiện lớn hơn đóng góp đo được khi bỏ riêng.

## Sweep ngưỡng Inpaint

Tỷ lệ diffusion, Exposure Only và A/B/C/D tính trên mọi slot trong nhóm. Diện tích R được lấy trung bình trên từng slot. Fallback có R=0. Cột cuối chỉ tính trên các slot đủ điều kiện diffusion.

| Nhóm | Ngưỡng | Biến thể | Diffusion | Exposure Only | A | B | C | D | R mọi slot | R slot diffusion |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 1% | B1 | 1.232 (51,83%) | 1.145 (48,17%) | 374 (15,73%) | 134 (5,64%) | 367 (15,44%) | 357 (15,02%) | 13,22% | 25,51% |
| All | 1% | B2 | 1.046 (44,01%) | 1.331 (55,99%) | 302 (12,71%) | 104 (4,38%) | 320 (13,46%) | 320 (13,46%) | 9,44% | 21,45% |
| All | 1% | B3 | 1.046 (44,01%) | 1.331 (55,99%) | 303 (12,75%) | 103 (4,33%) | 321 (13,50%) | 319 (13,42%) | 9,62% | 21,85% |
| All | 2% | B1 | 1.223 (51,45%) | 1.154 (48,55%) | 370 (15,57%) | 129 (5,43%) | 368 (15,48%) | 356 (14,98%) | 13,22% | 25,69% |
| All | 2% | B2 | 1.041 (43,79%) | 1.336 (56,21%) | 300 (12,62%) | 101 (4,25%) | 322 (13,55%) | 318 (13,38%) | 9,44% | 21,55% |
| All | 2% | B3 | 1.030 (43,33%) | 1.347 (56,67%) | 300 (12,62%) | 97 (4,08%) | 318 (13,38%) | 315 (13,25%) | 9,61% | 22,18% |
| All | 3% | B1 | 1.206 (50,74%) | 1.171 (49,26%) | 365 (15,36%) | 126 (5,30%) | 363 (15,27%) | 352 (14,81%) | 13,21% | 26,03% |
| All | 3% | B2 | 1.019 (42,87%) | 1.358 (57,13%) | 293 (12,33%) | 99 (4,16%) | 315 (13,25%) | 312 (13,13%) | 9,42% | 21,97% |
| All | 3% | B3 | 1.015 (42,70%) | 1.362 (57,30%) | 296 (12,45%) | 94 (3,95%) | 313 (13,17%) | 312 (13,13%) | 9,60% | 22,48% |
| All | 4% | B1 | 1.196 (50,32%) | 1.181 (49,68%) | 360 (15,15%) | 124 (5,22%) | 363 (15,27%) | 349 (14,68%) | 13,21% | 26,25% |
| All | 4% | B2 | 1.007 (42,36%) | 1.370 (57,64%) | 287 (12,07%) | 99 (4,16%) | 311 (13,08%) | 310 (13,04%) | 9,41% | 22,22% |
| All | 4% | B3 | 1.004 (42,24%) | 1.373 (57,76%) | 293 (12,33%) | 93 (3,91%) | 311 (13,08%) | 307 (12,92%) | 9,58% | 22,69% |
| All | 5% | B1 | 1.192 (50,15%) | 1.185 (49,85%) | 358 (15,06%) | 121 (5,09%) | 364 (15,31%) | 349 (14,68%) | 13,20% | 26,32% |
| All | 5% | B2 | 1.003 (42,20%) | 1.374 (57,80%) | 286 (12,03%) | 98 (4,12%) | 309 (13,00%) | 310 (13,04%) | 9,40% | 22,29% |
| All | 5% | B3 | 1.001 (42,11%) | 1.376 (57,89%) | 292 (12,28%) | 92 (3,87%) | 310 (13,04%) | 307 (12,92%) | 9,57% | 22,74% |
| Tail | 1% | B1 | 480 (55,56%) | 384 (44,44%) | 142 (16,44%) | 52 (6,02%) | 152 (17,59%) | 134 (15,51%) | 13,29% | 23,93% |
| Tail | 1% | B2 | 412 (47,69%) | 452 (52,31%) | 116 (13,43%) | 39 (4,51%) | 134 (15,51%) | 123 (14,24%) | 9,67% | 20,28% |
| Tail | 1% | B3 | 416 (48,15%) | 448 (51,85%) | 114 (13,19%) | 40 (4,63%) | 138 (15,97%) | 124 (14,35%) | 9,92% | 20,59% |
| Tail | 2% | B1 | 480 (55,56%) | 384 (44,44%) | 143 (16,55%) | 49 (5,67%) | 153 (17,71%) | 135 (15,63%) | 13,29% | 23,93% |
| Tail | 2% | B2 | 412 (47,69%) | 452 (52,31%) | 116 (13,43%) | 38 (4,40%) | 135 (15,63%) | 123 (14,24%) | 9,67% | 20,28% |
| Tail | 2% | B3 | 408 (47,22%) | 456 (52,78%) | 114 (13,19%) | 37 (4,28%) | 135 (15,63%) | 122 (14,12%) | 9,90% | 20,96% |
| Tail | 3% | B1 | 468 (54,17%) | 396 (45,83%) | 139 (16,09%) | 47 (5,44%) | 149 (17,25%) | 133 (15,39%) | 13,26% | 24,47% |
| Tail | 3% | B2 | 396 (45,83%) | 468 (54,17%) | 110 (12,73%) | 37 (4,28%) | 130 (15,05%) | 119 (13,77%) | 9,62% | 20,99% |
| Tail | 3% | B3 | 400 (46,30%) | 464 (53,70%) | 112 (12,96%) | 35 (4,05%) | 132 (15,28%) | 121 (14,00%) | 9,88% | 21,33% |
| Tail | 4% | B1 | 460 (53,24%) | 404 (46,76%) | 136 (15,74%) | 48 (5,56%) | 146 (16,90%) | 130 (15,05%) | 13,24% | 24,86% |
| Tail | 4% | B2 | 388 (44,91%) | 476 (55,09%) | 107 (12,38%) | 38 (4,40%) | 127 (14,70%) | 116 (13,43%) | 9,60% | 21,38% |
| Tail | 4% | B3 | 392 (45,37%) | 472 (54,63%) | 110 (12,73%) | 35 (4,05%) | 129 (14,93%) | 118 (13,66%) | 9,84% | 21,69% |
| Tail | 5% | B1 | 460 (53,24%) | 404 (46,76%) | 136 (15,74%) | 47 (5,44%) | 147 (17,01%) | 130 (15,05%) | 13,24% | 24,86% |
| Tail | 5% | B2 | 388 (44,91%) | 476 (55,09%) | 107 (12,38%) | 37 (4,28%) | 128 (14,81%) | 116 (13,43%) | 9,60% | 21,38% |
| Tail | 5% | B3 | 392 (45,37%) | 472 (54,63%) | 110 (12,73%) | 35 (4,05%) | 129 (14,93%) | 118 (13,66%) | 9,84% | 21,69% |
| Medium | 1% | B1 | 752 (49,70%) | 761 (50,30%) | 232 (15,33%) | 82 (5,42%) | 215 (14,21%) | 223 (14,74%) | 13,18% | 26,52% |
| Medium | 1% | B2 | 634 (41,90%) | 879 (58,10%) | 186 (12,29%) | 65 (4,30%) | 186 (12,29%) | 197 (13,02%) | 9,31% | 22,22% |
| Medium | 1% | B3 | 630 (41,64%) | 883 (58,36%) | 189 (12,49%) | 63 (4,16%) | 183 (12,10%) | 195 (12,89%) | 9,45% | 22,69% |
| Medium | 2% | B1 | 743 (49,11%) | 770 (50,89%) | 227 (15,00%) | 80 (5,29%) | 215 (14,21%) | 221 (14,61%) | 13,18% | 26,84% |
| Medium | 2% | B2 | 629 (41,57%) | 884 (58,43%) | 184 (12,16%) | 63 (4,16%) | 187 (12,36%) | 195 (12,89%) | 9,31% | 22,38% |
| Medium | 2% | B3 | 622 (41,11%) | 891 (58,89%) | 186 (12,29%) | 60 (3,97%) | 183 (12,10%) | 193 (12,76%) | 9,44% | 22,97% |
| Medium | 3% | B1 | 738 (48,78%) | 775 (51,22%) | 226 (14,94%) | 79 (5,22%) | 214 (14,14%) | 219 (14,47%) | 13,18% | 27,02% |
| Medium | 3% | B2 | 623 (41,18%) | 890 (58,82%) | 183 (12,10%) | 62 (4,10%) | 185 (12,23%) | 193 (12,76%) | 9,30% | 22,59% |
| Medium | 3% | B3 | 615 (40,65%) | 898 (59,35%) | 184 (12,16%) | 59 (3,90%) | 181 (11,96%) | 191 (12,62%) | 9,44% | 23,23% |
| Medium | 4% | B1 | 736 (48,65%) | 777 (51,35%) | 224 (14,81%) | 76 (5,02%) | 217 (14,34%) | 219 (14,47%) | 13,19% | 27,11% |
| Medium | 4% | B2 | 619 (40,91%) | 894 (59,09%) | 180 (11,90%) | 61 (4,03%) | 184 (12,16%) | 194 (12,82%) | 9,30% | 22,74% |
| Medium | 4% | B3 | 612 (40,45%) | 901 (59,55%) | 183 (12,10%) | 58 (3,83%) | 182 (12,03%) | 189 (12,49%) | 9,43% | 23,32% |
| Medium | 5% | B1 | 732 (48,38%) | 781 (51,62%) | 222 (14,67%) | 74 (4,89%) | 217 (14,34%) | 219 (14,47%) | 13,18% | 27,24% |
| Medium | 5% | B2 | 615 (40,65%) | 898 (59,35%) | 179 (11,83%) | 61 (4,03%) | 181 (11,96%) | 194 (12,82%) | 9,29% | 22,86% |
| Medium | 5% | B3 | 609 (40,25%) | 904 (59,75%) | 182 (12,03%) | 57 (3,77%) | 181 (11,96%) | 189 (12,49%) | 9,42% | 23,41% |

## Tỷ lệ pixel khác quyền theo mã thực thi

Mẫu số là tổng pixel theo slot trong nhóm. Fallback được tính là Keep toàn ảnh vì ảnh dùng tham chiếu sau gain. Cột “Bất kỳ” đếm pixel khác quyền ở ít nhất một cặp biến thể.

| Nhóm | Ngưỡng | B1–B2 | B1–B3 | B2–B3 | Bất kỳ |
|---|---:|---:|---:|---:|---:|
| All | 1% | 7,58% | 7,05% | 6,43% | 10,25% |
| All | 2% | 7,52% | 7,07% | 6,41% | 10,23% |
| All | 3% | 7,53% | 7,06% | 6,34% | 10,21% |
| All | 4% | 7,51% | 7,04% | 6,35% | 10,19% |
| All | 5% | 7,50% | 7,02% | 6,33% | 10,18% |
| Tail | 1% | 7,65% | 6,85% | 6,47% | 10,15% |
| Tail | 2% | 7,65% | 7,09% | 6,46% | 10,31% |
| Tail | 3% | 7,66% | 7,03% | 6,26% | 10,24% |
| Tail | 4% | 7,61% | 6,96% | 6,24% | 10,17% |
| Tail | 5% | 7,61% | 6,96% | 6,24% | 10,17% |
| Medium | 1% | 7,54% | 7,16% | 6,41% | 10,30% |
| Medium | 2% | 7,45% | 7,06% | 6,39% | 10,19% |
| Medium | 3% | 7,46% | 7,08% | 6,38% | 10,20% |
| Medium | 4% | 7,45% | 7,08% | 6,41% | 10,21% |
| Medium | 5% | 7,43% | 7,06% | 6,38% | 10,18% |

Từ 5% xuống 1%, số slot được route sang diffusion tăng lần lượt **40 / 43 / 45** ở B1/B2/B3. Tỷ lệ B3 tăng từ **42,11% lên 44,01%**. Diện tích Inpaint trung bình trên các slot B3 được route sang diffusion giảm từ **22,74% xuống 21,85%**, vì tập đủ điều kiện thay đổi. Tỷ lệ pixel khác quyền ở ít nhất một cặp tăng từ **10,18% lên 10,25%**. C2 và sweep chỉ phục vụ diagnostic. Cấu hình chính thức vẫn dùng C0 và ngưỡng 5%.

## CSV và tái lập

- [fallback-attribution.csv](fallback-attribution.csv) có dấu hiệu, nguyên nhân chính, đóng góp riêng, tổ hợp cùng khôi phục được và đối chứng chung. Các tỷ lệ là số trên thang 0–1.
- [threshold-sensitivity.csv](threshold-sensitivity.csv) có 45 tổ hợp nhóm, ngưỡng và biến thể.
- [pixel-disagreement.csv](pixel-disagreement.csv) có 60 tổ hợp nhóm, ngưỡng và cặp biến thể.
- [Script mô phỏng](../../scripts/diagnose_fallback.py) dùng chung bộ xác minh checksum với diagnostic trước. Shared manifest có SHA-256 `60d9d433b84a02060f2c451090c39dd5a2ce29ddcd812b5610dc2d04cc512abc`. Slot manifest có SHA-256 `474d7f99d31fa09849ae37b7c59c6679bf3942af5299d237929f9a0dadb76e53`.
