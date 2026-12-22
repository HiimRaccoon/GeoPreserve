# GeoCERA — Phase 4 sau khi chốt C2 và sửa mask vạch đường

Đã kiểm chứng shared manifest mới trên UIT và mô phỏng đủ **2.377 slot** cho mỗi nhánh. C2 chỉ áp giới hạn caution khi margin không dương. Hai ngưỡng Edit và Inpaint giữ 5%. Covered Scene vẫn ghi phục vụ chẩn đoán, không được dùng làm cổng routing.

## Routing trước và sau khi sửa T1

Hai phía đều dùng C2, hai ngưỡng 5% và tắt Covered Scene để đo riêng tác động của bản sửa. Tổng slot là 2.377, gồm 864 Tail và 1.513 Medium. Tỷ lệ trong cột Exposure Only là tỷ lệ sau sửa trên toàn bộ slot của nhóm.

| Nhóm | Nhánh | A | B · mưa | C | D | Exposure Only |
|---|---|---:|---:|---:|---:|---:|
| All | B1 | 650 → 615 | 202 → 331 | 668 → 642 | 636 → 608 | 221 → 181 (7,61%) |
| All | B2 | 555 → 533 | 163 → 261 | 582 → 586 | 572 → 576 | 505 → 421 (17,71%) |
| All | B3 | 569 → 548 | 155 → 249 | 590 → 580 | 579 → 580 | 484 → 420 (17,67%) |
| Tail | B1 | 220 → 206 | 74 → 124 | 244 → 236 | 226 → 218 | 100 → 80 (9,26%) |
| Tail | B2 | 179 → 171 | 60 → 100 | 209 → 214 | 196 → 203 | 220 → 176 (20,37%) |
| Tail | B3 | 187 → 177 | 58 → 90 | 213 → 209 | 206 → 204 | 200 → 184 (21,30%) |
| Medium | B1 | 430 → 409 | 128 → 207 | 424 → 406 | 410 → 390 | 121 → 101 (6,68%) |
| Medium | B2 | 376 → 362 | 103 → 161 | 373 → 372 | 376 → 373 | 285 → 245 (16,19%) |
| Medium | B3 | 382 → 371 | 97 → 159 | 377 → 371 | 373 → 376 | 284 → 236 (15,60%) |

B3 tăng từ **1.893 lên 1.957 slot** đủ điều kiện diffusion. Trong đó có thêm 16 slot Tail và 48 slot Medium. Số slot mưa tăng **94** vì một số slot đã đủ điều kiện diffusion chuyển sang B từ mã khác. [CSV routing](routing.csv)

## Quan sát vạch và quyền chỉnh sửa

- **S14 Bhutan.** Phần đường/vỉa hè vào XAI tăng từ **1,58% lên 9,55% ảnh**. B3 với slot `13:34` chuyển từ Exposure Only sang chạng vạng C, Inpaint **9,55%**. Phần lớn đường đã được mở. Vài điểm có tương phản cao và lớp chỉ đường trên ảnh vẫn được giữ. [PNG S14](S14-before-after.png)
- **S24 Faroe Islands.** Phần đường/vỉa hè vào XAI tăng từ **0,00128% lên 4,29% ảnh**. B3 ở slot `33:8` vẫn route C. Inpaint toàn ảnh tăng từ **16,68% lên 20,97%**. Vạch tim đường và hai vạch mép nhìn thấy vẫn nằm trong phần Keep. Một số điểm trên nhựa đường cũng còn bị giữ vì bộ lọc bắt chi tiết tương phản cao. [PNG S24](S24-before-after.png)
- Trên toàn bộ 1.323 nguồn, diện tích đường/vỉa hè trung bình vào XAI tăng từ **7,54% lên 10,13% ảnh**. Có 432 nguồn tăng, 557 giảm và 334 giữ nguyên. Trong 557 nguồn giảm có 407 nguồn giảm ít nhất một điểm phần trăm. Các lượt phát hiện vạch riêng tạo thêm vùng bảo vệ. Chưa có mặt nạ vạch gán nhãn trên toàn tập để đo độ chính xác của riêng nhóm giảm. [CSV theo nguồn](sources.csv)

Mỗi PNG có hàng trên trước sửa và hàng dưới sau sửa. Từ trái qua phải là ứng viên T1 liên quan đến vạch, đường/vỉa hè vào XAI, và quyền B3 sau routing. Đỏ giữ, vàng chỉ đổi sáng, xanh inpaint. [CSV hai mẫu](examples.csv)

## Cache và kiểm chứng UIT

- Bộ lọc xét mask T1 liên quan đến vạch khi vùng giao chiếm ít nhất 50% mask ứng viên và 50% hợp mặt đường/vỉa hè T2. Ở phần giao, giữ pixel có dấu hiệu sơn trắng/vàng và tương phản cục bộ. Các nhãn T1 khác, vùng UI và unknown không thuộc nhánh này giữ quy tắc cũ. Giới hạn của phép lọc gồm vạch bạc màu và nhiễu sáng trên nhựa đường. Kết quả quan sát ở S14/S24 không chứng minh độ phủ vạch cho toàn tập.
- Tái sử dụng depth, 39.978 embedding và prototype đã khóa. Trong lượt cập nhật XAI, giữ cosine/đối chứng của **12.237 vùng** khớp ID và byte mask, chấm mới **1.405 vùng**. Khi phát hiện lượt bị hủy để lại 43 cache cùng khóa, nâng khóa cache, kiểm đủ 1.280 blob thuộc lượt đúng và cập nhật riêng 43 nguồn. Hai job XAI cuối xác nhận cả **1.323** cache raw/calibration đều khớp đầu vào đã làm mới.
- Job kiểm chứng **482714** và mô phỏng **482715** đều exit `0:0`. Shared manifest mới trên UIT là `artifacts/shared/runs/c2-markings-checked-09fdfda72c90/shared-manifest.jsonl`, SHA-256 `6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233`. Kiểm đủ 1.323 nguồn và **13.642 vùng bằng chứng**. Hai grid PNG 2.400×1.000 và ba CSV đã được đối chiếu với kết quả trên UIT.
- Lượt cập nhật này dùng **1,136 MIG-device-hours** theo cấp phát Slurm, gồm lượt bị hủy đã chạy 80 giây. Số này loại chi phí lịch sử của embedding và depth dùng lại. Bộ test local **116 đạt**, 13 test GPU skip. Không chạy sinh ảnh hoặc classifier. Dừng trước Phase 5.
