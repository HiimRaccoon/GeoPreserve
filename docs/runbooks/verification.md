# Kiểm chứng Phase 4 trên UIT

Phạm vi là P07, P08 và T076. Đầu vào là Stage 0 lock SHA-256 `27d9977c375d9313439157d8d104384f5b060f09be40ede5de670347c612d587`, gồm 39.978 ảnh Train thật và 1.323 source ID duy nhất từ 2.377 slot. Fixture smoke ở hai kích thước lấy từ Train. Một lượt inference ở worker phải xác minh index theo revision và toàn bộ checksum trong model lock trước khi nạp model offline.

## Kiểm thử local

```text
python -m pytest tests/unit tests/integration -q
```

77 test đạt. Các lượt RED xác nhận thiếu adapter và pipeline, lỗi chấp nhận padding detector, lỗi audit mask/config và thiếu dữ liệu chi phí. Fixture tích hợp tạo split lock với 124 nhãn, kiểm thứ tự prototype, xác minh cả bộ artifact bằng CLI backend và phát hiện blob bị sửa.

GroundingDINO được resize ngoài processor để giữ đúng giới hạn 800/1333 và trả box ở kích thước ảnh gốc. Logit padding `-inf` của Transformers được phép, còn NaN, +inf và giá trị không hữu hạn của token đang dùng làm job thất bại. SAM 2.1 nhận box XYXY và trả logit đã chiếu về ảnh gốc. [GroundingDINO Transformers](https://huggingface.co/docs/transformers/v4.57.0/en/model_doc/grounding-dino) · [SAM 2 Transformers](https://huggingface.co/docs/transformers/v4.57.0/en/model_doc/sam2)

Cache depth lưu raw FP32 đúng kích thước gốc với mã hóa ngang XOR thuận nghịch và P2/P98. Cache StreetCLIP giữ riêng cosine thô, mask hiệu lực và đối chứng để có thể tính lại mức bằng chứng khi đổi ngưỡng. Mỗi vùng áp trần semantic và cờ chung trước khi áp trần riêng của B2/B3. Tỷ lệ giới hạn quyền ở báo cáo tính trên các vùng đã chấm, với tử số là vùng mà B2/B3 giảm quyền so với B1 trong ít nhất một mã A/B/C/D.

## Job UIT

| Job | Công việc |
|---|---|
| 482489 | P07 smoke hai kích thước |
| 482490 | P08 smoke hai kích thước, sau P07 |
| 482491 | GroundingDINO và SAM 2.1 trên unique slot sources |
| 482492 | Depth trên cùng unique slot sources |
| 482493, 482494 | Hai shard DINOv3 bao phủ toàn bộ Train thật |
| 482495 | Prototype và top 5 confuser sau hai shard DINOv3 |
| 482496, 482497 | Hai shard StreetCLIP sau segmentation và prototype |
| 482501 | Đối chiếu hash, model lock, vùng, cosine, độ phủ, thống kê và chi phí |

Hai smoke chạy trên H200 MIG 18 GB, cùng worker với cache model công khai của Phase 2. T076 có dependency thành công từ smoke. Chuỗi cũ 482482/482486 và job kiểm tra 482498 đã được thay thế khi còn chờ. Log ở `phase4/logs/` và registry ở `slurm/registry.sqlite`.

Chuỗi trên dùng dữ liệu trước UI Masking. Theo yêu cầu người dùng, cả mười job được hủy khi còn chờ. Accounting xác nhận elapsed bằng 0 cho cả chuỗi. T028, T032 và T076 vẫn mở. Chỉ lập chuỗi mới sau khi khóa dataset PNG đã che. Khi kiểm tra đạt, job cuối ghi shared manifest cùng báo cáo JSON về mask, confuser, điểm bằng chứng, cờ, quyền vùng và chi phí.

## UI Masking trước Phase 4

Đã khảo sát 18 ảnh, 9 ảnh mỗi kích thước, và xác minh checksum nguồn theo inventory đã khóa. Đường dẫn được nêu ban đầu không tồn tại trên UIT. Khảo sát dùng thư mục nguồn của Stage 0, có basename `Geo_LIFT_LT-Soups/data/cleaned_dataset`. Gốc tọa độ là góc trái trên.

| Nút | 1536×662, tâm hoặc trục | 1030×703, tâm hoặc trục | Bán kính (px) |
|---|---|---|---:|
| La bàn | (44, 406) | (44, 447) | 33,5 |
| Fullscreen | (44, 474) | (44, 515) | 21,5 |
| Report | (44, 530) | (44, 571) | 21,5 |
| Zoom | x=44, y=586–626 | x=44, y=627–667 | 21,5 |

Đã xuất sáu cặp PNG ở kích thước gốc, mỗi kích thước có một ảnh Train, một Validation và một Test. Vùng che mới gồm 9.580 pixel mỗi ảnh. Đã kiểm tra RGB `(128,128,128)` trên toàn bộ vùng đó và byte RGB trùng khớp trước/sau ở mọi pixel còn lại, kể cả vùng xám sẵn có. Bản preview trên UIT ở `artifacts/ui-masking-preview-v1/comparison/`. Người dùng đã duyệt mẫu ngày 22/12/2026. T083 chỉ đạt khi toàn bộ PNG và split lock mới được xác minh.
