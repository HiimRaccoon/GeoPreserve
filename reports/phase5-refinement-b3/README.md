# GeoCERA Phase 5 — Thí nghiệm đối chứng G1, G2 và G4

[Gallery 40 nguồn](index.html) · [Mean, std và paired delta](summary.csv) · [Số đo từng slot](per-slot.csv) · [Ghi chú xem ảnh](visual-review.csv)

## Thiết kế

Điểm xuất phát G0 là 40 slot B3 đã khóa ở lượt chẩn đoán trước, với SHA-256 `ea2a1fba73da9628db641eee4f6bcfeb2e5588e4d5a9ee59dfe7004a78df681a`. Mỗi mã thực thi A/B/C/D có 5 Tail và 5 Medium. Mọi phép so sánh ghép đúng source, slot, noise seed, mã thực thi, gain, mask K/L/R và depth của G0. Cùng SD1.5 Inpainting, ControlNet Depth, DPM-Solver++ 50 bước, CFG, C2, compositing và kích thước gốc được dùng trong cả ba đối chứng. G0 được đọc từ artifact hiện có. [Mẫu G0 đã khóa](../phase5-qualitative-b3/sample.jsonl)

| Biến thể | Thành phần thay đổi so với G0 | A | B | C | D |
| --- | --- | ---: | ---: | ---: | ---: |
| G1 | Prompt điều kiện và negative bổ sung, số token dương/âm | 56/49 | 62/58 | 59/55 | 59/59 |
| G2 | Strength và số bước thực thi | 0,80 / 40 | 0,78 / 39 | 0,82 / 41 | 0,86 / 43 |
| G4 | ControlNet depth scale | 0,65 | 0,80 | 0,70 | 0,80 |

Các token G1 tính cả token đặc biệt của tokenizer SD1.5. Kiểm tra từng chuỗi với giới hạn 77 token trước khi sinh. Mỗi biến thể có thư mục cache và output riêng. Mỗi lượt sinh chỉ thay đổi một thành phần so với G0.

Job token `482839`, 12 tác vụ sinh và đo `482840_0`–`482840_11`, cùng bốn tác vụ dựng gallery `482842_0`–`482842_3` trên UIT đều hoàn tất với exit 0. Có đúng 120 lượt sinh mới. Cả 12 tác vụ GPU dùng H200 MIG 18 GB, cùng profile với G0. Tổng thời gian cấp phát GPU là 3.619 giây, tương đương 1,005 MIG-device-hour, gồm sinh và tính metric.

## Cách đọc số đo

LPIPS-Alex dùng cùng tiền xử lý của Phase 5. Báo riêng bốn cặp Original–Synthetic, T–Synthetic, Proposal–Synthetic và G0–Variant. DINOv3 cosine và depth consistency so với ảnh Train gốc. Keep pixel error đo byte RGB tối đa giữa Synthetic và T trong K. T dùng đúng gain B3 của slot.

Số liệu tổng hợp gồm trung bình, độ lệch chuẩn mẫu và số quan sát. Paired delta lấy giá trị của biến thể trừ G0 trên từng slot trước khi tổng hợp. Với LPIPS G0–Variant, đường cơ sở là khoảng cách G0 với chính nó. Ô thiếu vùng đo giữ giá trị trống và được loại khỏi tử số lẫn mẫu số.

Chẩn đoán biên lưới dùng độ nhảy độ chói dư so với T tại các đường cách vạch lưới XAI 8 pixel, gộp theo số cạnh có chuyển quyền hoặc đổi chủ vùng Light only. Đo cả proposal và ảnh cuối. Chẩn đoán texture dùng độ lớn Laplacian trung bình trong phần bên trong mask mặt đường có quyền R và tỷ số với T. Bản đồ quyền cố định giúp phân biệt thay đổi bắt đầu ở proposal với thay đổi thấy rõ sau ghép.

Khi review từng slot, ưu tiên mức độ đạt thời tiết mục tiêu, ánh sáng hợp lý theo bối cảnh và khả năng giữ hình học, biển báo, vạch đường cùng kết cấu đặc trưng của nguồn. Vạch sinh thêm, texture giả và biên ghép rõ làm giảm mức ưu tiên dù LPIPS tăng. Các đề xuất theo mã chỉ phục vụ review Phase 5. [Kiểm tra token trên UIT](G1-token-check.jsonl)

## Prompt G1 so với G0

Đổi prompt có ảnh hưởng nhỏ đến ảnh cuối ở A, B và C. LPIPS G0–G1 trung bình lần lượt là 0,0025, 0,0019 và 0,0031. A03 có thêm mây xám, trong khi A02 vẫn xanh và A05 vẫn có viền thấp trên trời. B08 giữ các chấm đen trên sỏi. B03 vẫn là ca mưa áp lên hành lang trong nhà. C01 và C09 giữ phần lớn sắc trời của G0.

Ở D, LPIPS G0–G1 là 0,0127. D02 giảm các vạch dài mới nổi rõ trong G0, còn D05 vẫn giữ hạt và nét sáng sinh thêm quanh xe máy. D10 đổi cấu trúc và màu mây so với G0 nhưng mặt đường vẫn có độ sáng kiểu cuối chiều. Cải thiện cục bộ về vạch ở D02 đi kèm khả năng đạt cảnh đêm nhìn chung còn yếu.

## Strength, depth và artifact

- **G2 cho hiệu ứng thời tiết rõ nhất ở A.** A03 và A07 có lớp mây xám rõ hơn, trong khi mép núi, đường nước, nhà đá và cửa chớp còn giữ hình dạng. Ở A05, mây thay đổi mạnh trước ghép và cạnh chữ nhật xuất hiện rõ hơn sau ghép ở ranh giới quyền. Chỉ số độ nhảy dư gần biên tại slot này tăng từ 0,688 lên 0,853. G2 cũng sinh thêm đốm tối trên trời ở A01. [A01](A01.jpg) · [A03](A03.jpg) · [A05](A05.jpg) · [A07](A07.jpg)
- **G2 khuếch đại biến đổi mặt đường ở B/C/D.** B09 có vạch trắng dài mới trong proposal, rồi giữ lại trong vùng R. B08 có nhiều hạt hơn và vẫn thiếu phản xạ ướt thuyết phục. Tỷ số Laplacian của vùng đường R so với T tăng từ 1,52 lên 1,95 ở B và từ 2,36 lên 3,24 ở C. Ở C05, G2 làm mặt đường hạt hơn trong khi tín hiệu chạng vạng tăng ít. Ở D02, các nét trắng mới tiếp tục nhìn thấy sau ghép. [B08](B08.jpg) · [B09](B09.jpg) · [C05](C05.jpg) · [D02](D02.jpg)
- **G4 gần G0 ở cả bốn mã.** LPIPS G0–G4 trung bình theo mã nằm trong khoảng 0,00007–0,00268. Giảm depth scale ở mức đã thử chưa tạo thay đổi thời tiết thuyết phục, cũng chưa xử lý các cạnh chữ nhật trên trời hay vạch sinh mới. Có biến đổi cục bộ ở C05 và D05. [C05](C05.jpg) · [D05](D05.jpg)

Hai loại lỗi có nguồn khác nhau trong các ca đã xem. Ở A05 và C08, proposal có bầu trời chuyển sắc liền hơn, còn biên thẳng rõ trong ảnh cuối tại chỗ đổi quyền của các ô XAI. Độ lệch giữa proposal và T lớn hơn có thể làm biên dễ thấy hơn dù feather giữ nguyên. Ở B09, D02 và D05, vạch hoặc hạt đã có trong proposal trước compositing. Mask R truyền các chi tiết đó sang ảnh cuối. K vẫn bằng T từng byte trên tất cả 120 ảnh; kiểm tra này có phạm vi vùng K. [A05](A05.jpg) · [C08](C08.jpg) · [B09](B09.jpg) · [D02](D02.jpg) · [D05](D05.jpg)

## Đề xuất theo mã

| Mã | Biến thể ưu tiên trong lượt review | Căn cứ quan sát và đánh đổi |
| --- | --- | --- |
| A · Âm u | **G2** | Hiệu ứng mây rõ nhất ở A03 và A07, các cấu trúc chính còn ổn định. Cần xem kỹ đốm trời A01 và viền A05. G1 và G4 thường đổi ít hơn. |
| B · Mưa nhẹ | **G1**, ưu tiên thận trọng | Giữ cấu trúc và tránh vạch dài mới như G2 ở B09. Độ ướt vẫn yếu, B08 còn đốm và B03 vẫn là cảnh trong nhà. Chưa thấy một cải thiện ổn định so với G0. |
| C · Chạng vạng | **G1**, ưu tiên bảo toàn | Giữ sắc chiều khá tự nhiên ở C01 và C09 cùng các chi tiết nguồn. G2 đổi trời rõ hơn ở vài ca nhưng tăng hạt đường C05 và làm cạnh C08 dễ thấy. G1 vẫn rất gần G0. |
| D · Đêm | **G1** | Giảm vạch dài ở D02 và giảm texture gắt ở D05. DINOv3 cosine trung bình tăng từ 0,9609 lên 0,9679. Nhiều ca D vẫn giống ảnh ban ngày giảm sáng, kể cả D06. |

Đề xuất dựa trên đối chiếu ảnh, độ phù hợp thời tiết và bảo toàn chi tiết của từng ca. Cấu hình benchmark giữ G0. Thí nghiệm dừng tại Phase 5 sau ba biến thể được yêu cầu.

## Bảng số liệu

Mỗi ô là mean ± std. Giá trị trong ngoặc là **mean paired delta so với G0** trên cùng slot. CSV có cả độ lệch chuẩn của paired delta, số cặp hợp lệ và giá trị từng slot. Đơn vị của biên lưới và Laplacian là mức độ chói quy đổi từ RGB 8 bit; tỷ số texture R/T không có đơn vị. [Tổng hợp và paired delta](summary.csv) · [Chẩn đoán từng ảnh](observations.jsonl)

### Toàn bộ 40 slot

| Biến thể | LPIPS gốc–cuối | LPIPS T–cuối | LPIPS proposal–cuối | LPIPS G0–biến thể | DINOv3 cos | Depth | Keep max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 | 0,1188 ± 0,0882 | 0,0346 ± 0,0275 | 0,0976 ± 0,0542 | 0,0000 ± 0,0000 | 0,9796 ± 0,0251 | 0,9872 ± 0,0099 | 0 |
| G1 | 0,1180 ± 0,0849 (-0,0008) | 0,0334 ± 0,0247 (-0,0012) | 0,0954 ± 0,0492 (-0,0023) | 0,0051 ± 0,0089 (0,0051) | 0,9811 ± 0,0182 (0,0015) | 0,9874 ± 0,0111 (0,0001) | 0 |
| G2 | 0,1277 ± 0,0860 (0,0090) | 0,0456 ± 0,0327 (0,0110) | 0,1091 ± 0,0607 (0,0115) | 0,0092 ± 0,0094 (0,0092) | 0,9759 ± 0,0289 (-0,0037) | 0,9861 ± 0,0115 (-0,0011) | 0 |
| G4 | 0,1185 ± 0,0883 (-0,0003) | 0,0346 ± 0,0280 (0,0000) | 0,0977 ± 0,0544 (0,0000) | 0,0012 ± 0,0024 (0,0012) | 0,9794 ± 0,0268 (-0,0002) | 0,9872 ± 0,0099 (0,0000) | 0 |

### A

| Biến thể | LPIPS gốc–cuối | LPIPS T–cuối | LPIPS proposal–cuối | LPIPS G0–biến thể | DINOv3 cos | Depth | Keep max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 | 0,0340 ± 0,0158 | 0,0190 ± 0,0160 | 0,0807 ± 0,0440 | 0,0000 ± 0,0000 | 0,9889 ± 0,0066 | 0,9920 ± 0,0052 | 0 |
| G1 | 0,0370 ± 0,0168 (0,0031) | 0,0222 ± 0,0173 (0,0032) | 0,0815 ± 0,0443 (0,0007) | 0,0025 ± 0,0026 (0,0025) | 0,9878 ± 0,0074 (-0,0011) | 0,9920 ± 0,0045 (-0,0000) | 0 |
| G2 | 0,0519 ± 0,0242 (0,0180) | 0,0375 ± 0,0246 (0,0186) | 0,0950 ± 0,0489 (0,0143) | 0,0155 ± 0,0122 (0,0155) | 0,9854 ± 0,0105 (-0,0036) | 0,9898 ± 0,0080 (-0,0022) | 0 |
| G4 | 0,0333 ± 0,0158 (-0,0007) | 0,0185 ± 0,0159 (-0,0005) | 0,0810 ± 0,0443 (0,0002) | 0,0003 ± 0,0003 (0,0003) | 0,9890 ± 0,0069 (0,0000) | 0,9917 ± 0,0057 (-0,0004) | 0 |

### B

| Biến thể | LPIPS gốc–cuối | LPIPS T–cuối | LPIPS proposal–cuối | LPIPS G0–biến thể | DINOv3 cos | Depth | Keep max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 | 0,0542 ± 0,0151 | 0,0264 ± 0,0150 | 0,1024 ± 0,0657 | 0,0000 ± 0,0000 | 0,9889 ± 0,0108 | 0,9881 ± 0,0154 | 0 |
| G1 | 0,0547 ± 0,0152 (0,0005) | 0,0270 ± 0,0151 (0,0005) | 0,0960 ± 0,0500 (-0,0065) | 0,0019 ± 0,0021 (0,0019) | 0,9887 ± 0,0118 (-0,0003) | 0,9877 ± 0,0177 (-0,0004) | 0 |
| G2 | 0,0601 ± 0,0216 (0,0059) | 0,0330 ± 0,0220 (0,0066) | 0,1148 ± 0,0784 (0,0124) | 0,0055 ± 0,0073 (0,0055) | 0,9854 ± 0,0163 (-0,0036) | 0,9866 ± 0,0182 (-0,0016) | 0 |
| G4 | 0,0542 ± 0,0153 (0,0000) | 0,0265 ± 0,0152 (0,0001) | 0,1023 ± 0,0657 (-0,0001) | 0,0001 ± 0,0000 (0,0001) | 0,9891 ± 0,0109 (0,0001) | 0,9882 ± 0,0154 (0,0000) | 0 |

### C

| Biến thể | LPIPS gốc–cuối | LPIPS T–cuối | LPIPS proposal–cuối | LPIPS G0–biến thể | DINOv3 cos | Depth | Keep max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 | 0,1432 ± 0,0420 | 0,0472 ± 0,0355 | 0,0913 ± 0,0322 | 0,0000 ± 0,0000 | 0,9795 ± 0,0162 | 0,9844 ± 0,0069 | 0 |
| G1 | 0,1419 ± 0,0403 (-0,0013) | 0,0463 ± 0,0340 (-0,0008) | 0,0912 ± 0,0332 (-0,0000) | 0,0031 ± 0,0020 (0,0031) | 0,9800 ± 0,0165 (0,0005) | 0,9857 ± 0,0058 (0,0013) | 0 |
| G2 | 0,1525 ± 0,0489 (0,0093) | 0,0601 ± 0,0439 (0,0130) | 0,1026 ± 0,0368 (0,0113) | 0,0110 ± 0,0084 (0,0110) | 0,9743 ± 0,0246 (-0,0052) | 0,9845 ± 0,0080 (0,0001) | 0 |
| G4 | 0,1428 ± 0,0419 (-0,0004) | 0,0473 ± 0,0353 (0,0001) | 0,0911 ± 0,0324 (-0,0001) | 0,0019 ± 0,0030 (0,0019) | 0,9798 ± 0,0152 (0,0003) | 0,9851 ± 0,0067 (0,0007) | 0 |

### D

| Biến thể | LPIPS gốc–cuối | LPIPS T–cuối | LPIPS proposal–cuối | LPIPS G0–biến thể | DINOv3 cos | Depth | Keep max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G0 | 0,2438 ± 0,0280 | 0,0458 ± 0,0296 | 0,1162 ± 0,0683 | 0,0000 ± 0,0000 | 0,9609 ± 0,0417 | 0,9844 ± 0,0083 | 0 |
| G1 | 0,2382 ± 0,0252 (-0,0056) | 0,0380 ± 0,0236 (-0,0079) | 0,1128 ± 0,0660 (-0,0033) | 0,0127 ± 0,0154 (0,0127) | 0,9679 ± 0,0256 (0,0070) | 0,9841 ± 0,0112 (-0,0003) | 0 |
| G2 | 0,2465 ± 0,0286 (0,0027) | 0,0517 ± 0,0328 (0,0058) | 0,1242 ± 0,0744 (0,0081) | 0,0050 ± 0,0053 (0,0050) | 0,9584 ± 0,0459 (-0,0025) | 0,9836 ± 0,0093 (-0,0008) | 0 |
| G4 | 0,2436 ± 0,0287 (-0,0002) | 0,0461 ± 0,0314 (0,0003) | 0,1163 ± 0,0686 (0,0001) | 0,0027 ± 0,0031 (0,0027) | 0,9596 ± 0,0455 (-0,0013) | 0,9840 ± 0,0087 (-0,0004) | 0 |

### Biên lưới và texture

| Mã | Biến thể | Biên lưới B3 | Biên lưới proposal | Texture đường R | Texture R/T |
| --- | --- | ---: | ---: | ---: | ---: |
| All | G0 | 0,3344 ± 0,2379 · n=14 | 3,5408 ± 3,3504 · n=14 | 5,8443 ± 2,0482 · n=18 | 2,2120 ± 1,3217 · n=18 |
| All | G1 | 0,3355 ± 0,2347 (0,0011) · n=14 | 3,5231 ± 3,3133 (-0,0177) · n=14 | 5,8418 ± 1,9669 (-0,0026) · n=18 | 2,1760 ± 1,1613 (-0,0360) · n=18 |
| All | G2 | 0,3515 ± 0,2585 (0,0171) · n=14 | 3,7541 ± 3,5446 (0,2133) · n=14 | 7,5420 ± 2,8224 (1,6977) · n=18 | 2,8571 ± 1,7354 (0,6451) · n=18 |
| All | G4 | 0,3259 ± 0,2373 (-0,0085) · n=14 | 3,5384 ± 3,3465 (-0,0024) · n=14 | 5,9049 ± 2,0305 (0,0606) · n=18 | 2,2385 ± 1,3340 (0,0265) · n=18 |
| A | G0 | 0,3499 ± 0,2154 · n=5 | 3,9295 ± 4,2963 · n=5 | NA | NA |
| A | G1 | 0,3537 ± 0,2101 (0,0039) · n=5 | 3,9551 ± 4,3242 (0,0256) · n=5 | NA | NA |
| A | G2 | 0,4000 ± 0,2740 (0,0502) · n=5 | 4,0704 ± 4,2827 (0,1409) · n=5 | NA | NA |
| A | G4 | 0,3488 ± 0,2165 (-0,0011) · n=5 | 3,9258 ± 4,2961 (-0,0037) · n=5 | NA | NA |
| B | G0 | 0,6992 ± 0,3019 · n=2 | 5,8450 ± 5,3669 · n=2 | 5,2061 ± 1,6544 · n=9 | 1,5218 ± 0,2649 · n=9 |
| B | G1 | 0,6954 ± 0,3032 (-0,0038) · n=2 | 5,6663 ± 5,0907 (-0,1788) · n=2 | 5,3419 ± 1,7157 (0,1358) · n=9 | 1,5621 ± 0,2986 (0,0403) · n=9 |
| B | G2 | 0,6716 ± 0,3679 (-0,0276) · n=2 | 6,4604 ± 6,1997 (0,6153) · n=2 | 6,6454 ± 2,0728 (1,4393) · n=9 | 1,9495 ± 0,3952 (0,4277) · n=9 |
| B | G4 | 0,6972 ± 0,3099 (-0,0020) · n=2 | 5,7987 ± 5,2946 (-0,0463) · n=2 | 5,2217 ± 1,6505 (0,0156) · n=9 | 1,5287 ± 0,2831 (0,0069) · n=9 |
| C | G0 | 0,1810 ± 0,1205 · n=2 | 2,9044 ± 3,6390 · n=2 | 6,5483 ± 1,7143 · n=5 | 2,3632 ± 0,6891 · n=5 |
| C | G1 | 0,1833 ± 0,1183 (0,0023) · n=2 | 2,9555 ± 3,6780 (0,0511) · n=2 | 6,7374 ± 1,7013 (0,1891) · n=5 | 2,4389 ± 0,7157 (0,0757) · n=5 |
| C | G2 | 0,1839 ± 0,1166 (0,0029) · n=2 | 3,1507 ± 3,8708 (0,2463) · n=2 | 8,9145 ± 2,9319 (2,3662) · n=5 | 3,2369 ± 1,2765 (0,8737) · n=5 |
| C | G4 | 0,1751 ± 0,1152 (-0,0059) · n=2 | 2,9321 ± 3,6627 (0,0277) · n=2 | 6,5892 ± 1,7490 (0,0409) · n=5 | 2,3794 ± 0,7089 (0,0162) · n=5 |
| D | G0 | 0,2344 ± 0,1412 · n=5 | 2,4849 ± 1,7525 · n=5 | 6,4005 ± 3,1774 · n=4 | 3,5761 ± 2,2652 · n=4 |
| D | G1 | 0,2343 ± 0,1371 (-0,0001) · n=5 | 2,4608 ± 1,7372 (-0,0240) · n=5 | 5,8470 ± 2,8507 (-0,5535) · n=4 | 3,2290 ± 1,9993 (-0,3471) · n=4 |
| D | G2 | 0,2419 ± 0,1469 (0,0075) · n=5 | 2,5966 ± 1,8693 (0,1118) · n=5 | 7,8440 ± 4,0682 (1,4435) · n=4 | 4,4244 ± 2,9137 (0,8483) · n=4 |
| D | G4 | 0,2147 ± 0,1114 (-0,0197) · n=5 | 2,4893 ± 1,8100 (0,0045) · n=5 | 6,5868 ± 3,0361 (0,1863) · n=4 | 3,6593 ± 2,2281 (0,0832) · n=4 |
