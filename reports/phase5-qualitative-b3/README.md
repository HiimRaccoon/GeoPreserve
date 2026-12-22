# GeoCERA Phase 5 — Chẩn đoán định tính ảnh sinh B3

[Gallery 40 mẫu](index.html) · [Danh sách slot đã khóa](sample.jsonl) · [Metric theo mã](by-condition.csv) · [Metric từng slot](per-slot.csv)

| Mã thực thi | Ảnh đối chiếu |
| --- | --- |
| A | [A01](A01.jpg) · [A02](A02.jpg) · [A03](A03.jpg) · [A04](A04.jpg) · [A05](A05.jpg) · [A06](A06.jpg) · [A07](A07.jpg) · [A08](A08.jpg) · [A09](A09.jpg) · [A10](A10.jpg) |
| B | [B01](B01.jpg) · [B02](B02.jpg) · [B03](B03.jpg) · [B04](B04.jpg) · [B05](B05.jpg) · [B06](B06.jpg) · [B07](B07.jpg) · [B08](B08.jpg) · [B09](B09.jpg) · [B10](B10.jpg) |
| C | [C01](C01.jpg) · [C02](C02.jpg) · [C03](C03.jpg) · [C04](C04.jpg) · [C05](C05.jpg) · [C06](C06.jpg) · [C07](C07.jpg) · [C08](C08.jpg) · [C09](C09.jpg) · [C10](C10.jpg) |
| D | [D01](D01.jpg) · [D02](D02.jpg) · [D03](D03.jpg) · [D04](D04.jpg) · [D05](D05.jpg) · [D06](D06.jpg) · [D07](D07.jpg) · [D08](D08.jpg) · [D09](D09.jpg) · [D10](D10.jpg) |

## Mẫu và cấu hình

Job UIT `482791` khóa 40 slot B3 đủ điều kiện diffusion, mỗi slot dùng một nguồn Train riêng. Mỗi mã **thực thi** A/B/C/D có 5 Tail và 5 Medium. Mẫu phủ 40 nhãn quốc gia hoặc vùng lãnh thổ và 19 tổ hợp nhóm đối tượng dùng làm đại diện cho bối cảnh. Chuỗi seed 42 xáo trộn nguồn trong từng ô mã × nhóm và chọn slot khả thi của mỗi nguồn. Trong mỗi lượt lấy mẫu, thuật toán ưu tiên nhãn quốc gia ít xuất hiện rồi ưu tiên tổ hợp bối cảnh ít xuất hiện. Nhóm bối cảnh lấy từ diện tích mask trời, cây, công trình, đường và địa hình. Quá trình chọn kết thúc trước khi sinh ảnh.

Khóa mẫu có SHA-256 `ea2a1fba73da9628db641eee4f6bcfeb2e5588e4d5a9ee59dfe7004a78df681a`. Route manifest đầu vào có SHA-256 `e2ef31d74f75661238a074f289f92ac66cab3e4b0471cf3b71b502896ce4cb`, từ job đối chiếu routing Phase 5 `482765`. Cấu hình Base có SHA-256 `09fdfda72c9017dc5a8564992b37110eeb599c176f12e9dafb5d0f75b2ce263b`. Shared manifest C2 có SHA-256 `6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233`. B3 dùng đúng gain, mã thực thi và noise seed đã ghi trong slot.

Mỗi ảnh đối chiếu có sáu panel theo thứ tự ảnh Train đã che UI, quyền K/L/R, depth đưa vào ControlNet, Exposure Only T, proposal diffusion và B3 sau ghép. Đỏ biểu thị Keep, vàng biểu thị Light only và xanh biểu thị Inpaint. T là ảnh tham chiếu sau gain B3 và giữ nguyên UI. Các ảnh và bản đồ dùng kích thước nguồn để tính metric. Gallery dùng bản thu nhỏ để xem.

## Cách đo

- LPIPS-Alex dùng cùng tiền xử lý 768×384 của Phase 5. Bốn cặp đo riêng mức đổi sáng do gain, tổng thay đổi của B3, phần thay đổi ngoài gain và tác động của compositing. Proposal được đọc từ PNG RGB 8 bit trước ghép.
- DINOv3 cosine và depth consistency so ảnh gốc với B3. Depth consistency bỏ vùng trời theo mask nguồn và chuẩn hóa P2–P98. Keep pixel error so byte RGB của B3 với T trên vùng K. Tỷ lệ K/L/R tính trên toàn bộ pixel ở kích thước gốc.
- Đo biên lưới trên những vị trí có quyền hoặc chủ vùng Light only thay đổi, nơi hai pixel kề nhau đều thuộc vùng XAI đã chia ô. Đo độ nhảy của độ chói dư so với T ngay tại vạch lưới và trên hai vạch song song cách 8 pixel. Đo texture bằng độ lớn Laplacian trung bình trong phần trong mask mặt đường của từng quyền. Hai phép đo hỗ trợ định vị artifact trong từng ảnh, không dùng để quyết định nhận hay loại ảnh.

## Kết quả theo mã thực thi

Trung bình ± độ lệch chuẩn mẫu trên 10 ảnh mỗi mã. Keep là sai lệch byte tối đa trong nhóm. K/L/R là trung bình tỷ lệ pixel của các ảnh, tính bằng phần trăm.

| Mã | LPIPS gốc–T | LPIPS gốc–B3 | LPIPS T–B3 | LPIPS proposal–B3 | DINOv3 cosine | Depth consistency | Keep max | K/L/R (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0,0142 ± 0,0028 | 0,0340 ± 0,0158 | 0,0190 ± 0,0160 | 0,0807 ± 0,0440 | 0,9889 ± 0,0066 | 0,9920 ± 0,0052 | 0 | 59,7 / 21,7 / 18,6 |
| B | 0,0291 ± 0,0069 | 0,0542 ± 0,0151 | 0,0264 ± 0,0150 | 0,1024 ± 0,0657 | 0,9889 ± 0,0108 | 0,9881 ± 0,0154 | 0 | 64,8 / 19,2 / 16,0 |
| C | 0,1058 ± 0,0189 | 0,1432 ± 0,0420 | 0,0472 ± 0,0355 | 0,0913 ± 0,0322 | 0,9795 ± 0,0162 | 0,9844 ± 0,0069 | 0 | 56,4 / 18,9 / 24,7 |
| D | 0,2100 ± 0,0164 | 0,2438 ± 0,0280 | 0,0458 ± 0,0296 | 0,1162 ± 0,0683 | 0,9609 ± 0,0417 | 0,9844 ± 0,0083 | 0 | 53,3 / 25,8 / 20,8 |

Ở D, chỉ đổi gain đã cho LPIPS gốc–T bằng 0,2100. Khoảng cách T–B3 là 0,0458, gần với 0,0472 ở C. Điều này nhất quán với quan sát nhiều ảnh D giống cảnh ban ngày giảm sáng. D05 và D02 có DINOv3 cosine thấp nhất, lần lượt 0,8652 và 0,9062, đồng thời có biến đổi mặt đường rõ. Depth consistency thấp nhất là 0,9451 ở B04. Các khoảng cách được đọc riêng theo cặp. Bốn nhóm có nguồn và gain khác nhau.

## Đối chiếu hai artifact từ smoke trước

**Đường biên hình chữ nhật.** Ở Montenegro 1030×703, viền gần đường chân trời hiện rõ sau ghép ở cả A và B, cùng vị trí với đường phân quyền nhìn thấy trên panel mask. Vị trí cạnh dọc và ngang tương ứng (x=343) và (y=234), tức một phần ba chiều rộng và chiều cao. Có 88 và 561 cặp pixel kề nhau đổi quyền hoặc đổi chủ Light only trên hai đường này trong mask đã chia ô. Độ nhảy dư B3–T ngay tại biên đo được bằng 0. Điều này phù hợp với feather trả pixel sát mép về T. Phần bên trong mỗi vùng vẫn nhận phép chỉnh khác nhau, tạo một dải chuyển độ sáng theo cạnh chữ nhật. Proposal chạy toàn ảnh và không có đường viền chữ nhật sắc tương ứng. [Montenegro A](../phase5-smoke/1030x703-A.jpg) · [Montenegro B](../phase5-smoke/1030x703-B.jpg)

**Texture mặt đường.** Trong vùng R của ca B ở Montenegro, năng lượng Laplacian trung bình tăng từ **4,15** ở T lên **8,59** ở proposal và còn **7,68** ở B3. Ca B ở Åland có cùng xu hướng **3,85 → 6,75 → 6,09**. Vùng K bên trong đường giữ đúng mức của T. Texture hạt xuất hiện trong proposal và được giữ một phần ở vùng R. Các đảo Keep tạo ranh giới giữa nhựa đường gốc, vùng được vẽ lại và vạch đường được bảo vệ, có thể làm hiệu ứng loang rõ thêm. Ở ca A Montenegro, đường chỉ có K/L và năng lượng vùng L của B3 gần T (**4,53 so với 4,41**), dù proposal đạt **6,83**. [Åland B](../phase5-smoke/1536x662-B.jpg) · [Số đo từ PNG smoke](smoke-attribution.jsonl)

Hai dạng artifact cũng xuất hiện trong mẫu mới. A05 Luxembourg có hai viền chữ nhật thấp trên trời, sát đường (y=220) phân biệt L với R. A10 Mongolia có cạnh thẳng ở (x=1024) giữa ô L và R; proposal có dải mây liên tục hơn. Ở B08 Slovenia, năng lượng texture trong mặt đường R lần lượt là **1,96 ở T, 4,64 ở proposal và 4,30 ở B3**. Ảnh cho thấy đốm sẫm trên sỏi trắng hơn là phản xạ ướt. Cả chín ca B có pixel trong phần trong mask mặt đường ở quyền R đều tăng năng lượng texture so với T. Mức tăng đo chi tiết tần số cao, nên chưa phân biệt được dấu mưa hợp lý với hạt hoặc vệt giả. [A05](A05.jpg) · [A10](A10.jpg) · [B08](B08.jpg)

Với vùng hiệu lực lớn hơn 25%, XAI chấm riêng từng phần giao với lưới 3×3. Hai ô cùng thuộc bầu trời có thể nhận hai quyền hoặc hai hệ số Light only khác nhau. Feather rộng 3 pixel ở hai kích thước smoke làm mềm phần mép, trong khi hai phía xa mép vẫn giữ khác biệt sáng và texture. Trên mặt đường, depth chủ yếu ràng buộc bố cục và khoảng cách tương đối. Texture vật liệu trong R đến từ proposal. Trong L, proposal chỉ cung cấp tỷ lệ độ chói đã lọc để điều biến ảnh tham chiếu; texture tường đá ở B03 tinh chỉnh theo cơ chế này và vẫn giữ cấu trúc của nguồn.

## Quan sát trực tiếp

- **A · Âm u.** A03 có mây mới rõ và giữ được đỉnh núi, đường nước và đá. A02 và A07 vẫn có trời xanh rõ. A06 và A10 bắt đầu từ nguồn đã nhiều mây, nên mức đổi thời tiết nhìn thấy nhỏ. Các trường hợp A05 và A10 cho thấy trời có thể thay đổi đủ rõ để lộ hình dạng ô phân quyền. [A03](A03.jpg) · [A07](A07.jpg)
- **B · Mưa nhẹ.** B09 có trời nặng mây và đường sẫm hơn, tạo cảm giác gần mưa hơn phần lớn mẫu B. B02 và B04 vẫn có ánh sáng của một ngày khô. B05 đã có đường bóng trên ảnh nguồn. B03 là hành lang trong nhà có sàn được cấp R và chạy mã mưa, một trường hợp thiếu phù hợp về bối cảnh theo routing hiện hành. Proposal làm trơn cột đá ở B03 và làm nhạt mặt tiền ở B01, còn B3 giữ lại kết cấu hoặc màu của các vùng L/K. [B03](B03.jpg) · [B05](B05.jpg) · [B09](B09.jpg)
- **C · Chạng vạng.** C01 và C09 có mây xám xanh hoặc tím và biến đổi sắc trời thấy rõ so với T. C02 còn bóng nắng sắc, C10 có ít trời và gần T. Ở C05, bầu trời có sắc chiều rõ hơn nhưng đồng thời mặt đường sinh thêm hạt. Vách đá ở C04, dây điện ở C07 và silhouette Tượng Nhân Sư ở C08 vẫn nhận diện được. [C01](C01.jpg) · [C05](C05.jpg) · [C08](C08.jpg) · [C09](C09.jpg)
- **D · Đêm.** D01 và D09 có bầu trời tối và mây mới, trong khi D06 vẫn giữ tương phản và bóng đổ của ban ngày. D02 có các vạch trắng dài mới trong vùng R, xuất hiện ở proposal rồi đi vào B3. D05 giữ người và xe máy, nhưng mặt đường quanh chúng có hạt và nét sáng mới. Ở D08, B3 giữ mặt đứng và mặt đường gần nguồn; hình sáng lạ trong proposal biến mất ở phần đường Light only. [D02](D02.jpg) · [D05](D05.jpg) · [D06](D06.jpg) · [D08](D08.jpg)

Keep error bằng 0 trên cả 40 ảnh xác minh phần K được chép đúng từ T. D02 cho thấy B3 vẫn có thể thêm vạch mới trong vùng được phép vẽ lại. Ở D05, năng lượng texture trong R của mặt đường tăng từ 1,47 ở T lên 7,74 ở proposal và 7,13 ở B3. Các ca này phân biệt việc giữ chính xác vùng đã khóa với việc bảo toàn đặc trưng thị giác trên toàn ảnh.

## Kiểm chứng và phạm vi

UIT `482792_0` đến `482792_3` đều hoàn tất với exit 0 trên H200 MIG 18 GB. Gallery có đủ sáu panel và ghi chú trực tiếp cho cả 40 ảnh. Mẫu đã khóa tình cờ gồm toàn ảnh 1536×662; cả hai kích thước vẫn đã được kiểm ở lượt smoke Phase 5 trước. Các kết quả tại đây dùng cho review Phase 5 trên mẫu Train cố định.

Số liệu từng slot, tập đo biên lưới và mặt đường nằm trong JSONL. Mã chọn mẫu, sinh và đo nằm trong `scripts/qualitative_b3.py`, còn `scripts/qualitative_gallery.py` xác minh khóa mẫu và dựng gallery. [Ghi chú xem ảnh](visual-review.csv) · [Dữ liệu chẩn đoán từng slot](observations.jsonl)
