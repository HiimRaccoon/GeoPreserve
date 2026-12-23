# Phase 5 Refinement Integration — R4.2

R4.2 dùng chung Stage 3 cho B1/B2/B3. B1 dùng trần ngữ nghĩa trên vùng Inpaint, B2 dùng điểm target-only, B3 dùng điểm đối chứng target–confuser. T trả ảnh phơi sáng theo gain thực thi B3 của cùng slot. `configs/r42.json` chọn `adaptive_differential_r4_2`. `configs/base.json` giữ khóa G0 và chạy `legacy_global_g0`.

| Mã | CFG | ControlNet Depth scale | Gain |
| --- | ---: | ---: | ---: |
| A | 6.5 | 0.85 | 0.80 |
| B | 7.0 | 0.90 | 0.68 |
| C | 7.0 | 0.90 | 0.42 |
| D | 7.5 | 1.00 | 0.18 |

R4.2 dùng prompt G1 với negative riêng theo mã, SD1.5 Inpainting, ControlNet Depth và lịch DPM-Solver++ 50 bước. Strength trước làm mượt nằm trong `[0.45, 0.80]` cho trời/mây, `[0, 0.35]` cho đường và `[0, 0.30]` cho vỉa hè. Giữ `gamma=1`, `tau_light=0.5`, Neumann `alpha=0.24` với 600 vòng cho trời và 160 vòng cho từng đối tượng mặt đất. Compositing giữ tỷ số sáng theo chủ sở hữu vùng L, clip `[0.80, 1.20]`, feather địa lý theo công thức hiện hành và feather lưới 24 px.

## Đầu vào và cache

- Tái sử dụng split, UI layout, slot, mask, evidence, depth, model revision và các trọng số đã khóa. Shared manifest C2 giữ SHA-256 `6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233`. Thêm profile Stage 3 giữ cùng fingerprint Stage 1–2 theo test hồi quy.
- Proposal R4.2 có khóa riêng theo phương pháp, bản đồ strength, điều kiện chạy, prompt, scheduler, depth, noise, ảnh tham chiếu và model lock. Cache nằm ở `r42-proposals` trong output của lượt chạy. Artifact final có identity riêng theo cấu hình ghép. Regression test đổi feather rồi chạy lại xác nhận tải lại proposal đã kiểm checksum và không gọi diffusion lần nữa.
- Generation lưu K/L/R, các bản đồ strength, bước hoạt động, kiểm tra byte Keep/UI và tỷ số sáng. RQ2 diagnostics đối chiếu theo slot, có phân bố theo nhãn, nhóm Tail/Medium, StreetCLIP đúng/sai và dấu margin. Bộ sáu metric ảnh giữ nguyên.
- Snapshot kiểm chứng dùng artifact experimental Round 3–4 chỉ đọc để đối chiếu. Parity CPU ghép cùng proposal FP32 đã xác minh, rồi đọc lại PNG. Parity GPU sinh proposal bằng core trong namespace riêng, đối chiếu tensor proposal, pixel và hash với reference. Cả hai dùng danh sách 40 B3 slot khóa SHA-256 `ea2a1fba73da9628db641eee4f6bcfeb2e5588e4d5a9ee59dfe7004a78df681a`.

## Giới hạn Light-only

Tích hợp giữ `S_L = 0`, công thức `h_i` và cầu nối R–L của R4.2. Chẩn đoán Round 5 trên B/D cho thấy đối chứng chỉ mã hóa–giải mã VAE tái hiện gần như toàn bộ độ lệch sáng trong vùng L của R4.2. Tỷ số `h_i` trung bình theo pixel khoảng `0.942`. Kết quả này giới hạn cách diễn giải Light-only khi báo cáo tác động lên thời tiết. [Round 5](../phase5-refinement-round5/README.md#4-phân-tích-chuyên-sâu-chẩn-đoán-light-only-g0-vs-vae_only-vs-r50r54)

## Regression và routing

- Local (`Python 3.12.16`): 168 test unit/integration đạt. Suite đầy đủ báo 17 skip do thiếu fixture/môi trường GPU local. UIT job `484463` chạy snapshot mã `a6a17724d44d` với 164 test CPU đạt và exit `0:0`. Chênh lệch bốn test local đến từ hai file chẩn đoán chưa track. [Log CPU](cpu-tests.log)
- Job `484463` xuất 9.508 dòng route, mỗi phương pháp có 2.377 slot. SHA-256 manifest `e2ef31d74f75661238a074f289f92faac66cab3e4b0471cf3b71b502896ce4cb` khớp từng byte với manifest khóa từ job `482765`. T theo đúng gain B3 trên 2.377/2.377 slot. [Kết quả routing](routing.json)

| Phương pháp | A | B | C | D | Exposure Only |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 | 615 | 331 | 642 | 608 | 181 |
| B2 | 533 | 261 | 586 | 576 | 421 |
| B3 | 548 | 249 | 580 | 580 | 420 |

Tokenizer SD1.5 khóa trên UIT xác nhận đúng nội dung G1 và số token dương/âm A `56/49`, B `62/58`, C `59/55`, D `59/59`, gồm token đặc biệt và không cắt chuỗi. [Kiểm tra G1](g1-tokens.jsonl)

## GPU smoke trên UIT

Job `484464` hoàn tất với exit `0:0` trên H200 MIG `1g.18gb`. Có 24 ca inference, đủ `B1/B2/B3 × A/B/C/D × 1536×662/1030×703`, hai ca Exposure Only của B1/B2 và hai ca T, mỗi nhánh phủ cả hai kích thước. Hậu kiểm trên CUDA worker đạt `1 passed`. Đầu vào U-Net/ControlNet đúng 9/4 kênh, giữ FP16 cho U-Net/ControlNet/text encoder, VAE FP32 và TF32 tắt. Toàn bộ 28 ảnh giữ byte UI, Keep pixel error bằng 0. Smoke có thể dùng mã khả thi riêng để phủ tổ hợp kích thước. Trường `smoke_override` ghi rõ các ca đó. [Kết quả từng ca](smoke.csv)

| Mã | Ca diffusion | Thời gian compute trung bình (s/ảnh) | Peak allocated (GiB) |
| --- | ---: | ---: | ---: |
| A | 6 | 27.60 | 5.94 |
| B | 6 | 21.86 | 5.94 |
| C | 6 | 24.73 | 5.94 |
| D | 6 | 24.72 | 5.94 |

Tổng cấp phát cho smoke là 795 giây, tương đương 0.221 MIG-device-hour. Thời gian cấp phát gồm thời gian chuẩn bị route, chạy mô hình và kiểm ảnh. Thời gian compute ca đầu bao gồm nạp model. `smoke.csv` lưu số byte VRAM đo được và thời gian từng ca.

## Parity trên 40 slot B3

| Mã | Job | CPU bit-exact | GPU bit-exact | Compute GPU (s/ảnh, mean ± SD) | Peak allocated (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| A | `484475_0` | 10/10 | 10/10 | 26.91 ± 7.34 | 5.94 |
| B | `484475_1` | 10/10 | 10/10 | 20.26 ± 7.00 | 5.94 |
| C | `484475_2` | 10/10 | 10/10 | 25.63 ± 8.85 | 5.94 |
| D | `484475_3` | 10/10 | 10/10 | 27.33 ± 6.19 | 5.94 |
| **Tổng** | `484475` | **40/40** | **40/40** | **25.03 ± 7.67** | **5.94** |

CPU khớp mask K/L/R, Light ownership, `S_raw`, `S_smooth`, `S_lat`, lịch kích hoạt, ảnh ghép từ cùng proposal và pixel PNG sau đọc. GPU chạy mới 40 lượt inference core, khớp SHA-256 trên byte tensor proposal FP32 và pixel PNG đã công bố. Sai lệch tensor và pixel tối đa đều bằng 0. Keep và UI trùng byte trên toàn bộ mẫu. Bốn Slurm task kết thúc `0:0`. Kiểm tra độc lập hồ sơ parity đạt `1 passed`. [Theo slot](parity-per-slot.csv) · [Tổng hợp](parity-summary.csv) · [Bằng chứng chi tiết](parity-evidence.jsonl) · [SHA-256 tensor](gpu-proposal-byte-parity.jsonl) · [Log kiểm tra](parity-tests.log)

Mỗi ảnh đối chiếu có ba panel native `1536×662`, từ trên xuống là nguồn, final experimental R4.2 và final core sau inference mới. Các panel được xuất thành JPEG chất lượng cao cho review. Kết luận bit-exact lấy từ tensor và PNG gốc. [A03](comparisons/A03.jpg) · [B08](comparisons/B08.jpg) · [C05](comparisons/C05.jpg) · [D02](comparisons/D02.jpg)

### Light-only trên cùng slot

Tỷ số `h_i` đã clip khớp experimental tại từng pixel L trên 37/37 slot có L. Toàn mẫu có 8.704.233 pixel L, với `h_i` trung bình theo pixel `0.94423` và sai lệch tuyệt đối Final–T trung bình `1.6254` mức RGB 8 bit. Riêng B/D, 18/20 slot có L, trung bình `h_i = 0.94187` và sai lệch Final–T `1.4384` RGB, khớp số đo của Round 5. Ba slot không có L được ghi `NA` cho thống kê tỷ số. [Theo slot](light-only.csv) · [Tổng hợp](light-only-summary.csv)

## Chi phí và bàn giao

Smoke dùng 795 giây và parity dùng 1.338 giây cấp phát H200 MIG `1g.18gb`. Tổng 2.133 giây, tương đương **0.5925 MIG-device-hour**. Tốc độ compute gộp là 2.43 ảnh/phút ở smoke và 2.40 ảnh/phút ở parity. Các lượt đầu bao gồm nạp model. Peak VRAM cao nhất **6.383.035.392 byte allocated**. Hai bộ số đo phản ánh đúng tập kiểm chứng tương ứng và profile phần cứng đã dùng. [Accounting Slurm](slurm-cost.csv) · [Throughput theo mã](throughput.csv)

Artifact mới gồm route manifest kiểm chứng, các hồ sơ smoke, proposal/PNG adaptive, Strength Map và báo cáo này. Bản sao triển khai và output raw trên UIT dùng vùng tạm theo job vì quota filesystem dùng chung. Artifact công bố chỉ chứa bằng chứng, thống kê và ảnh đại diện. T091–T101 đạt theo checklist. Hồ sơ T102 đã bàn giao, chờ người dùng review. T084 tiếp tục chờ pool B3 RQ1 chính thức. Điểm dừng là Phase 5 Refinement Integration.
