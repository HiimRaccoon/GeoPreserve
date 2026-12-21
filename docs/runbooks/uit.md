# UIT — Phase 1–3

Ngày vận hành 21/12/2026. Cấu hình SSH và đường dẫn riêng dùng từ `ssh_uit.md` local. Các đường dẫn artifact bên dưới tương đối với thư mục dự án mới trên UIT.

## Nền tảng và kiểm thử local

Chạy TDD với CPython 3.12.16. Các lượt RED phát hiện thiếu package hoặc hành vi tương ứng. Các lượt GREEN chạy unit test và kiểm tra CLI qua tiến trình riêng. Kiểm trợ giúp bằng entry point `geocera --help`. Kiểm cấu hình lỗi, checksum và các lỗi phục hồi trước khi submit. Fixture Stage 0 có đủ 124 nhãn ở CLI, còn unit test tách riêng các trường hợp lớp hiếm.

```text
python -m pytest tests/unit tests/integration -q
geocera --help
```

## Preflight và môi trường

- Dataset đọc được và nằm ngoài thư mục dự án. Preflight đếm 49.997 file JPG trong 124 thư mục nhãn. Stage 0 lấy tên thư mục làm nhãn nguồn, lưu `display_name` và `prompt_country` thành các trường riêng. Khi nguồn chỉ có tên, ID lớp sắp theo UTF-8 tăng dần.
- Partition `normal` nhận account `uit`, association trả giới hạn nhóm 3 job. Bốn QoS `mig1-18`, `mig2-35`, `mig3-71`, `mig7-141` đều báo MaxWall 72 giờ. Kết quả thăm dò lưu ở `artifacts/preflight/report.json`.
- Môi trường Conda CPython 3.12.16 đã cài xong. `pip check` báo không có dependency lỗi. Phiên bản dùng trong smoke gồm PyTorch 2.8.0 + CUDA 12.8, torchvision 0.23.0, Transformers 4.57.6 và Diffusers 0.39.0. Sau smoke đã khóa phiên bản trong `locks/environment.lock.txt` và `locks/conda.lock.txt`, weights trong `locks/model-weights.lock.json` và scheduler trong `locks/p06-scheduler.lock.json`.
- Job kích hoạt `482458` hoàn tất trong 11 giây với driver 580.126.20 và H200 MIG 18 GB. Worker xác nhận CUDA khả dụng. Log là `logs/*-482458.log`.
- Hai filesystem dùng chung báo hết quota trong khi chuẩn bị trọng số. Phép thử ghi trực tiếp xác nhận lỗi `Disk quota exceeded`. Đợt kiểm tra model độc lập dùng cache tạm trên chính worker, với checksum và revision ghi về `locks/node-model-index.json` và `locks/node-torch-index.json`. Cache này gắn với worker và phục vụ smoke.
- Lần lấy DINOv3 qua Hugging Face trả HTTP 401. Sau khi kiểm tra cấu hình GeoDiSC-DS, GeoCERA lập chỉ mục chỉ đọc tới `.hf-private/hub/models--facebook--dinov3-vitb16-pretrain-lvd1689m/snapshots/5931719e67bbdb9737e363e781fb0c67687896bc` dưới thư mục làm việc UIT. SHA-256 của weights khớp metadata Hugging Face. Config, processor và weights cũng khớp từng byte với artifact GeoDiSC-DS. GeoCERA ghi hash riêng vào `locks/dinov3-local-index.json`. [Checkpoint Hugging Face](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/tree/5931719e67bbdb9737e363e781fb0c67687896bc)

## Job đã nộp

| Job | Công việc | Đầu ra dự kiến |
|---|---|---|
| 482455 | Inventory CPU | `artifacts/stage0/inventory.jsonl` và label map |
| 482456 | Split CPU sau inventory | `artifacts/stage0/split.jsonl` và class summary |
| 482457 | Slot planning CPU sau split | `artifacts/stage0/slots.jsonl` và split lock |
| 482458 | Kiểm tra môi trường trong worker | Log CUDA, driver và phiên bản |
| 482460 | Chuẩn bị cache model công khai trên worker | Model indexes và checksum |
| 482461 | Smoke diffusion lần đầu | Đã sinh ảnh điều kiện A ở hai kích thước. Job thất bại khi ghi JSON vì giá trị mặc định `-∞` của scheduler |
| 482462 | Kiểm checkpoint công khai, EfficientNet-B0 và LPIPS | 6 test đạt, dùng cache offline |
| 482463 | Smoke diffusion lần hai | 2 test đạt, 8 PNG. Metadata JSON mã hóa mặc định vô hạn bằng giá trị null và trường mô tả riêng. Giá trị scheduler lúc chạy giữ nguyên |
| 482464 | DINOv3 offline | 1 test đạt. Inference FP32 nhận tensor `[1,3,288,672]` và trả CLS hữu hạn `[1,768]` |

Mỗi job có log theo ID trong `logs/` và request trong `slurm/registry.sqlite`. Có thể truy vấn lại bằng `geocera status JOB_ID`. Số liệu test GPU chỉ được tính là bằng chứng khi job và artifact tương ứng hoàn tất.

## Kiểm tra Stage 0 trên UIT

Ba job `482455`–`482457` đã hoàn tất, lần lượt trong 591, 1 và 1 giây theo Slurm. Đã đối chiếu độc lập ID trong inventory với đường dẫn JPG thực tế, kiểm SHA-256 của các manifest và kiểm tất cả slot trỏ tới đúng lớp trong Train.

| Ảnh Train | Ảnh Validation | Ảnh Test | Slot Medium | Slot Tail | Nguồn Train duy nhất có slot |
|---:|---:|---:|---:|---:|---:|
| 39.978 | 5.007 | 5.012 | 1.513 | 864 | 1.323 |

Tổng 2.377 slot trên 63 lớp đủ điều kiện. Nhóm trước augmentation gồm 48 Head, 36 Medium và 40 Tail. Mỗi nguồn Tail đủ điều kiện có đúng bốn yêu cầu A/B/C/D. Báo cáo đối chiếu nằm ở `artifacts/stage0/verification.json`. Split lock nằm ở `locks/stage0/split-lock.jsonl` với SHA-256 `27d9977c375d9313439157d8d104384f5b060f09be40ede5de670347c612d587`.

## Smoke GPU và số đo

Job `482463` xác minh U-Net nhận latent 9 kênh và ControlNet nhận 4 kênh. U-Net, ControlNet và text encoder dùng FP16. VAE dùng FP32 và TF32 tắt. Scheduler DPM-Solver++ chạy lần lượt 30/32/35/40 bước với A/B/C/D. Tám PNG được mở lại và xác nhận đúng kích thước. Đây là smoke P06 với fixture mask và depth.

| Kích thước nguồn | Thời gian compute trên mỗi ảnh A/B/C/D (s) | Peak allocated (GiB) | Peak reserved (GiB) |
|---|---|---:|---:|
| 1536×662 | 20,22 / 20,85 / 22,30 / 24,72 | 5,95 | 8,84 |
| 1030×703 | 13,44 / 13,97 / 14,93 / 16,54 | 5,06 | 7,17 |

Hồ sơ từng điều kiện, kết quả kiểm tra độc lập và accounting lưu trong `artifacts/smoke/verification.json`. Tổng thực chi là 288 giây cấp phát H200 MIG 18 GB, tương ứng 0,080 MIG-device-hours, gồm cả job kích hoạt và lượt smoke thất bại `482461`. Cache model công khai hiện nằm trên worker đã dùng cho smoke. Các index có checksum để xác minh lại cache khi đổi worker hoặc khi vùng lưu trữ tạm được dọn.

## Kiểm tra hồi quy Phase 1–3

Khi phục hồi trên worker khác, dùng model lock đã chốt và tạo lại index riêng cho cache hiện tại:

```bash
geocera models-cache --config configs/base.json --index "$MODEL_INDEX" --lock "$MODEL_LOCK" depth
geocera verify-model-cache --config configs/base.json --index "$MODEL_INDEX" --lock "$MODEL_LOCK" depth
geocera register-model-snapshot --config configs/base.json --index "$DINO_INDEX" \
  --lock "$MODEL_LOCK" --snapshot "$DINO_SNAPSHOT" dinov3
geocera torchvision-cache --index "$TORCH_INDEX" --lock "$MODEL_LOCK"
```

`--bootstrap` dành cho lần tạo cache đầu tiên. Khi phục hồi, model lock quyết định revision, danh sách file và SHA-256. Chỉ các file thiếu hoặc sai checksum mới cần tải lại.

- Đã thử trên UIT với cache Hugging Face độc lập trong thư mục tạm. Depth Anything V2 được phục hồi từ cache trống, sau đó phục hồi lại khi cố ý làm hỏng `config.json` và JSON của cache index. Cả hai lần đều khớp revision `b1958afc87fb45a9e3746cb387596094de553ed8` và toàn bộ checksum từ model lock. DINOv3 được lập lại index offline từ snapshot GeoDiSC-DS đã xác minh.
- Từ inventory thật đã khóa, kiểm tra lại split, class summary và slot trong bộ nhớ. SHA-256 khớp byte với các bản đã lưu. Bản sao SQLite của registry trả lại job `482455` cho request giống hệt và từ chối request đổi số CPU với cùng token. Các kiểm tra này chạy ở login node, không nộp lại job.
- Inventory cho phép chạy lại cùng thư mục sau khi sửa ảnh lỗi. Label map hợp lệ từ phiên bản cũ được tái sử dụng khi nội dung khớp và báo cáo lỗi trước đó vẫn được giữ. Inventory đã khóa cần thư mục đầu ra mới khi nội dung đầu vào thay đổi.
