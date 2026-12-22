# Phase 5 — Kiểm chứng sinh ảnh và pool

Phase 5 dùng khóa UI-masked và shared manifest C2 đã audit ở Phase 4. Hai job `482746` và `482765` đối chiếu đúng A/B/C/D và Exposure Only cho tất cả ô All, Tail và Medium của B1, B2 và B3. Mỗi phương pháp có 2.377 slot. B3 có 1.957 slot diffusion, trong đó 249 slot mưa, và 420 slot Exposure Only. T lấy gain thực thi của B3 theo từng slot.

## GPU smoke và gallery

Job `482761` xuất đủ tám PNG B3 trên H200 MIG 18 GB, phủ A/B/C/D ở cả 1536×662 và 1030×703, theo mask, depth và ảnh Train đã khóa của Phase 4. Ca A ở 1030×703 dùng một mã khả thi riêng cho smoke trên slot yêu cầu C. Job `482768` kiểm tra lại toàn bộ tám PNG, các tensor U-Net 9 kênh và ControlNet 4 kênh, scheduler 30/32/35/40 bước và sai lệch Keep bằng 0. Job này cũng chạy LPIPS-Alex, DINOv3 và Depth Anything V2 trên ảnh smoke. [Gallery](index.html) · [Thông số từng ca](smoke.csv)

Lượt đầu thiếu ca A ở kích thước nhỏ. Lượt sau chạm quota của filesystem dùng chung. Smoke cuối chạy trên ổ tạm của worker và tái sử dụng các đề xuất đã ghi hợp lệ. Job `482761` hoàn thành sinh và xuất gallery trước khi hai kiểm tra hậu kỳ thất bại. Job `482768` chạy lại sau khi sửa test và đạt 2/2. CSV ghi cả thời gian/VRAM của lần xuất PNG cuối và của lần tạo proposal khi có telemetry. Ca B ở 1536×662 thiếu telemetry lần tạo proposal vì quota. Thời gian của ca đầu tiên trong một job gồm cả thời gian nạp model.

Ca A ở 1030×703 còn thấy đường biên hình chữ nhật gần đường chân trời trong ảnh sau ghép. Kết quả này cần được xem cùng bản đồ quyền khi review chất lượng. [Ảnh đối chiếu](1030x703-A.jpg)

Suite local đạt 131 test, bỏ qua 15 test GPU. Đối chiếu với commit `68dc4ae` cho lỗi thu thập test dự kiến ở các interface Phase 5 chưa tồn tại trong baseline. Không chạy pool chính thức, pilot hoặc classifier.

## Kiểm tra lại segmentation

Job `482748` chạy lại `refresh_markings()` từ baseline và chạy mới GroundingDINO/SAM với cùng model lock trên bốn nguồn, gồm hai ảnh ở mỗi kích thước. Refresh khớp ID vùng, detection và mask với artifact đã khóa ở cả bốn nguồn. Segmentation từ đầu đổi ID và bỏ 1–2 vùng T1 đã giữ từ prompt gộp cũ. Số pixel đổi trạng thái bảo vệ lần lượt là 64, 75, 4.319 và 13. Các số này đo ngoài UI. Không suy rộng tỷ lệ chênh lệch từ bốn mẫu. [Kết quả audit](segmentation-replay.json)

Hai đường triển khai tạo đầu vào Stage 2 khác nhau. ID vùng cũng là đầu vào seed đối chứng. Muốn chuyển sang segmentation mới cần khóa lại segmentation, xác minh vùng hiệu lực và tính lại phần scoring phụ thuộc rồi đối chiếu routing. Phase 5 đọc manifest `c2-markings-checked-09fdfda72c90` với SHA-256 `6c0d0337e46694651713cd76e44dc43591b485b3b131abcd721bb88ff797f233`.

## Quy trình chạy trên UIT

Dùng Python và cache đã khóa. Các biến shell bên dưới trỏ đến các artifact hiện hành và thư mục xuất mới.

```bash
gc=(python -m geocera.cli)
common=(--config configs/base.json --stage0 "$STAGE0" --dataset "$DATASET"
        --shared-manifest "$SHARED_MANIFEST" --shared-sha256 "$SHARED_SHA256"
        --model-lock "$MODEL_LOCK")

"${gc[@]}" generate "${common[@]}" --out "$GEN_ROOT" \
  --verify-routing reports/phase4-c2-refresh/routing.csv

"${gc[@]}" generate "${common[@]}" --out "$GEN_ROOT" --smoke \
  --model-index "$MODEL_INDEX"
```

`generate` mặc định chỉ lập route. `--smoke` chạy tám ca trên ảnh Train thật, ưu tiên route chính thức. Nếu tổ hợp kích thước và mã chưa xuất hiện trong route chính thức, smoke có thể dùng một mã đã qua kiểm tra khả thi trên nguồn đó, lưu `smoke_override` và dùng namespace smoke riêng. Gallery lưu ảnh nguồn, bản đồ quyền, đề xuất diffusion và PNG cuối.

Khi được giao chạy pool chính thức, thêm `--execute` và chia nguồn bằng `--shards` cùng `--shard-index`. Chạy lại cùng tham số để xác minh và bỏ qua slot hoàn tất. Slot dở dùng lại seed và đề xuất có khóa hợp lệ. `--gallery` xuất panel review trong lượt sinh tương ứng. Sau khi có đầu ra, kiểm tra ngân sách và khóa pool:

```bash
"${gc[@]}" lock-pools --stage0 "$STAGE0" --generation "$GEN_RUN" --out "$POOL_ROOT" --audit-only
"${gc[@]}" lock-pools --stage0 "$STAGE0" --generation "$GEN_RUN" --out "$POOL_ROOT"
"${gc[@]}" image-metrics "${common[@]}" --pool-dir "$POOL_ROOT" --out "$METRIC_ROOT" \
  --rq RQ2 --model-index "$MODEL_INDEX" --torch-index "$TORCH_INDEX" --shards "$SHARDS" --shard-index "$INDEX"
"${gc[@]}" image-metrics "${common[@]}" --pool-dir "$POOL_ROOT" --out "$METRIC_ROOT" \
  --rq RQ2 --shards "$SHARDS" --aggregate
"${gc[@]}" diagnostics "${common[@]}" --pool-dir "$POOL_ROOT" --out "$METRIC_ROOT" --rq RQ2
```

Nếu thiếu slot, đối chiếu báo cáo audit với quyết định người dùng trước khi khóa. `--budget-decision` nhận JSON gồm `audit_sha256`, `accept_shortfall` và `approved_by`. RQ1 dùng toàn bộ B3 thực nhận, RQ2 dùng giao T/B1/B2/B3. Có thể chạy sáu metric riêng cho RQ1 với `--rq RQ1`. Diagnostics đọc pool kỹ thuật từng phương pháp để đối chiếu quyền và routing theo cặp. T084 chờ pool B3 RQ1 chính thức.
