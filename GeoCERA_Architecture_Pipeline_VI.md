# GeoCERA

## Contrastive Evidence-Guided Region-Aware Diffusion Augmentation for Long-Tailed Image Geolocation

**Tên phương pháp**

**C**ontrastive **E**vidence-guided **R**egion-aware **A**ugmentation

**Mục tiêu.** Xác định và bảo toàn các đặc trưng thị giác giúp phân biệt quốc gia, đồng thời chủ động sinh lại những vùng ít quan trọng để tăng độ đa dạng thời tiết và ánh sáng cho các quốc gia ít ảnh. GeoCERA thiết lập split, điều kiện huấn luyện và quy tắc đánh giá chung cho dự án GeoCERA.

| Quyết định | Đặc tả |
|---|---|
| Đơn vị thực nghiệm | Một bộ ảnh cố định cho mỗi phương pháp, ba lần huấn luyện classifier |
| Hai chỉ số chính | **Tail F1** và **Medium F1**, báo riêng |
| Hai chỉ số phụ | Macro-F1 và Head F1 |
| Chọn checkpoint | **Validation Macro-F1 cao nhất** của từng seed. Hòa điểm chọn epoch sớm hơn |
| Phạm vi | 124 nhãn quốc gia/vùng lãnh thổ. Chỉ ảnh train thật được dùng để tạo dữ liệu |
| Trạng thái | Thiết kế đề xuất. Các ngưỡng và tham số dưới đây chưa được xác nhận bằng thực nghiệm |

## I. Architecture and Research Questions

```mermaid
flowchart TD
    S["0. Chia theo lớp và khóa manifest"] --> R["Train thật"]
    R --> EL["Eligible sources · loại singleton gốc và head"]
    EL --> A["1. GroundingDINO và SAM2"]
    R --> B["DINOv3 · tìm quốc gia tương đồng"]
    A --> C["2. Prior và StreetCLIP · mask bảo vệ"]
    B --> C
    EL --> D["Depth Anything V2"]
    C --> E["3. Chọn điều kiện và vùng sửa"]
    D --> G["SD1.5 Inpainting và ControlNet Depth"]
    E -->|Khả thi| G
    E -->|Không có vùng phù hợp| F["Chỉ đổi phơi sáng"]
    G --> J["3. Ghép ảnh K/L/R"]
    J --> Q["Kiểm tra kỹ thuật và chốt pool"]
    F --> Q
    Q --> P["Khóa manifest theo RQ"]
    P --> A4["4. Báo cáo sáu metric"]
    R --> H["5. EfficientNet-B0 · ba seed"]
    P --> H
    S --> V["Validation thật"]
    V --> K["Chọn checkpoint riêng từng seed"]
    H --> K
    K --> M["Đánh giá bốn chỉ số"]
    S --> T["Test thật"]
    T --> M
```

| Research question | Comparison | Interpretation |
|---|---|---|
| **RQ1 — Overall effectiveness.** Does diffusion-based augmentation with GeoCERA improve Tail F1 and Medium F1 in long-tailed image geolocation? | Real Only vs B3 | Hiệu quả tổng thể khi bổ sung dữ liệu, bao gồm cả thay đổi số lượng ảnh train |
| **RQ2 — Component ablation.** How do inpainting, geographic evidence selection, and confuser-aware scoring affect classification performance? | T, B1, B2, B3 | Đối chiếu các thành phần theo mục VIII trên cùng nguồn và ngân sách |

## II. Stage 0 — Data Split and Augmentation Budget

**Nhiệm vụ.** Tạo split chuẩn và xác định ảnh nào được dùng làm nguồn. Đầu ra là manifest đã khóa, ngân sách từng lớp và danh sách slot dùng chung cho mọi đối chứng.

### II.1. Kiểm kê UIT

49.997 ảnh JPG gốc, 124 lớp. Mốc đối chiếu gồm 39.978 train, 5.007 validation và 5.012 test. **Số liệu khi chạy lấy từ manifest mới** sau kiểm kê ảnh và nhãn. Không điều chỉnh seed hay chuyển ảnh thủ công để khớp bảng.

| Nhóm theo số ảnh train thật $n_c$ | Lớp | Ảnh gốc | Train thật | Bổ sung dự kiến | Train sau bổ sung |
|---|---:|---:|---:|---:|---:|
| Head ≥100 | 48 | 47.082 | 37.662 | 0 | 37.662 |
| Medium 20–99 | 36 | 2.623 | 2.087 | 1.513 | 3.600 |
| Tail 1–19 | 40 | 292 | 229 | 864 | 1.093 |
| **Tổng** | **124** | **49.997** | **39.978** | **2.377** | **42.355** |

**Singleton policy.** Gọi $N_c$ là số ảnh thật toàn lớp trước chia, $n_c$ là số ảnh thật trong train sau chia. Xác định head/medium/tail theo $n_c$. Điều kiện loại singleton chỉ xét $N_c$.

| Trường hợp | Train / Val / Test | Số ảnh bổ sung |
|---|---|---:|
| Một ảnh gốc duy nhất | 1 / 0 / 0 | **0** |
| Hai ảnh gốc độc lập | 1 / 0 / 1 | 4 |
| Ba ảnh gốc độc lập | 1 / 1 / 1 | 4 |
| Vietnam | 11 / 2 / 2 | 44 |
| Bangladesh | 84 / 11 / 11 | 16 |

Với 13 lớp có $N_c=1$, giữ ảnh gốc trong train, giữ đủ 124 nhãn classifier và cho phép dùng prototype làm ứng viên confuser. Không tạo slot, kể cả nhánh chỉ đổi phơi sáng. Các lớp này không có support để tính F1 trực tiếp trong validation/test. Dự đoán nhầm sang chúng vẫn tạo FN cho lớp thật. Quy tắc áp dụng cho mọi thí nghiệm.

Theo kiểm kê UIT, 27 trong 40 lớp tail đủ điều kiện sinh, với 216 ảnh train nguồn. Cộng 36 lớp medium được 63 lớp mục tiêu. Đây là số lớp đủ điều kiện sinh, không dùng để suy ra số lớp có support trong test.

### II.2. Split phân tầng theo quốc gia

- Đọc RGB đúng hướng EXIF. Khóa ID, nhãn, kích thước, đường dẫn tương đối và SHA-256 của kích thước cùng pixel RGB. Giữ ID lớp 0–123 nếu có, nếu thiếu thì đánh số theo tên UTF-8 tăng dần.
- Người dùng xác nhận ngày 21/12/2026 rằng dataset gốc không có ảnh trùng và mỗi ảnh độc lập. Chia trực tiếp từng ảnh, bỏ phát hiện, gộp nhóm và duyệt ảnh trùng trước split. Hash pixel được giữ để kiểm tra toàn vẹn và truy vết.
- Duyệt lớp theo ID tăng dần. Trong từng lớp, sắp ID ảnh theo chuỗi rồi xáo trộn bằng cùng một bộ sinh Mersenne Twister của CPython 3.12, khởi tạo **một lần với seed 42**. Phân bổ theo thứ tự train, validation, test.

Với $m$ ảnh độc lập trong lớp, mục tiêu 80/10/10 có quy tắc riêng cho lớp hiếm.

$$
h=\max\left(1,\left\lfloor\frac{m+5}{10}\right\rfloor\right),\qquad
(N_{\rm train},N_{\rm val},N_{\rm test})=
\begin{cases}
(1,0,0) & m=1,\\
(1,0,1) & m=2,\\
(m-2h,h,h) & m\ge 3.
\end{cases}
$$

Các bộ ba trên đếm **ảnh thật**. Sau khi phân bổ, đếm ảnh để xác định $n_c$. Kiểm tra mỗi ID ảnh chỉ thuộc một tập. Lưu manifest và hash chuẩn. Benchmark tiếp theo nạp đúng manifest, không chia lại từ seed. Khóa nhóm lớp trước augmentation.

**UI Masking trước khóa thí nghiệm.** Khảo sát tọa độ ảnh gốc theo từng kích thước, trình người dùng duyệt PNG trước/sau rồi xử lý toàn bộ Train/Validation/Test thành PNG lossless cùng kích thước. Che la bàn, fullscreen, report và zoom bên trái bằng RGB `(128,128,128)` với mask tròn hoặc viên nang ôm sát nút. Giữ nguyên byte RGB bên ngoài mask mới, gồm cả hai vùng xám có sẵn bên phải. Dataset nguồn chỉ đọc. Phát hành khóa split cho phiên bản PNG sau khi che xong toàn bộ ảnh. Ánh xạ ảnh vào tập, `image_id`, nhãn, ngân sách, slot và seed dùng lại từ khóa trước. Inventory mới ghi đường dẫn PNG, hash pixel, checksum file và hash layout. Mọi thí nghiệm dùng cùng phiên bản ảnh đã che.

### II.3. Ngân sách và seed

Đặt $\mathcal T_+=\{c:N_c>1,\ 1\le n_c\le19\}$ và $\mathcal M=\{c:20\le n_c\le99\}$. Ngân sách $B_c$ đếm ảnh bổ sung được nhận, kể cả nhánh chỉ đổi phơi sáng. Real Only luôn có ngân sách bằng 0.

$$
B_c=\begin{cases}
0 & N_c=1,\\
4n_c & N_c>1,\ 1\le n_c\le19,\\
100-n_c & 20\le n_c\le99,\\
0 & n_c\ge100,
\end{cases}
\qquad
B=4\sum_{c\in\mathcal T_+} n_c+100\lvert\mathcal M\rvert-\sum_{c\in\mathcal M}n_c.
$$

Dự kiến tail cần $4(229-13)=864$ ảnh và medium cần $100(36)-2087=1513$ ảnh. Khi đủ ngân sách, mỗi lượt train B3 dùng $39978+2377=42355$ ảnh. Tính lại từ manifest đã khóa.

Một **slot** là một vị trí cần bổ sung, định danh bởi lớp và số thứ tự trong lớp. Lấy $q$ vòng hoán vị toàn bộ nguồn và $r$ nguồn đầu của hoán vị tiếp theo, với $B_c=q n_c+r$, $0\le r<n_c$. Mỗi nguồn tail đủ điều kiện có bốn slot. Sắp ID ảnh tăng dần trước khi xáo trộn. Dùng cùng danh sách nguồn cho các đối chứng. GroundingDINO, SAM 2.1, StreetCLIP và depth nguồn chỉ xử lý các `source_id` duy nhất trong slot manifest Train đã khóa. Một nguồn có bốn slot vẫn chỉ xử lý một lần cho mỗi cấu hình đầu vào hợp lệ của artifact. DINOv3 lấy embedding trên toàn bộ Train thật của 124 lớp.

| Luồng ngẫu nhiên | Quy tắc |
|---|---|
| Sinh ảnh | Seed gốc 42 riêng. Chạy Stage 1–4 một lần cho mỗi phương pháp. Giữ nguyên ảnh qua ba lượt train |
| Seed con | SHA-256 của mảng JSON UTF-8 gọn gồm seed gốc, tên luồng và khóa, lấy 8 byte đầu theo big-endian modulo $2^{63}$. Nguồn dùng lớp/vòng, điều kiện dùng lớp/ID ảnh, noise dùng lớp/slot. Chỉ số bắt đầu từ 0 |
| Classifier | Khi khởi tạo Stage 5, bộ sinh Python riêng với seed 42 rút một lần 3 số khác nhau, không hoàn lại, từ 1 đến 2408, gồm cả hai đầu. Dùng `random.Random(42).sample(range(1, 2409), 3)`. Lưu danh sách dùng chung, không ghi sẵn giá trị |
| So sánh | Cùng seed classifier dùng chung khởi tạo head, thứ tự slot và quy tắc shuffle. Mỗi lượt train khởi tạo lại optimizer và scheduler |


### II.4. Stage 0 pipeline

```mermaid
flowchart TD
A["Ảnh gốc và nhãn"] --> B["Chia ảnh độc lập theo lớp"]
    B --> C["Khóa train, validation và test"]
    C --> D["Đếm ảnh thật trong train"]
    D --> E{"Đủ điều kiện sinh?"}
    E -->|Tail| F["Bốn slot mỗi nguồn"]
    E -->|Medium| G["Bổ sung tới 100 ảnh"]
    E -->|Head hoặc singleton gốc| H["Giữ ảnh thật"]
    F --> I["Kế hoạch slot"]
    G --> I
```

## III. Stage 1 — Geographic Semantic Segmentation

**Nhiệm vụ.** Định vị từng đối tượng trước khi chấm điểm địa lý. Mỗi vùng có ID, nhãn, bounding box, điểm detector và mask nhị phân theo tọa độ gốc. T1 được bảo vệ trực tiếp. Stage 2 chấm những vùng còn lại có thể chỉnh.

Grounded SAM [1] và SAM 2 [2] cung cấp cơ chế phân vùng. Ba tầng bảo vệ là đề xuất của GeoCERA dựa trên GeoRC [3], GaGA [4] và nghiên cứu giải thích theo đối tượng [5].

| Khối | Cấu hình |
|---|---|
| GroundingDINO | `IDEA-Research/grounding-dino-base`, backbone Swin-B, pretrained, frozen, không fine-tune, FP32 trên CUDA. Resize giữ tỷ lệ, cạnh ngắn mục tiêu 800, cạnh dài tối đa 1333. Ngưỡng box/text 0,35/0,25, class-aware NMS cùng nhãn IoU 0,50. Box XYXY theo kích thước ảnh gốc, lưu cache |
| SAM 2.1 | `facebook/sam2.1-hiera-large`, box XYXY gốc, một mask/box, logit > 0, trả mask về kích thước gốc |
| Biên bảo vệ | T1 ưu tiên khi giao nhau. Nếu mask T1 rỗng, giữ cả box. Nở T1 bán kính $r=\max(2,\operatorname{round}(0.004\min(H,W)))$ pixel |

| Tầng | Chuỗi prompt tiếng Anh | Chính sách |
|---|---|---|
| T1 | `traffic sign. street sign. bollard. utility pole. license plate. traffic light. written text. shop sign.` | Giữ chi tiết, không sinh lại bằng diffusion |
| T1 · vạch đường | Hai lượt prompt độc lập `road marking.` và `lane marking.` | Giữ vạch thật, kiểm tra ứng viên SAM phủ mặt đường trước khi nở biên |
| T2 | `building. house. storefront. tree. vegetation. mountain. soil. road. sidewalk. car. bus. truck. motorcycle.` | Có thể điều chỉnh theo mục tiêu và bằng chứng XAI |
| T3 | `sky. cloud. pedestrian.` | Ứng viên chỉnh sửa. Không tự xóa người hay thêm người khi đổi thời tiết |
| Cảnh đặc biệt | `tunnel. indoor room. car interior. covered parking lot.` | Chỉ dùng để chẩn đoán |

Chạy từng dòng prompt riêng. Vùng chưa biết và vùng có mask rỗng không được tự cấp quyền sửa. Hai prompt vạch được chạy riêng từng cụm. Đối với ứng viên T1 từ nhánh vạch, gồm `unknown:road` và `unknown:lane`, nếu vùng giao chiếm ít nhất một nửa mask ứng viên và một nửa hợp mặt đường/vỉa hè T2, chỉ giữ phần ngoài hợp T2 và pixel có dấu hiệu sơn trong phần giao. So độ sáng với phép mở hình thái 9×9 theo tọa độ gốc. Giữ pixel có độ tương phản cục bộ ít nhất 18 mức 8 bit và đạt điều kiện trắng (min RGB ≥115, khoảng kênh ≤60) hoặc vàng (R≥115, G≥90, G−B≥18). Giữ nguyên ứng viên không đạt tiêu chí trùng mặt đường và các nhãn T1 khác. Nở vùng bảo vệ theo công thức gốc. Toàn bộ model Stage 1–4 đóng băng. Dùng FP32 ngoài các khối FP16 ở V.3.

Hợp mask các nút bên trái và hai vùng xám bên phải vào phần bảo vệ theo tọa độ gốc. UI đã che luôn thuộc Keep.

Đổi từ Tiny sang Base và giảm ngưỡng nhằm hạn chế bỏ sót bằng chứng địa lý nhỏ. Mức cải thiện thực tế cần được kiểm tra trên ảnh nguồn. Cache Stage 1 phụ thuộc checkpoint/revision, preprocessing, ngưỡng box/text, NMS, prompt và hash ảnh. Cache Tiny hoặc ngưỡng cũ không dùng lại cho cấu hình mới. SAM 2.1 và biên bảo vệ giữ cấu hình trong bảng trên.


### III.1. Stage 1 pipeline

```mermaid
flowchart TD
A["Ảnh nguồn"] --> D["GroundingDINO"]
    V["Từ vựng từng tầng"] --> D
    D --> B["Lọc box và NMS"]
    A --> M["SAM 2.1"]
    B --> M
    M --> K["T1 · nở biên và khóa"]
    M --> R["T2 và T3 · mask từng đối tượng"]
    K --> O["Bản đồ vùng chuyển sang Stage 2"]
    R --> O
```

## IV. Stage 2 — Geographic Evidence Scoring

**Nhiệm vụ.** Stage 1 cho biết một vùng là gì và nằm ở đâu. Stage 2 đo mức suy giảm khả năng phân biệt quốc gia thật với nước dễ nhầm khi StreetCLIP nhìn ảnh đã làm mờ riêng vùng đó. Kết quả là bảng điểm theo từng vùng. Stage 3 dùng bảng này để giới hạn phần ảnh mà diffusion được phép thay đổi. Stage 2 chưa sinh ảnh.

### IV.1. Ví dụ xuyên suốt

Giả sử ảnh train có nhãn Vietnam và DINOv3 chọn Thailand làm nước tương đồng. Ta muốn tạo cảnh mưa. Biển báo và vạch đường thuộc T1 nên luôn giữ. Với mặt đường, trời và mặt tiền, lần lượt làm mờ từng vùng trên **ảnh gốc**, sau đó đo lại điểm. Các số dưới đây chỉ minh họa, giả sử không bật cờ thận trọng.

| Vùng làm mờ | Vietnam | Thailand | Chênh lệch | Mức giảm so với gốc | Ngưỡng đối chứng | Quyết định B3 |
|---|---:|---:|---:|---:|---:|---|
| Ảnh gốc | 0,300 | 0,250 | 0,050 | — | — | Mốc so sánh |
| Mặt đường | 0,280 | 0,262 | 0,018 | 0,032 | 0,010 | Giữ chi tiết mặt đường |
| Mặt tiền | 0,294 | 0,249 | 0,045 | 0,005 | 0,008 | Chỉ cho thay đổi ánh sáng |
| Bầu trời | 0,299 | 0,250 | 0,049 | 0,001 | 0,006 | Có thể vẽ lại |

Nếu phép làm mờ mặt đường khiến chênh lệch giảm từ 0,050 còn 0,018 thì vùng này đóng góp 0,032 vào khả năng phân biệt theo model. Khi phần đường còn sửa được quá nhỏ để mô phỏng mưa, Stage 3 chuyển sang điều kiện khác. Nếu cùng loại mặt đường ở ảnh thứ hai cho điểm thấp, hệ thống có thể tạo hiệu ứng đường ướt. Đó là khác biệt giữa chọn theo từng ảnh và áp một danh sách cố định.

### IV.2. Chọn quốc gia đối chiếu bằng DINOv3 [6]

`facebook/dinov3-vitb16-pretrain-lvd1689m`, CLS 768 chiều, fit 672 × 288 giữ tỷ lệ, đệm mean ImageNet, chuẩn hóa ImageNet. Dùng **toàn bộ train thật** từng lớp. Chuẩn hóa L2 từng vector, lấy trung bình rồi chuẩn hóa lại.

$$
p_c=\operatorname{norm}_2\left(\frac{1}{n_c}\sum_j\operatorname{norm}_2(f(x_{cj}))\right),
\quad S_{ck}=p_c^\top p_k,\quad k_1=\arg\max_{k\ne c}S_{ck}.
$$

Mỗi target đủ điều kiện sinh so với 123 lớp còn lại, kể cả head. Xếp cosine giảm dần, hòa chọn ID nhỏ hơn. Lưu top 5, dùng top 1 làm confuser. Đặt $g=S_{c k_1}-S_{c k_2}$. Cờ confuser yếu bật khi $n_c=1$, $n_{k_1}=1$ hoặc $g<0.01$. Confuser phản ánh tương đồng thị giác, chưa xác nhận lỗi phân loại.

**Đọc kết quả.** Mỗi lớp có một vector đại diện $p_c$. Với Vietnam, lấy trung bình các vector đơn vị của ảnh Vietnam thuộc train, rồi chuẩn hóa lại. So với từng vector của 123 lớp còn lại. Hai nước gần nhau nhất về đặc trưng vẫn có thể khác xa về địa lý. DINOv3 chỉ chọn nước đối chiếu, StreetCLIP mới đánh giá vùng.

### IV.3. Chấm điểm từng vùng bằng StreetCLIP [7]

`geolocal/StreetCLIP`, fit 336 × 336, letterbox và normalize theo checkpoint. Prompt `A street-level photograph in {country}.` Dùng cosine embedding đơn vị, không softmax. $y$ luôn là nhãn train thật. $x_{\setminus i}$ thay riêng vùng $M_i$ bằng Gaussian blur của ảnh gốc, $\sigma=\max(3,0.02\min(H,W))$ pixel.

$$
D_2(x)=s(x,y),\qquad D_3(x)=s(x,y)-s(x,k_1),\qquad
I_i^{(b)}=D_b(x)-D_b(x_{\setminus i}).
$$

| Ký hiệu | Cách đọc |
|---|---|
| $s(x,y)$ | Cosine của ảnh với tên quốc gia thật. Đây không phải xác suất |
| $D_2$ | B2 đo mức hỗ trợ riêng cho nhãn thật |
| $D_3$ | B3 đo lợi thế của nhãn thật so với confuser $k_1$ |
| $I_i$ | Điểm trước khi làm mờ trừ điểm sau khi làm mờ. Điểm dương lớn nghĩa là bỏ vùng này làm model mất bằng chứng |

**Vùng cần chấm.** Chỉ xét những mask có quyền chỉnh theo ít nhất một điều kiện ở V.1. Trừ T1 đã nở, người, xe, núi, đất và vùng cấm trước khi tính điểm. Khi các vùng ứng viên giao nhau, giữ mức chỉnh sửa thấp hơn. Tách từng đối tượng theo mask SAM. Nếu một mask chiếm trên 25% khung hình, chia theo lưới 3 × 3 của ảnh gốc, lấy từng phần giao không rỗng. Giữ riêng phần dưới 0,25% khung hình theo chế độ thận trọng vì ảnh scoring chỉ rộng 336 pixel. Cùng một phép chia cho mọi phương án. Bước này giúp tránh trường hợp một chi tiết nhỏ làm khóa toàn bộ con đường.

**Đối chứng diện tích.** Làm mờ vùng lớn có thể khiến điểm giảm chỉ vì mất nhiều thông tin. Lấy mẫu đồng đều, không hoàn lại, tối đa 8 độ dịch nguyên pixel sao cho toàn bộ mask sau dịch nằm trong ảnh và không giao UI đã che. Bỏ độ dịch $(0,0)$. Vị trí đối chứng có thể giao với T1 và giao một phần với mask gốc. Dùng cùng vị trí ở B2 và B3, với seed con cố định theo ID ảnh và ID vùng. Lưu độ dịch và IoU của mỗi control mask với mask gốc để phân tích. IoU chỉ dùng để ghi nhận mức giao. Tính lại mức giảm tại mỗi vị trí bằng đúng hàm điểm của biến thể. Với ít nhất 4 đối chứng, dùng phân vị 90% nội suy tuyến tính. Trừ UI đã che khỏi vùng chấm. Chuẩn hóa Gaussian theo phần ảnh ngoài UI để màu xám không lan vào phép thử vùng cảnh vật.

$$
\tau_i^{(b)}=\max(10^{-4}, Q_{0.90}(I_{\mathrm{control},i}^{(b)})),\qquad
u_i^{(b)}=\frac{\max(0,I_i^{(b)})}{\tau_i^{(b)}}.
$$

| Bằng chứng | Điều kiện | Quyền chỉnh của vùng |
|---|---|---|
| Mạnh | $u_i>1$ | **Keep** — lấy chi tiết từ ảnh tham chiếu |
| Trung gian | $0.5<u_i\le1$ | **Light only** — chỉ nhận thay đổi sáng cục bộ |
| Yếu | $u_i\le0.5$ | **Theo trần của Stage 3** — được phép sửa trong giới hạn của đối tượng |
| Không đủ đối chứng hoặc vùng quá nhỏ | Không tính $u_i$ | Tối đa Light only |

Điểm thấp chỉ thể hiện StreetCLIP ít phản ứng. Không dùng điểm này để cấp quyền tạo chữ, kiến trúc hay đối tượng mới. Ngưỡng và lưới là đề xuất cần kiểm chứng, không phải kết quả của [5].

### IV.4. Khi StreetCLIP đoán sai

Áp dụng **C2 — Hierarchical Caution** chung cho B1–B3. Chỉ bật giới hạn khi $D_3(x)\le0$. Top-1 sai và confuser yếu vẫn lưu để chẩn đoán. Hai dấu hiệu này không làm giảm quyền khi margin dương. Giữ nguyên nhãn train.

- Khi cờ bật, đường và vỉa hè chỉ được điều chỉnh ánh sáng. Trời và mây vẫn có thể vẽ lại khi điểm yếu. Vùng có bằng chứng mạnh luôn được giữ ở các biến thể dùng XAI. Khi cờ bật, đánh giá độ tin cậy theo ảnh và vẫn dùng điểm từng vùng để phân biệt Keep với Light only.
- Nếu thiếu toàn bộ điểm hợp lệ hoặc mọi $|I_i^{(3)}|<10^{-4}$, áp trần Light only cho mọi ứng viên ở tất cả biến thể để tránh coi mất tín hiệu là quyền sửa. Lỗi inference hoặc NaN phải báo lỗi.
- B1 dùng trần ngữ nghĩa và mọi cờ chung, gồm cả cờ thiếu tín hiệu toàn ảnh. Giới hạn riêng do vùng XAI quá nhỏ hoặc thiếu đối chứng chỉ áp dụng cho B2/B3. B2 dùng điểm target-only và B3 dùng điểm contrastive để quyết định quyền theo vùng. Cờ chung vẫn dùng tín hiệu StreetCLIP, nên khi mô tả B1 trong paper, ghi rõ B1 bỏ **quyết định XAI theo vùng**.

**Đầu ra.** Lưu ID ảnh, ID vùng, mask gốc, nhãn, confuser, cosine trước/sau che, điểm đối chứng, ngưỡng, mức bằng chứng và lý do bật cờ. Tái sử dụng bảng này cho mọi slot của ảnh.

### IV.5. Stage 2 pipeline

```mermaid
flowchart TD
    D["DINOv3 trên train thật"] --> K["Chọn confuser theo lớp"]
    A["Ảnh gốc và nhãn thật"] --> S["StreetCLIP trên ảnh gốc"]
    K --> S
    M["Mask Stage 1"] --> H["Tách vùng cấm và vùng cần chấm"]
    H --> B["Làm mờ từng vùng và các đối chứng"]
    A --> B
    B --> L["StreetCLIP trên ảnh đã làm mờ"]
    L --> I["Tính mức giảm và ngưỡng theo vùng"]
    S --> I
    S --> F["Cờ thận trọng chung"]
    K --> F
    I --> F
    I --> R["Bảng quyền chỉnh từng vùng"]
    H --> R
    F --> R
    R --> O["Stage 3 áp trần theo điều kiện"]
```

## V. Stage 3 — Evidence-Guided Diffusion Inpainting

**Nhiệm vụ.** Từ một ảnh thật, điều kiện đích và bảng Stage 2, tạo một biến thể cùng kích thước. Vùng được vẽ lại nhận nội dung từ diffusion. Vùng chỉ đổi sáng giữ kết cấu ảnh nguồn. Vùng bảo vệ lấy trực tiếp từ ảnh tham chiếu sau chỉnh phơi sáng chung. Nhờ vậy XAI có thể tác động cả lên cây và mặt tiền mà không cho model thay đổi hình dạng của chúng.

### V.1. Xác định quyền chỉnh cho từng pixel

Ba mức theo thứ tự **Keep < Light only < Inpaint**. Lấy mức thấp nhất trong ba giới hạn gồm loại đối tượng theo điều kiện, cờ thận trọng và quyết định theo vùng. B1 bỏ giới hạn cuối. Nếu không có nhãn chắc chắn, dùng Keep.

| Đối tượng | A · Âm u | B · Mưa | C · Chạng vạng | D · Đêm |
|---|---|---|---|---|
| T1, người, phương tiện, núi, đất, vùng chưa phân loại | Keep | Keep | Keep | Keep |
| Mặt tiền, nhà, cửa hàng, cây, thảm thực vật | Light only | Light only | Light only | Light only |
| Mặt đường và vỉa hè | Light only | Inpaint | Inpaint | Inpaint |
| Bầu trời và mây | Inpaint | Inpaint | Inpaint | Inpaint |

Ba mask rời nhau phủ kín ảnh gồm $K$ giữ chi tiết, $L$ chỉ đổi sáng và $R$ vẽ lại. Cả ba dùng tọa độ ảnh gốc. Khi mặt tiền có biển hiệu, T1 được ưu tiên dù mask mặt tiền cho phép thay đổi ánh sáng. Sau khi chọn quyền thấp nhất tại mỗi pixel, nếu có nhiều vùng cùng Light only, giao pixel cho vùng có detector score cao nhất. Khi bằng điểm, chọn region ID nhỏ nhất. Detector score chỉ dùng để phân xử tất định và có thể chưa được hiệu chỉnh giữa các loại đối tượng. Mỗi pixel Light only thuộc đúng một mask $L_i$. Bỏ qua mask $L_i$ rỗng.

### V.2. Chọn điều kiện và tham số [8, 9]

| Mã | Điều kiện | Strength | CFG | Depth scale | Gain |
|---|---|---:|---:|---:|---:|
| A | Ban ngày âm u | 0,60 | 6,5 | 0,85 | 0,80 |
| B | Mưa nhẹ, mặt đường ướt | 0,65 | 7,0 | 0,90 | 0,68 |
| C | Chạng vạng | 0,70 | 7,0 | 0,90 | 0,42 |
| D | Cảnh đêm | 0,80 | 7,5 | 1,00 | 0,18 |

B1–B3 dùng chung bốn điều kiện A/B/C/D. Với mỗi nguồn, xáo trộn các mã theo vòng không hoàn lại. Trong vòng, ưu tiên mã có ít slot nhất của lớp, hòa theo thứ tự đã xáo trộn. Mỗi nguồn Tail đủ điều kiện được yêu cầu một lần cho từng mã. Với Medium, giữ cùng số slot trên mỗi nguồn giữa B1–B3. Các lần lặp dùng noise seed riêng. Lưu riêng mã yêu cầu và mã thực thi.

- Đặt $E=R\cup L$. Yêu cầu $E$ chiếm ít nhất 5% và dưới 100% khung hình, còn pixel ở latent. A cần ít nhất 5% ảnh là trời/mây thuộc $R$. B cần ít nhất 5% là đường/vỉa hè thuộc $R$ để tạo phản xạ. C/D cần ít nhất 5% trong $R$ thuộc trời, mây, đường hoặc vỉa hè. D cần $\operatorname{median}(Y')>0.25$ trên toàn ảnh nguồn trước gain, với $Y'=0.2126R'+0.7152G'+0.0722B'$ từ các kênh sRGB chuẩn hóa về $[0,1]$. Khi chỉ còn $L$, không coi đổi sáng là ảnh mưa hoặc đêm.
- Nếu không đạt, thử mã khả thi kế tiếp trong A/B/C/D theo hoán vị nguồn, ưu tiên mã chưa dùng. Nếu không có mã phù hợp, chỉ đổi phơi sáng. Covered Scene không tham gia quyết định routing. Chọn gain không lặp theo hoán vị riêng từng nguồn từ 0,55 / 0,70 / 0,85 / 1,15. Chỉ chọn nhánh này theo tính khả thi trước sinh.
- Ảnh tham chiếu $b_a$ thu được bằng cách nhân RGB tuyến tính của nguồn với gain, chặn trong [0,1] rồi đổi lại sRGB và chép nguyên byte nguồn trên UI đã che. Giữ nội dung ngoài mask theo $b_a$. Gain không mô phỏng được đèn, bóng đổ hay phản xạ phức tạp.

**Prompt SD1.5.** Ghép phần đầu, nội dung theo mã và phần cuối. Không chèn tên quốc gia. Kiểm tra giới hạn 77 token.

| Thành phần | Nội dung |
|---|---|
| prefix | Realistic street-level photograph of the same place, same viewpoint and road layout. |
| A | Overcast daytime, layered grey clouds, soft diffuse daylight, clear visibility. |
| B | Light rain, subtle rain streaks, damp road with faint reflections, clear visibility. |
| C | Blue hour just after sunset, cool twilight sky, soft fading daylight, visible road details. |
| D | Nighttime street scene, dark sky, realistic low light, subtle illumination from existing sources, visible road details. |
| suffix | Natural textures, consistent exposure, documentary photography. |
| negative | illustration, painting, CGI, oversaturation, distorted perspective, warped road, new signs, invented text, watermark, fog wall, snow, flood, heavy blur |

### V.3. Cấu hình và đường truyền ảnh

| Thành phần | Cấu hình |
|---|---|
| Depth Anything V2 [10] | `depth-anything/Depth-Anything-V2-Base-hf`, bản sao cạnh ngắn 518, bội 14, giữ tỷ lệ. Trả depth về ảnh gốc, chuẩn hóa theo P2–P98, chặn [0,1], gần sáng xa tối, lặp 3 kênh |
| ControlNet [11] | `lllyasviel/control_v11f1p_sd15_depth`, latent 4 kênh, điều khiển toàn bộ bước hoạt động, tắt guess mode |
| Inpainting [12] | `stable-diffusion-v1-5/stable-diffusion-inpainting`, U-Net 9 kênh gồm 4 latent nhiễu + 1 mask + 4 latent ảnh che |
| DPM-Solver++ [13] | Multistep bậc 2, midpoint, epsilon, lower-order final, tắt Karras và thresholding. 50 bước trước strength, A/B/C/D lần lượt 30/32/35/40 bước hoạt động |
| Số học | Batch 1. U-Net, ControlNet, text encoder FP16. VAE, ghép pixel và tính metric FP32. Tắt TF32 |

**Giữ nguyên độ phân giải gốc.** Chỉ reflection-pad cạnh phải và dưới cho chia hết cho 8. Mask sửa pad 0, mask giữ pad 1. Không resize hoặc crop ảnh nguồn trước diffusion. Không tự hạ độ phân giải khi thiếu bộ nhớ.

| Nguồn | Pad phải, dưới | VAE và diffusion | Latent $C\times H'\!/8\times W'\!/8$ | PNG cuối |
|---|---|---|---|---|
| 1536 × 662 | 0, 2 | 1536 × 664 | 4 × 83 × 192 | 1536 × 662 |
| 1030 × 703 | 2, 1 | 1032 × 704 | 4 × 88 × 129 | 1030 × 703 |

### V.4. Ghép ảnh theo ba mức

VAE encode $b_a$ và bản đã che $E$. Inpainting dùng mask $E$ để sinh **một ảnh đề xuất** $z$ với ControlNet Depth. Sau decode và cắt pad, chỉ phần $R$ nhận RGB sinh trực tiếp. Phần $L$ chỉ dùng thông tin sáng tần số thấp của $z$ để điều chỉnh ảnh thật. Đây là bước ghép ngoài U-Net, không yêu cầu scheduler hỗ trợ strength theo pixel.

Trong RGB tuyến tính, đặt $Y$ là độ chói theo trọng số (0,2126, 0,7152, 0,0722). $G$ là lọc Gaussian với $\sigma=\max(3,0.02\min(H,W))$. Tính riêng $h_i$ trên từng mask $L_i$ không rỗng sau khi phân xử giao nhau theo V.1 để tránh lấy ánh sáng từ vùng lân cận.

$$
\mu_i(v)=\frac{G(L_iY(v))}{G(L_i)+10^{-6}},\qquad
h_i=\operatorname{clip}\left(\frac{\mu_i(z)+0.01}{\mu_i(b_a)+0.01},0.80,1.20\right).
$$

| Vùng | Giá trị đích trước làm mềm biên | Điều được giữ |
|---|---|---|
| $K$ | $b_a$ | Pixel sau gain chung, không nhận nội dung sinh |
| $L_i$ | $\operatorname{clip}(h_i b_a,0,1)$ | Chi tiết nguồn, nhân cùng hệ số cho ba kênh, đổi sáng cục bộ tối đa ±20% |
| $R$ | $z$ | Cho phép thay đổi ngoại quan theo prompt và depth |

Trong từng vùng sửa, tăng tuyến tính trọng số giá trị đích từ 0 tại biên tới 1 cách biên $r$ pixel, phần còn lại lấy từ $b_a$. Chuyển về sRGB 8 bit, sao chép lại byte $b_a$ trên $K$, lưu PNG và mở kiểm tra kích thước. Nhánh chỉ đổi phơi sáng trả trực tiếp $b_a$. Nguyên tắc phục hồi chi tiết tham khảo [14]. Nhánh Light only là đề xuất cần đánh giá về viền ghép, bóng và ánh sáng ban đêm.

Vùng UI đã che nằm ngoài mask inpaint và feather. Trước khi lưu PNG của T, B1, B2, B3 hoặc exposure fallback, kiểm tra byte sRGB trên UI bằng đúng nguồn đã che. Các nút bên trái phải giữ RGB `(128,128,128)`.

### V.5. Stage 3 pipeline

```mermaid
flowchart TD
    A["Ảnh gốc và điều kiện yêu cầu"] --> C["Trần theo điều kiện"]
    B["Điểm vùng và cờ Stage 2"] --> M["Chọn quyền thấp nhất"]
    C --> M
    M --> T{"Đủ diện tích và đúng loại vùng?"}
    T -->|Không| F["Thử mã hợp lệ khác rồi đổi phơi sáng nếu hết mã"]
    F -->|Còn mã| C
    T -->|Có| D["Inpainting có depth trên R và L"]
    D --> R["R · lấy RGB sinh"]
    D --> L["L · chỉ lấy thay đổi sáng mượt"]
    M --> K["K · giữ ảnh tham chiếu"]
    R --> O["Ghép ba vùng ở kích thước gốc"]
    L --> O
    K --> O
    O --> Q["PNG cùng kích thước để kiểm tra kỹ thuật"]
    F -->|Hết mã| Q
```


### V.6. Technical Validation and Budget Matching

Áp dụng cùng quy trình cho T và B1–B3. Real Only dùng toàn bộ train thật.

1. **Kiểm tra kỹ thuật.** Kiểm tra ID nguồn, nhãn, kích thước, khả năng giải mã, pixel hữu hạn và trùng pixel với train thật hoặc trong cùng pool. Sửa lỗi kỹ thuật và chạy lại đúng cấu hình khi cần.
2. **Chốt pool.** Giữ toàn bộ đầu ra hợp lệ và duy nhất. Xử lý trùng theo thứ tự class/slot cố định. Lưu hash, kết quả kiểm tra và lý do slot thiếu. Báo số yêu cầu, số hợp lệ, số duy nhất, số trùng, tỷ lệ hoàn thành và tỷ lệ chỉ đổi phơi sáng theo phương pháp và nhóm lớp. Chỉ ghi `full_budget` khi mọi lớp đủ $B_c$.
3. **Xử lý thiếu ngân sách.** Trình người dùng báo cáo và chốt cách tiếp tục trước khi khóa manifest chính thức. Giữ nguyên seed và gain của slot, tránh tự sinh bù hoặc nhân bản ảnh.

| So sánh | Manifest dùng để đánh giá |
|---|---|
| RQ1 | Real Only dùng toàn bộ train thật. B3 thêm toàn bộ ảnh B3 hợp lệ và duy nhất. Báo số bổ sung thực tế |
| RQ2 | Lấy giao slot hợp lệ của T, B1, B2, B3 theo lớp, ID nguồn và chỉ số slot |

Khóa giao slot cho RQ2 trước khi train. Báo ngân sách giảm và lớp mất toàn bộ slot nếu có. Chỉ tái sử dụng kết quả classifier khi manifest và cấu hình train trùng khớp.

---

## VI. Stage 4 — Synthetic Image Evaluation

**Nhiệm vụ.** Tính và báo cáo sáu metric trên các manifest đã khóa sau kiểm tra kỹ thuật. Stage 4 chỉ đọc dữ liệu. Điểm số không thay đổi danh sách ảnh và không kích hoạt sinh lại.

### VI.1. Image Diversity and Geographic Preservation

Sáu metric dưới đây được báo cáo trên tập augmentation thực nhận của mỗi phương án, sau khi khóa manifest. Gọi $x$ là ảnh train thật, $y$ là ảnh augmentation từ $x$, $S_c$ là tập augmentation của lớp $c$, $S_x$ là tập augmentation cùng ảnh nguồn $x$. Không trộn ảnh thật vào tập cặp synthetic. Giữ nguyên file ảnh gốc và ảnh sinh. Preprocessing bản sao khi tính metric không thay đổi ảnh trong pool.

#### VI.1.1. Image Diversity

Dùng LPIPS-Alex [15], RGB chuẩn hóa $[-1,1]$. $d_L$ là LPIPS toàn ảnh. Để tính cặp giữa cả hai kích thước nguồn, dùng bản sao fit 768 × 384 (bilinear antialias, giữ tỷ lệ, letterbox giữa bằng RGB 0,5) cho mọi phép đo LPIPS báo cáo. Không resize file ảnh sinh.

| Metric | Công thức | Ý nghĩa |
|---|---|---|
| Source-to-Synthetic LPIPS | $d_L(x,y)$, trung bình các slot trong lớp | Mức thay đổi so với ảnh nguồn |
| Intra-class Pairwise LPIPS | $\frac{2}{m_c(m_c-1)}\sum_{i<j}d_L(y_i,y_j)$, $m_c=\lvert S_c\rvert$ | Đa dạng giữa các ảnh sinh cùng lớp |
| Intra-source Pairwise LPIPS | $\frac{2}{m_x(m_x-1)}\sum_{i<j}d_L(y_i,y_j)$, $m_x=\lvert S_x\rvert$ | Đa dạng giữa các biến thể từ cùng một nguồn |

Tính mỗi cặp không thứ tự đúng một lần. Intra-source lấy trung bình trên các nguồn hợp lệ trong lớp, không gộp tất cả cặp từ mọi nguồn để tránh ưu tiên nguồn có nhiều biến thể. Nếu không đủ hai ảnh, pairwise LPIPS ghi NA. LPIPS cao thể hiện khác biệt cảm nhận lớn hơn, nhưng không tự chứng minh ảnh chân thực hay đúng nhãn.

#### VI.1.2. Geographic Preservation

| Metric | Công thức / cách tính | Mong muốn |
|---|---|---|
| DINOv3 Cosine Similarity | $\frac{f(x)^\top f(y)}{\lVert f(x)\rVert_2\lVert f(y)\rVert_2}$, dùng cùng backbone và preprocessing Stage 2 (mục IV.2) | Cao, bảo toàn tương đồng đặc trưng thị giác |
| Depth Consistency | $1-\frac{1}{\lvert V\rvert}\sum_{p\in V}\lvert \widetilde D_x(p)-\widetilde D_y(p)\rvert$ | Cao, giữ cấu trúc chiều sâu tương đối |
| Protected Region Pixel Error | $\max_{p\in K,\,j\in\{R,G,B\}}\lvert y_j(p)-b_{a,j}(p)\rvert$ trên sRGB 8 bit | Bằng 0, xác minh ghép vùng Keep |

**Depth Consistency.** Dùng Depth Anything V2 của Stage 3 cho cả nguồn và ảnh sinh, đưa depth map về kích thước gốc. $V$ là pixel hợp lệ ngoài mask trời/mây của ảnh nguồn, dùng chung cho các biến thể cùng nguồn. Chuẩn hóa riêng từng depth map theo P2–P98 trên $V$, chặn $[0,1]$. Nếu $V$ rỗng hoặc khoảng P2–P98 không dương, ghi NA. Điểm trong $[0,1]$, chỉ phản ánh độ nhất quán depth tương đối dự đoán, không chứng minh cấu trúc 3D thật.

**Protected Region Pixel Error.** So với ảnh tham chiếu $b_a$ sau gain chung, không so với RGB nguồn chưa đổi sáng. Đo sau khi lưu PNG và đọc lại. Báo lỗi tối đa, tỷ lệ ảnh lỗi và diện tích K trung bình. Ghi NA nếu K rỗng hoặc không có cơ chế mask K (T hoặc exposure-only fallback). Kiểm tra riêng T/fallback phải bằng ảnh tham chiếu. Đây là kiểm tra tính đúng đắn của hành vi Keep, không phải chỉ số xếp hạng chất lượng. DINOv3/Depth Consistency cũng chỉ là chỉ báo bảo toàn đặc trưng, không xác nhận quốc gia.

#### VI.1.3. Reporting Protocol

- Báo riêng Tail và Medium. Tính trung bình metric trong từng lớp, sau đó trung bình không trọng số trên các lớp có metric hợp lệ. Báo số slot, lớp, nguồn hoặc cặp hợp lệ và tỷ lệ fallback. Không gán 0 cho NA.
- Đối chiếu T, B1–B3 trên giao slot RQ2 đã khóa. Các phương án dùng cùng nguồn và ngân sách thực nhận trong RQ2. Báo sáu metric trên toàn bộ ảnh augmentation thực nhận và tách riêng nhánh diffusion để hiểu ảnh hưởng của fallback. Khi so riêng nhánh diffusion giữa hai phương án, dùng giao slot diffusion của cả hai.
- Real Only không có ảnh augmentation nên không tính sáu metric này. T không có mask K. Các metric có cặp ảnh và depth vẫn tính bình thường.
- Mỗi pool chỉ đánh giá một lần, không nhân ba theo seed classifier. Không dùng validation/test để xây dựng cặp hay chọn ảnh.

| Method | Source LPIPS | Intra-class LPIPS | Intra-source LPIPS | DINO Cosine | Depth Consistency | Keep Pixel Error |
|---|---:|---:|---:|---:|---:|---:|
| T | — | — | — | — | — | NA |
| B1 | — | — | — | — | — | — |
| B2 | — | — | — | — | — | — |
| **B3** | — | — | — | — | — | — |

Mẫu bảng cho mỗi nhóm trong RQ2. Các số liệu mô tả ảnh hợp lệ kỹ thuật trong pool đã khóa. Đọc cùng tỷ lệ hoàn thành, Tail F1 và Medium F1 để đánh giá hiệu quả thực tế.

### VI.2. Stage 4 pipeline

```mermaid
flowchart TD
    A["Manifest đã khóa theo RQ"] --> B["Ghép nguồn và đầu ra"]
    A --> C["Nhóm theo lớp và nguồn"]
    B --> D["LPIPS nguồn và ba chỉ số bảo toàn"]
    C --> E["Hai chỉ số LPIPS theo cặp"]
    D --> F["Tổng hợp theo lớp"]
    E --> F
    F --> G["Báo cáo Tail và Medium"]
```


## VII. Stage 5 — Downstream Classification and Evaluation

**Nhiệm vụ.** Đo hiệu quả tăng cường trên ảnh thật. Ba lượt train đọc cùng bộ ảnh, chỉ thay seed classifier. Mỗi lượt chọn checkpoint bằng validation và dùng test một lần để báo đủ bốn chỉ số.

| Hạng mục | Giá trị |
|---|---|
| Classifier [16] | EfficientNet-B0, ImageNet-1K V1, fine-tune toàn bộ, dropout 0,2, head 1280 → 124 |
| Input classifier | Fit 896 × 384, bilinear antialias, letterbox giữa bằng mean ImageNet, chuẩn hóa ImageNet. Không ghi đè ảnh gốc |
| Huấn luyện | 20 epoch, batch 128, giữ batch cuối, mỗi epoch duyệt đủ một lần không hoàn lại. FP32, AMP/TF32 tắt |
| Loss bảng chính RQ1/RQ2 | Cross-entropy không trọng số (CE), không label smoothing, Mixup, CutMix, weighted sampler hay augmentation trực tuyến |
| Optimizer | AdamW, LR 0,0003, weight decay 0,0001, betas (0,9 và 0,999), epsilon $10^{-8}$ |
| Scheduler | Theo bước optimizer. Warmup tuyến tính một epoch từ 0,1 lần LR, sau đó cosine tới $10^{-6}$ |
| DataLoader | 4 worker, pin memory, prefetch 2, không giữ worker qua epoch |
| Chọn model | Validate sau mỗi epoch. So Macro-F1 toàn validation chưa làm tròn. Mỗi seed đánh giá test đúng một lần bằng checkpoint tốt nhất |

Tính TP, FP, FN từ ma trận nhầm lẫn 124 × 124 **trước khi** lọc nhóm. Với split $S$, lấy $G_S$ gồm các lớp trong nhóm $G$ có ít nhất một nhãn thật tại $S$.

$$
F1_c=\frac{2TP_c}{2TP_c+FP_c+FN_c},\qquad
F1(G,S)=\frac{1}{\lvert G_S\rvert}\sum_{c\in G_S} F1_c.
$$

Tail F1, Medium F1 và Head F1 là trung bình không trọng số trong nhóm. Macro-F1 dùng mọi lớp có support, không lấy trung bình ba điểm nhóm. Nhóm rỗng ghi NA. Báo số ảnh và số lớp được đánh giá.

| Phương pháp | Tail F1 ↑ | Medium F1 ↑ | Macro-F1 ↑ | Head F1 ↑ |
|---|---:|---:|---:|---:|
| GeoCERA | — | — | — | — |

Báo từng seed và trung bình ± SD mẫu của ba seed theo %. Với RQ1, báo B3 trừ Real Only. Với RQ2, báo B3 trừ T và từng bước B1−T, B2−B1, B3−B2. Báo chênh lệch ghép cặp từng seed theo điểm phần trăm. SD chỉ phản ánh biến động huấn luyện trên cùng dữ liệu. Đánh giá khả năng nhận diện ban đêm cần tập test đêm thật có nhãn.


### VII.1. Stage 5 pipeline

```mermaid
flowchart TD
A["Train thật"] --> M["Khóa tập train theo phương án"]
    B["Ảnh bổ sung nếu có"] --> M
    M --> C["Ba lượt EfficientNet-B0 độc lập"]
    C --> D["Checkpoint tốt nhất từng seed"]
    V["Validation Macro-F1"] --> D
    D --> E["Đánh giá bốn điểm F1"]
    T["Test thật"] --> E
    E --> O["Trung bình, SD và chênh lệch theo cặp"]
```

### VII.2. Additional Experiments

Ba cấu hình bổ sung dưới đây dùng chung kiến trúc classifier, giao thức train, phân nhóm Head/Medium/Tail trước augmentation, Validation Macro-F1 chưa làm tròn để chọn checkpoint và ba classifier seed đã khóa. Test chỉ dùng cho lần đánh giá cuối của mỗi run. Dùng cùng bốn F1 và cách tổng hợp từng seed, trung bình ± SD mẫu và chênh lệch ghép cặp. Báo trong bảng bổ sung, giữ nguyên RQ1, RQ2 và CE của bảng chính.

| Cấu hình | Manifest Train | Loss | So sánh bổ sung |
|---|---|---|---|
| Real Only + LA | Manifest Real Only của RQ1 | Training-time LA | Với Real Only dùng CE |
| GeoCERA (B3) + LA | Manifest B3 đầy đủ của RQ1 gồm Train thật và pool B3 thực nhận | Training-time LA | Với B3 của RQ1 dùng CE |
| Photometric RandAugment | Train thật cộng pool Photometric RandAugment khớp slot thực nhận của B3 trong RQ1 | CE không trọng số | Với B3 của RQ1 dùng CE |

**Logit Adjustment (LA).** Với manifest $D_e$ của cấu hình $e$, đặt $n_{e,c}$ bằng số bản ghi train mang nhãn $c$ và $\pi_{e,c}=n_{e,c}/\lvert D_e\rvert$. Tính trên manifest thực tế của từng cấu hình, gồm cả ảnh sinh B3 đã được nhận đối với B3 + LA. Training-time LA đưa $z_c+\tau\log\pi_{e,c}$ vào CE với $\tau=1.0$. Validation và Test phân loại bằng raw logits $z_c$. Khóa vector prior theo thứ tự 124 class ID cùng hash manifest trước khi train. Nhánh B3 + LA dùng lại pool B3 đã khóa của RQ1. [Menon et al., Long-Tail Learning via Logit Adjustment, mục 5.1 và 5.3](https://arxiv.org/pdf/2007.07314)

**Photometric RandAugment.** Từ mỗi slot hợp lệ và duy nhất của B3 trong RQ1, đọc đúng ảnh nguồn Train thật đã che UI rồi xuất một ứng viên PNG cùng kích thước. Chỉ lấy mẫu trong Brightness, Contrast, Color, Sharpness và AutoContrast. Đề xuất $N=2$, $M=9$ trên 31 mức từ 0 đến 30. Hai phép được lấy đều, độc lập, có hoàn lại và áp dụng theo thứ tự lấy mẫu. Với bốn phép có cường độ, lấy dấu $s\in\{-1,+1\}$ đều và dùng hệ số $1+s\,0.9M/30$, tức $0.73$ hoặc $1.27$. AutoContrast dùng phép chuẩn với cường độ cố định. Chuỗi hai phép và mức 9 giới hạn mức thay đổi mỗi bước để giữ chi tiết địa lý. Đây là cấu hình đề xuất cố định cho đối chứng photometric. [Cubuk et al., RandAugment, mục 3–4](https://arxiv.org/pdf/1909.13719) · [Cấu hình và thang cường độ Torchvision 0.23](https://github.com/pytorch/vision/blob/v0.23.0/torchvision/transforms/autoaugment.py#L268-L344)

Sinh offline một lần và dùng chung pool cho ba seed classifier. Dùng seed con tất định theo class/source/slot, ghi thứ tự phép, dấu và cường độ. Giữ nguyên byte RGB vùng UI đã che và đọc lại PNG để kiểm tra. Phiên bản đủ điều kiện so sánh ghép phải khớp từng class/source/slot với pool B3 thực nhận của RQ1. Nếu ảnh lỗi hoặc trùng khiến thiếu slot, báo độ phủ và chờ quyết định trước khi báo kết quả như một so sánh cùng ngân sách.

## VIII. Experiment Matrix and Ablation Study

Bảng chính RQ1/RQ2 có **5 cấu hình × 3 seed = 15 lượt classifier** nếu B3 dùng chung manifest. Nếu giao slot RQ2 làm thay đổi manifest B3, bảng chính có **18 lượt**. Ba cấu hình trong mục VII.2 thêm **9 lượt** ở cả hai trường hợp. Ma trận chính thức có **24–27 lượt classifier**, chưa tính benchmark SOTA và pilot. Mỗi bộ ảnh chỉ sinh một lần.

**Phân biệt Stage và Experiment.** Stage 0–5 là các giai đoạn liên tiếp của một pipeline. B1–B3 là những cấu hình ablation của cùng pipeline, không phải các giai đoạn sinh ảnh nối tiếp. Stage 0–2 chuẩn bị dữ liệu, mask và điểm vùng. Stage 3 mới sinh và ghép ảnh. Sau khi kiểm tra kỹ thuật và khóa pool, Stage 4 tính metric. Stage 5 huấn luyện classifier. Mỗi ablation thay đổi đúng chính sách chỉ định dưới đây, rồi chạy phần sinh ảnh tương ứng.

### VIII.1. Experiment configurations

| Experiment | Configuration | Research question |
|---|---|---|
| Real Only | Toàn bộ ảnh train thật | RQ1 · mốc gốc |
| T — Exposure Only | Cùng nguồn và gain thực thi của B3, không diffusion | RQ2 · T vs B3, hiệu quả tổng thể ngoài đổi sáng |
| B1 — Semantic Prior | Trần ngữ nghĩa + cờ chung, không chấm quyền theo vùng | RQ2 · đối chứng không dùng XAI theo vùng |
| B2 — Target-Only Scoring | B1 + điểm vùng target-only | RQ2 · B1 vs B2 đo XAI theo vùng |
| **B3 — Full GeoCERA** | Semantic prior + XAI theo margin target–confuser, đủ A/B/C/D | RQ1 và RQ2 · phương pháp đầy đủ |

### VIII.2. Controlled ablations

| Cặp đối chứng | Thành phần thay đổi | Giả thuyết cần kiểm chứng |
|---|---|---|
| T → B1 | Inpainting có semantic prior và ControlNet Depth | Tăng đa dạng hơn chỉ đổi phơi sáng |
| B1 → B2 | XAI target-only theo vùng | Quyết định quyền chỉnh thích ứng giúp bảo toàn đặc trưng hữu ích |
| B2 → B3 | Thêm confuser vào hàm chấm điểm vùng | Bảo vệ tốt hơn các vùng giúp phân biệt quốc gia tương đồng |

Đọc đồng thời sáu metric Stage 4, chẩn đoán thay đổi mask/route và bốn F1 trên ảnh test thật. Không mặc định mỗi thành phần đều cải thiện điểm. Ablation kiểm chứng giả thuyết. T ghép gain với B3. Khi B1 dùng mã khác B3, báo tỷ lệ lệch gain và phân tích thêm các cặp cùng gain. T → B1 đánh giá cả nhóm thành phần inpainting có kiểm soát, không tách riêng đóng góp của ControlNet hoặc semantic prior.

### VIII.3. Generation and artifact reuse

- T không chạy diffusion, dùng ảnh tham chiếu của slot B3. B1, B2, B3 dùng chung split, artifact Stage 1, điểm Stage 2, nguồn, seed ban đầu và ngân sách. Các biến thể khác chính sách vùng sửa ở Stage 3. Mỗi biến thể có pool riêng.
- Một synthetic pool cố định dùng chung cho ba seed classifier. Không sinh lại ảnh cho từng seed.
- Chốt số slot pilot sau khi đo throughput trên UIT và thống nhất ngân sách. Ưu tiên một tập con cố định từ slot manifest Train, bao phủ Tail/Medium, cố gắng đại diện mọi lớp đủ điều kiện, bốn điều kiện yêu cầu A/B/C/D và cả hai trạng thái cờ thận trọng. Các candidate dùng cùng nguồn, slot và noise seed, còn classifier dùng toàn bộ Train thật cộng giao slot hợp lệ. Kết quả trên tập con có thể khác khi tăng lên toàn ngân sách.

**Kiểm tra tác động của XAI trong RQ2.** Khi sinh ảnh, lưu mask và mã thực thi của B1–B3 theo cùng nguồn, mã yêu cầu và noise ban đầu. Sau khi khóa manifest, đối chiếu B1–B2 và B2–B3 trên toàn bộ slot có đầu ra hợp lệ kỹ thuật. Báo tỷ lệ pixel đổi quyền K/L/R, tỷ lệ slot đổi điều kiện và tỷ lệ chuyển sang chỉ đổi phơi sáng. Tách Tail, Medium và nhóm StreetCLIP đoán sai. Nếu quyết định chỉnh sửa giống nhau, kiểm tra tính tái lập trước khi quy chênh lệch F1 cho XAI.

### VIII.4. Ablation pipeline

```mermaid
flowchart TD
    A["Stage 0–2 · Thông tin dùng chung"] --> B["B1 · Semantic Prior"]
    A --> C["B2 · Target-only XAI"]
    A --> D["B3 · Confuser-aware XAI"]
    B --> E["Stage 3 · Ảnh B1"]
    C --> F["Stage 3 · Ảnh B2"]
    D --> G["Stage 3 · Ảnh B3"]
    D --> T["T · Cùng gain với B3"]
    E --> M["Kiểm tra kỹ thuật và khóa giao slot RQ2"]
    F --> M
    G --> M
    T --> M
    M --> N["Stage 4 · Sáu metric ảnh"]
    M --> O["Stage 5 · F1 trên test thật"]
```


## IX. Reproducibility and Resume

| Phạm vi | Dữ liệu cần khóa |
|---|---|
| Chung cho dự án Geo | Inventory, ánh xạ nhãn, split manifest và SHA-256, ngân sách từng lớp, ba seed classifier, cấu hình và revision trọng số |
| Stage 1–4 | Prototype, top 5 confuser, mask, cờ thận trọng, điểm vùng, kế hoạch slot, prompt, seed con, kết quả kiểm tra kỹ thuật, hash pixel và manifest đã nhận |
| Stage 5 | Hash manifest train và split, trạng thái model, optimizer, scheduler, epoch, bước optimizer, batch kế tiếp, hoán vị sampler, RNG Python/NumPy/PyTorch CPU và CUDA, seed worker, best score và best epoch |

- **Sinh ảnh.** Chỉ bỏ qua slot đã hoàn tất khi hash nguồn, cấu hình và đầu ra khớp. Xử lý trùng theo thứ tự lớp và slot. Classifier chỉ đọc bộ ảnh đã khóa.
- **Huấn luyện.** Lưu sau một bước optimizer và scheduler hoàn tất. Ghi tệp tạm, kiểm tra checksum rồi đổi tên nguyên tử. Giữ checkpoint hợp lệ gần nhất và checkpoint tốt nhất riêng biệt.
- **Resume.** Xác minh hash, khôi phục toàn bộ trạng thái và vị trí batch đã tiêu thụ. Bỏ hàng đợi prefetch, tái tạo từ hoán vị đã lưu. Không huấn luyện lại batch đã cập nhật. Kiểm tra chạy ngắt và chạy liên tục cho cùng thứ tự batch, LR và checkpoint trên cùng môi trường.

## X. References

1. [Grounded SAM: Assembling Open-World Models for Diverse Visual Tasks](https://arxiv.org/pdf/2401.14159) (2024).
2. [SAM 2: Segment Anything in Images and Videos](https://arxiv.org/pdf/2408.00714) (2024).
3. [GeoRC: A Benchmark for Geolocation Reasoning Chains](https://arxiv.org/pdf/2601.21278) (2026).
4. [GaGA: Towards Interactive Global Geolocation Assistant](https://arxiv.org/pdf/2412.08907) (2024).
5. [Object-Level Explanations for Image Geolocation Models: a GeoGuessr use-case](https://arxiv.org/pdf/2605.00912) (2026).
6. [DINOv3](https://arxiv.org/pdf/2508.10104) (2025).
7. [Learning Generalized Zero-Shot Learners for Open-Domain Image Geolocalization](https://arxiv.org/pdf/2302.00275) (2023).
8. [AdaptVPR: Route-Aware Hard Positive Generation for Robust Visual Place Recognition](https://arxiv.org/pdf/2609.04369) (2026).
9. [One-Step Image Translation with Text-to-Image Models](https://arxiv.org/pdf/2403.12036) (2024).
10. [Depth Anything V2](https://arxiv.org/pdf/2406.09414) (2024).
11. [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/pdf/2302.05543) (2023).
12. [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/pdf/2112.10752) (CVPR 2022).
13. [DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models](https://arxiv.org/pdf/2211.01095) (2022).
14. [Preserve the Hard, Regenerate the Rest: Uncertainty-Guided Synthetic Training Data Augmentation with Diffusion Models](https://arxiv.org/pdf/2606.31603) (2026).
15. [The Unreasonable Effectiveness of Deep Features as a Perceptual Metric](https://arxiv.org/pdf/1801.03924) (2018).
16. [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/pdf/1905.11946) (2019).
