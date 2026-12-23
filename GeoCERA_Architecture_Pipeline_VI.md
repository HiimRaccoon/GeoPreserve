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
| Trạng thái | Kiến trúc Stage 3 đã cập nhật theo R4.2 (Bounded Adaptive Strength) làm baseline khởi đầu cho official pilot; các ngưỡng và siêu tham số chính thức chờ xác nhận qua pilot |

## I. Architecture and Research Questions

```mermaid
flowchart TD
    S["0. Chia theo lớp và khóa manifest"] --> R["Train thật"]
    R --> EL["Eligible sources · loại singleton gốc và head"]
    EL --> A["1. GroundingDINO và SAM2"]
    R --> B["DINOv3 · tìm quốc gia tương đồng"]
    A --> C["2. Prior và StreetCLIP · điểm bằng chứng và cờ thận trọng"]
    B --> C
    EL --> D["Depth Anything V2"]
    C --> E["3. Routing, quyền K/L/R và Strength Map R4.2"]
    D --> G["Differential Diffusion · SD1.5 Inpainting và ControlNet Depth"]
    E -->|Khả thi| G
    E -->|Không có vùng phù hợp| F["Chỉ đổi phơi sáng"]
    G --> J["3. Light-aware Compositing K/L/R"]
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

Chạy từng dòng prompt riêng. Vùng chưa biết và vùng có mask rỗng không được tự cấp quyền sửa. Hai prompt vạch được chạy riêng từng cụm. Đối với ứng viên T1 từ nhánh vạch, gồm `unknown:road` và `unknown:lane`, nếu vùng giao chiếm ít nhất một nửa mask ứng viên và một nửa hợp mặt đường/vỉa hè T2, chỉ giữ phần ngoài hợp T2 và pixel có dấu hiệu sơn trong phần giao. So độ sáng với phép mở hình thái 9×9 theo tọa độ gốc. Giữ pixel có độ tương phản cục bộ ít nhất 18 mức 8 bit và đạt điều kiện trắng (min RGB ≥115, khoảng kênh ≤60) hoặc vàng (R≥115, G≥90, G−B≥18). Giữ nguyên ứng viên không đạt tiêu chí trùng mặt đường và các nhãn T1 khác. Nở vùng bảo vệ theo công thức gốc. Toàn bộ model Stage 1–4 đóng băng. Dùng FP32 ngoài các khối FP16 ở V.5.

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

Nếu phép làm mờ mặt đường khiến chênh lệch giảm từ 0,050 còn 0,018 thì vùng này đóng góp 0,032 vào khả năng phân biệt theo model ($u=3{,}20>1$), nên bị khóa ở mức Keep. Khi phần đường còn sửa được quá nhỏ để mô phỏng mưa, Stage 3 chuyển sang điều kiện khả thi khác. Nếu cùng loại mặt đường ở ảnh thứ hai cho điểm yếu hơn ($u\le 0{,}5$), hệ thống không chỉ cấp quyền Inpaint mà còn điều biến cường độ sinh liên tục theo $u$: ví dụ bầu trời có $u=0{,}001/0{,}006\approx 0{,}167$ ($u_{\mathrm{norm}}\approx 0{,}333$) nhận strength khởi tạo $s\approx 0{,}45+0{,}35(1-0{,}333)=0{,}683$, trong khi một đoạn đường đủ điều kiện Inpaint nhưng có $u=0{,}25$ ($u_{\mathrm{norm}}=0{,}50$) chỉ nhận $s=0{,}00+0{,}35(1-0{,}50)=0{,}175$. Đó là khác biệt giữa điều khiển thích ứng theo từng vùng của từng ảnh và áp một danh sách hoặc cường độ cố định toàn ảnh.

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

## V. Stage 3 — Evidence-Guided Spatially Adaptive Diffusion Inpainting

**Nhiệm vụ.** Từ một ảnh train thật đã che UI, điều kiện thời tiết đích và bảng bằng chứng Stage 2, tạo ra một ảnh tăng cường cùng độ phân giải gốc. Kiến trúc Stage 3 sau chỉnh sửa (baseline **R4.2 — Bounded Adaptive Strength**) thay thế cơ chế sinh theo một global strength cố định trên toàn vùng $E=L\cup R$ (kiến trúc gốc G0) bằng bốn bước liên kết: (i) phân quyền rời rạc $K/L/R$, (ii) xây dựng bản đồ cường độ thích ứng có chặn theo lớp ngữ nghĩa trên riêng vùng $R$, (iii) làm mượt không gian bảo toàn biên Neumann và thực thi Differential Diffusion có điều kiện chiều sâu, và (iv) ghép ảnh nhận thức ánh sáng (Light-aware Compositing) ở độ phân giải gốc.

### V.1. Phân quyền vùng (Region Permission) và hai vai trò của bằng chứng XAI

Trong kiến trúc mới, bằng chứng XAI từ Stage 2 đảm nhiệm đồng thời **hai vai trò tách biệt**:

1. **Phân quyền rời rạc (Discrete region permission):** xác định vùng nào bị khóa chi tiết (**Keep**, $K$), vùng nào chỉ được phép điều biến ánh sáng tần số thấp (**Light only**, $L$), và vùng nào được phép sinh lại ngoại quan (**Inpaint**, $R$).
2. **Điều biến cường độ liên tục (Continuous strength modulation):** bên trong riêng vùng $R$ của các phương pháp dùng bằng chứng theo vùng (`B2`, `B3`), điểm chuẩn hóa $u_{\mathrm{norm}}$ điều chỉnh trực tiếp số bước khử nhiễu hiệu dụng tại từng vị trí không gian, thay vì dùng chung một cường độ duy nhất cho cả bầu trời lẫn mặt đường.

Ba mức quyền giữ nguyên thứ tự bảo thủ **Keep < Light only < Inpaint**. Quyền cuối cùng tại mỗi vùng lấy mức thấp nhất giữa (a) trần ngữ nghĩa theo loại đối tượng và điều kiện đích, (b) cờ thận trọng chung Stage 2 (chính sách C2 và cờ `all_scores_uninformative`), và (c) giới hạn từ điểm bằng chứng theo vùng (`B2` dùng $u_i^{(2)}$, `B3` dùng $u_i^{(3)}$; `B1` không đọc giới hạn theo vùng). Khi nhiều mask giao nhau tại cùng một pixel, luôn lấy quyền bảo thủ nhất. Vùng chưa phân loại, vùng T1 đã nở biên và toàn bộ vùng UI đã che luôn thuộc $K$.

| Đối tượng | A · Âm u | B · Mưa | C · Chạng vạng | D · Đêm |
|---|---|---|---|---|
| T1, người, phương tiện, núi, đất, vùng chưa phân loại, UI | Keep | Keep | Keep | Keep |
| Mặt tiền, nhà, cửa hàng, cây, thảm thực vật | Light only | Light only | Light only | Light only |
| Mặt đường và vỉa hè | Light only | Inpaint | Inpaint | Inpaint |
| Bầu trời và mây | Inpaint | Inpaint | Inpaint | Inpaint |

Ba mask rời nhau phủ kín ảnh ở tọa độ gốc gồm $K$, $L$ và $R$. Khi nhiều vùng cùng cấp quyền Light only tại cùng một pixel, giao quyền sở hữu tất định cho vùng có detector score cao nhất; hòa điểm chọn `region_id` nhỏ nhất. Mỗi pixel trong $L$ thuộc đúng một mask $L_i$ (bỏ qua $L_i$ rỗng).

### V.2. Chọn điều kiện, tính khả thi (Routing) và cấu hình khởi đầu

Giữ nguyên cơ chế chọn điều kiện và nhánh Exposure Only đã chốt sau Phase 4 C2 Refresh. B1–B3 dùng chung bốn điều kiện A/B/C/D. Với mỗi nguồn, xáo trộn các mã theo vòng không hoàn lại; trong vòng ưu tiên mã có ít slot nhất của lớp, hòa theo thứ tự đã xáo trộn. Mỗi nguồn Tail đủ điều kiện được yêu cầu một lần cho từng mã; với Medium, giữ cùng số slot trên mỗi nguồn giữa B1–B3. Các lần lặp dùng noise seed riêng. Lưu riêng `requested_condition` và `executed_condition`.

- **Điều kiện khả thi dựa trên K/L/R (Routing eligibility):** đặt $E=R\cup L$. Yêu cầu $E$ chiếm ít nhất $5\%$ và dưới $100\%$ khung hình, đồng thời còn pixel hợp lệ ở lưới latent. Điều kiện `A` yêu cầu ít nhất $5\%$ diện tích ảnh là `sky`/`cloud` thuộc $R$; `B` yêu cầu ít nhất $5\%$ là `road`/`sidewalk` thuộc $R$; `C` và `D` yêu cầu ít nhất $5\%$ trong $R$ thuộc `sky`, `cloud`, `road` hoặc `sidewalk`. Riêng `D` yêu cầu thêm $\operatorname{median}(Y')>0.25$ trên toàn ảnh nguồn trước gain, với $Y'=0.2126R'+0.7152G'+0.0722B'$ từ sRGB chuẩn hóa về $[0,1]$. Nếu không đạt, thử mã khả thi kế tiếp theo hoán vị nguồn (ưu tiên mã chưa dùng); nếu hết mã khả thi thì chuyển sang **Exposure Only** với gain không lặp theo hoán vị riêng từng nguồn từ $\{0{,}55,\; 0{,}70,\; 0{,}85,\; 1{,}15\}$. **Covered Scene** không tham gia quyết định routing.
- **Phân biệt routing eligibility với effective diffusion support:** routing quyết định dựa trên bản đồ quyền $K/L/R$ trước khi xây dựng bản đồ cường độ. Ở kiến trúc thích ứng mới, có thể phát sinh trường hợp biên (edge case) khi một slot đủ điều kiện route theo $K/L/R$ nhưng sau khi tính Strength Map $S_{\mathrm{smooth}}$ và đưa về lưới latent $S_{\mathrm{lat}}$, không còn vị trí nào có cường độ khử nhiễu hữu hiệu ($\max(S_{\mathrm{lat}})\le 0$, ví dụ mọi vùng $R$ là mặt đường có $u_i=\tau_{\mathrm{light}}$ nên $s_i=0$ hoặc nhỏ dưới ngưỡng cắt nhiễu số $10^{-5}$). Trường hợp biên này trả trực tiếp ảnh tham chiếu $b_a$ ở nhánh diffusion với ghi nhận tường minh `effective_active_steps = 0` và cờ chẩn đoán `zero_effective_support = true`; **không** tự đổi route sang Exposure Only do ảnh xấu, điểm metric thấp hay lỗi inference.
- **Ảnh tham chiếu $b_a$:** nhân RGB tuyến tính của ảnh nguồn với `gain` thực thi, chặn trong $[0,1]$, đổi lại sRGB 8 bit và sao chép nguyên byte ảnh nguồn trên toàn bộ vùng UI đã che.

**Cấu hình Stage 3 khởi đầu theo kiến trúc cập nhật (R4.2 baseline).** Bảng dưới phân biệt rõ cấu hình thực thi của kiến trúc mới (đã xác minh từ implementation Round 3–4 và `configs/base.json`) với kiến trúc gốc G0 lịch sử; đây là baseline khởi đầu cho official pilot, **chưa** phải cấu hình siêu tham số cuối cùng (Post-pilot Locked Configuration chỉ được khóa sau khi pilot được nghiệm thu).

| Mã | Điều kiện | CFG | Depth scale | Gain | Strength (G0 lịch sử) | Strength (R4.2 hiện hành) |
|---|---|---:|---:|---:|---|---|
| A | Ban ngày âm u | 6,5 | 0,85 | 0,80 | 0,60 toàn ảnh (30 bước) | Bounded Adaptive Map $S_{\mathrm{smooth}}$ (V.3–V.4) |
| B | Mưa nhẹ, mặt đường ướt | 7,0 | 0,90 | 0,68 | 0,65 toàn ảnh (32 bước) | Bounded Adaptive Map $S_{\mathrm{smooth}}$ (V.3–V.4) |
| C | Chạng vạng | 7,0 | 0,90 | 0,42 | 0,70 toàn ảnh (35 bước) | Bounded Adaptive Map $S_{\mathrm{smooth}}$ (V.3–V.4) |
| D | Cảnh đêm | 7,5 | 1,00 | 0,18 | 0,80 toàn ảnh (40 bước) | Bounded Adaptive Map $S_{\mathrm{smooth}}$ (V.3–V.4) |

*(Ghi chú truy vết: kiến trúc gốc G0 dùng global strength cố định `[0.60, 0.65, 0.70, 0.80]` và prompt cơ bản trong `configs/base.json`. Kiến trúc R4.2 đã được xác nhận giữ nguyên `CFG`, `Depth scale` và `Gain` theo từng điều kiện đúng với code thực thi R4.2 trong `configs/base.json`, nâng cấp sang bộ prompt G1 có negative theo điều kiện, và thay global strength bằng Bounded Adaptive Strength Map kết hợp Differential Diffusion và Light-aware Compositing.)*

**Prompt SD1.5 (bộ prompt G1, áp dụng cho kiến trúc R4.2).** Ghép `prefix + condition prompt + suffix`; negative ghép `negative base + ", " + condition negative`. Không chèn tên quốc gia. Toàn bộ bốn cặp đều đã xác minh dưới giới hạn 77 token của tokenizer SD1.5 (tính cả token đặc biệt).

| Thành phần | Nội dung | Độ dài token (pos / neg) |
|---|---|---:|
| `prefix` | `Realistic street-level photograph of the same place, same viewpoint and road layout.` | — |
| `suffix` | `Natural textures, consistent exposure, documentary photography.` | — |
| `negative` (gốc) | `illustration, painting, CGI, oversaturation, distorted perspective, warped road, new signs, invented text, watermark, fog wall, snow, flood, heavy blur` | — |
| `A` (pos) | `Dense overcast sky completely covered by layered grey clouds, soft diffuse daylight, muted natural colors, soft shadows, atmospheric depth, realistic cloud texture.` | 56 / 49 |
| `A` (neg bổ sung) | `blue sky, direct sunlight, bright sunshine, hard shadows` | — |
| `B` (pos) | `Active light rainfall, visible fine rain streaks, naturally wet road surface, subtle water reflections, dark rain clouds, diffuse daylight, realistic moisture while preserving the original road material.` | 62 / 58 |
| `B` (neg bổ sung) | `sunny weather, dry pavement, harsh sunlight, new lane markings, painted lines, artificial speckles` | — |
| `C` (pos) | `Atmospheric blue hour immediately after sunset, deep blue and violet sky, subtle warm horizon glow, soft fading ambient light, realistic evening shadows, natural twilight color temperature.` | 59 / 55 |
| `C` (neg bổ sung) | `midday sunlight, bright daytime, harsh shadows, oversaturated sunset, new road markings` | — |
| `D` (pos) | `Realistic nighttime photograph, deep dark blue sky, low ambient illumination, subtle illumination from existing light sources, natural nighttime contrast, visible silhouettes and realistic shadow detail.` | 59 / 59 |
| `D` (neg bổ sung) | `daylight, sunlight, daytime shadows, new streetlights, new buildings, new lane markings, glowing road patterns` | — |

### V.3. Bản đồ cường độ thích ứng có chặn (Bounded Adaptive Strength Map — R4.2)

Với mỗi vùng $i$ được cấp quyền `inpaint` ($R$) trong `B2` hoặc `B3` và có điểm bằng chứng hợp lệ $u_i^{(b)}$ ($b\in\{2,3\}$) từ Stage 2, chuẩn hóa tuyến tính theo biên bằng chứng `light_boundary` ($\tau_{\mathrm{light}}=0{,}5$ là giá trị khởi đầu hiện tại):

$$
u_{\mathrm{norm},i}^{(b)} = \operatorname{clip}\!\left(\frac{u_i^{(b)}}{\tau_{\mathrm{light}}},\; 0,\; 1\right), \qquad \tau_{\mathrm{light}} = 0{,}5.
$$

Vì Stage 2 đã hạ mọi vùng có $u_i^{(b)} > \tau_{\mathrm{light}}$ xuống tối đa `light_only`, các vùng đạt quyền `inpaint` hợp lệ đều có $u_i^{(b)} \in [0, \tau_{\mathrm{light}}]$, khiến $u_{\mathrm{norm},i}^{(b)}$ trải tự nhiên trên $[0, 1]$ mà không cần ngưỡng chuẩn hóa tùy ý mới. Cường độ khử nhiễu thô của vùng $i$ thuộc nhãn ngữ nghĩa $c_i$ được xác định bởi:

$$
s_i = s_{\min}(c_i) + \big(s_{\max}(c_i) - s_{\min}(c_i)\big)\,\big(1 - u_{\mathrm{norm},i}^{(b)}\big)^{\gamma}, \qquad \gamma = 1{,}0.
$$

| Nhãn ngữ nghĩa $c_i$ | Quyền áp dụng | $s_{\min}(c_i)$ | $s_{\max}(c_i)$ | Ghi chú |
|---|---|---:|---:|---|
| `sky` | Chỉ trên $R$ | 0,45 | 0,80 | Có sàn tối thiểu duy trì khả năng biến đổi thời tiết |
| `cloud` | Chỉ trên $R$ | 0,45 | 0,80 | Dùng chung khoảng chặn với bầu trời |
| `road` | Chỉ trên $R$ | 0,00 | 0,35 | Không có sàn, hạn chế bịa hạt/vạch trên mặt đường |
| `sidewalk` | Chỉ trên $R$ | 0,00 | 0,30 | Không có sàn, bảo toàn vật liệu vỉa hè |
| `Keep` ($K$), `Light only` ($L$), UI, nhãn ngoài danh sách | $K$, $L$ hoặc ngoài bảng | 0,00 | 0,00 | Không khử nhiễu bằng diffusion |

**Động cơ thiết kế bất đối xứng (Asymmetric bounds rationale).** Trong các thí nghiệm tinh chỉnh trên 40 slot khóa, áp dụng global strength cao ($0{,}60\text{–}0{,}86$) lên mặt đường gây phát sinh hạt bất thường và vạch đường giả trong proposal, còn công thức không sàn trên bầu trời làm giảm quá mạnh biến đổi thời tiết ở những bầu trời có điểm $u$ trung bình gần $\tau_{\mathrm{light}}$. Khoảng chặn bất đối xứng đặt sàn $s_{\min}=0{,}45$ cho `sky`/`cloud` nhằm duy trì khả năng tạo mây/ánh sáng thời tiết ngay cả khi $u$ gần $0{,}5$, trong khi giữ $s_{\min}=0{,}00$ và trần thấp (`0,35`/`0,30`) cho `road`/`sidewalk` nhằm giảm rủi ro làm biến đổi kết cấu hoặc đặc trưng địa lý trên mặt đường. Các giá trị chặn này là cấu hình khởi đầu hợp lý dựa trên quá trình phát triển phương pháp, **không** được tuyên bố là tối ưu toàn cục và vẫn phải kiểm chứng qua pilot.

**Quy tắc xây dựng bản đồ cường độ mức pixel $S_{\mathrm{raw}}$ (FP32, kích thước $H\times W$):**

- **Phạm vi và chồng lấn:** Chỉ gán $s_i$ trên các pixel thuộc $R\cap M_i$. Khi nhiều vùng $R$ chồng lấn tại cùng một pixel (ví dụ `cloud` chồng lên `sky`), lấy giá trị nhỏ nhất (bảo thủ): $S_{\mathrm{raw}}(p)=\min_{i:\,p\in R\cap M_i} s_i$.
- **Quyền $K$, $L$, UI và nhãn chưa phân loại:** Mọi pixel thuộc $K$, $L$, UI đã che, hoặc thuộc nhãn ngữ nghĩa không nằm trong bảng trên đều nhận chặt $S_{\mathrm{raw}}(p)=0{,}0$. Các khoảng chặn $s_{\min}, s_{\max}$ là tham số của công thức trước bước làm mượt không gian ở V.4.
- **Chính sách theo phương pháp (`B1` vs `B2`/`B3`):** `B1` không đọc $u^{(2)}$ hay $u^{(3)}$ mà gán tường minh $s_i = s_{\max}(c_i)$ trên $R$ (chính sách semantic-only, không phải missing-evidence fallback). `B2` chỉ đọc $u^{(2)}$, `B3` chỉ đọc $u^{(3)}$.
- **Phân biệt missing evidence hợp lệ với lỗi kỹ thuật:** Với `B2`/`B3`, chính sách Stage 2 bảo thủ đã khóa mọi vùng `too_small` hoặc `insufficient_controls` ở tối đa `light_only` nên các vùng đó không thể hợp lệ xuất hiện trong $R$. Trong trường hợp bất kỳ cấu hình dẫn xuất nào đưa một vùng thiếu $u$ có `na_reason` hợp lệ vào bước tính strength, **không** được mặc định $u=0$; phải gán trực tiếp $s_i=0{,}0$ cho mọi nhãn qua nhánh thiếu điểm. Khi điểm hợp lệ và $u_{\mathrm{norm}}=1{,}0$, vẫn áp dụng công thức thông thường nên trời/mây nhận $s_{\min}=0{,}45$. Ngược lại, giá trị không hữu hạn (`NaN`, `Inf`) hoặc thiếu $u$ khi `na_reason` rỗng trên một vùng `inpaint` của `B2`/`B3` là lỗi dữ liệu/inference và **bắt buộc báo lỗi thực thi**, tuyệt đối không âm thầm gán $0$ để che giấu sự cố.

### V.4. Làm mượt không gian bảo toàn biên (Neumann Zero-Flux Spatial Smoothing)

Do các vùng lớn hơn $25\%$ diện tích ảnh được chia theo lưới XAI $3\times 3$ ở Stage 2, các ô kề nhau cùng thuộc một bầu trời hoặc mặt đường có thể nhận điểm $u_i$ khác nhau, tạo bước nhảy đột ngột trên $S_{\mathrm{raw}}$ và dẫn tới biên hình chữ nhật sau khi sinh ảnh. Để loại bỏ gián đoạn nội bộ mà không làm rò rỉ cường độ sang vật thể địa lý, GeoCERA làm mượt $S_{\mathrm{raw}}$ thành $S_{\mathrm{smooth}}$ bằng phương trình khuếch tán nhiệt rời rạc 5 điểm (lân cận 4-liên thông $\mathcal{N}_4$) với **điều kiện biên Neumann thông lượng bằng không (zero-flux)** trên từng miền độc lập $M$:

$$
S^{(t+1)}(p) = S^{(t)}(p) + \alpha \sum_{q \in \mathcal{N}_4(p) \cap M} \Big(S^{(t)}(q) - S^{(t)}(p)\Big), \qquad p \in M,\quad t = 0,\dots,T_M-1.
$$

- **Tham số khởi đầu đã xác minh trong implementation:** hệ số bước $\alpha = 0{,}24$ (thỏa điều kiện ổn định số $\alpha < 0{,}25$ cho stencil 4 lân cận); số vòng lặp $T_{\mathrm{sky}} = 600$ (độ rộng hiệu dụng $\sigma_{\mathrm{eff}}\approx\sqrt{2\alpha T}\approx 17{,}0$ px) cho miền bầu trời và $T_{\mathrm{road}} = 160$ ($\sigma_{\mathrm{eff}}\approx 8{,}8$ px) cho miền đường/vỉa hè.
- **Miền làm mượt (Semantic smoothing domains — theo đúng bản đồ quyền của từng phương pháp `B1/B2/B3`):**
  1. **Miền bầu trời hợp nhất:** $M_{\mathrm{sky}}^{(m)} = \big(\bigcup_{c_i \in \{\text{sky},\text{cloud}\},\, \mathrm{perm}(i,m)=\text{inpaint}} M_i\big) \cap R^{(m)}$, ưu tiên sự liên tục giữa các ô `sky` và `cloud` kề nhau theo quyền thực tế của phương pháp $m \in \{\text{B1}, \text{B2}, \text{B3}\}$.
  2. **Từng đối tượng đường/vỉa hè theo `parent_region_id`:** với mỗi đối tượng `road` hoặc `sidewalk` gốc trước khi chia lưới $3\times 3$ có các ô con đạt quyền `inpaint` dưới phương pháp $m$, làm mượt độc lập trên $M_p^{(m)} = (\text{parent}_p \cap R^{(m)}) \setminus M_{\mathrm{sky}}^{(m)}$ (loại trừ phần giao nếu có với $M_{\mathrm{sky}}^{(m)}$). Không dùng lẫn bản đồ quyền của B3 cho B1 hoặc B2.
- **Ràng buộc biên cứng:** tại mọi cạnh tiếp giáp pixel ngoài $M$ (gồm `Keep`, `Light only`, `T1`, cột điện, biển báo, UI hoặc đối tượng ngữ nghĩa khác), phần tử tổng chỉ lấy $q \in \mathcal{N}_4(p)\cap M$, tương đương thông lượng qua biên bằng $0$. Do đó $S_{\mathrm{smooth}}(p)=0$ tuyệt đối cho mọi $p \notin R$, tổng cường độ trong mỗi miền liên thông được bảo toàn, và quá trình làm mượt không bao giờ làm suy yếu các ranh giới bảo vệ địa lý.

### V.5. Differential Diffusion có điều kiện chiều sâu [10, 11, 12, 13, 17]

Cơ chế khử nhiễu theo bản đồ cường độ không gian kế thừa **Differential Diffusion** của Levin & Fried (Eurographics 2025, [17]). Đóng góp của GeoCERA không phải phát minh thuật toán Differential Diffusion mà là kết nối cơ chế này với bản đồ cường độ có chặn dựa trên bằng chứng đối chứng địa lý (`B2`/`B3`), làm mượt Neumann bảo toàn biên, và đường ống SD1.5 Inpainting 9 kênh kết hợp ControlNet Depth 4 kênh ở độ phân giải gốc.

| Thành phần | Cấu hình |
|---|---|
| Depth Anything V2 [10] | `depth-anything/Depth-Anything-V2-Base-hf`, bản sao cạnh ngắn 518, bội 14, giữ tỷ lệ. Trả depth về ảnh gốc, chuẩn hóa P2–P98, chặn $[0,1]$, gần sáng xa tối, lặp 3 kênh |
| ControlNet [11] | `lllyasviel/control_v11f1p_sd15_depth`, đầu vào latent 4 kênh, điều khiển toàn bộ bước hoạt động, tắt `guess_mode` |
| Inpainting [12] | `stable-diffusion-v1-5/stable-diffusion-inpainting`, U-Net 9 kênh = 4 kênh latent nhiễu + 1 kênh mask nhị phân $M_{\mathrm{lat}}$ + 4 kênh `masked_latent` |
| DPM-Solver++ [13] | Multistep bậc 2, `midpoint`, dự đoán `epsilon`, `lower_order_final=true`, tắt Karras và thresholding. Tổng lưới $N=50$ bước trước khi áp dụng strength |
| Số học | Batch 1. U-Net, ControlNet, text encoder FP16. VAE, chuẩn bị Strength Map, ghép pixel và tính metric FP32. Tắt TF32 |

**Giữ nguyên độ phân giải gốc.** Chỉ reflection-pad cạnh phải và dưới cho $b_a$ và depth tới bội số của 8; constant-pad $S_{\mathrm{smooth}}$ bằng $0{,}0$, mask sửa $M_{\mathrm{edit}}$ bằng $0$ và mask giữ bằng $1$. Không resize hoặc crop ảnh nguồn trước diffusion. Không tự hạ độ phân giải khi thiếu bộ nhớ.

| Nguồn | Pad phải, dưới | VAE và diffusion | Latent $C\times H'\!/8\times W'\!/8$ | PNG cuối |
|---|---|---|---|---|
| 1536 × 662 | 0, 2 | 1536 × 664 | 4 × 83 × 192 | 1536 × 662 |
| 1030 × 703 | 2, 1 | 1032 × 704 | 4 × 88 × 129 | 1030 × 703 |

**Quy trình 12 bước Differential Diffusion thực thi:**

1. **Bản đồ cường độ gốc:** lấy $S_{\mathrm{smooth}} \in [0,1]^{H\times W}$ ở FP32 và xác định mask nhị phân mức pixel $M_{\mathrm{edit}} = \mathbb{I}[S_{\mathrm{smooth}} > 0]$ (chỉ phủ các pixel $R$ có cường độ dương; mọi pixel $K$ và $L$ có $M_{\mathrm{edit}}=0$).
2. **Padding kích thước chia hết cho 8:** reflection-pad $b_a$ và depth về $(H', W')$; constant-pad $S_{\mathrm{smooth}}$ bằng $0{,}0$ và $M_{\mathrm{edit}}$ bằng $0$.
3. **Chuyển sang lưới latent:** hạ độ phân giải $S_{\mathrm{smooth}}$ đã pad về $(H'/8, W'/8)$ bằng nội suy trung bình diện tích (`mode="area"`), rồi đưa nhiễu số học $\le 10^{-5}$ về $0{,}0$ để thu được $S_{\mathrm{lat}} \in [0,1]^{H'/8 \times W'/8}$.
4. **Xác định số bước khử nhiễu hoạt động:** đặt $s_{\mathrm{top}} = \max(S_{\mathrm{lat}})$. Nếu $s_{\mathrm{top}} \le 0$, đặt $N_{\mathrm{act}} = 0$ và kết thúc nhánh diffusion bằng ảnh tham chiếu $b_a$ (edge case zero-effective-support). Ngược lại, từ lịch $N=50$ bước của DPM-Solver++ (`order` theo cấu hình scheduler, bước đầu $i_0 = (N - N_{\mathrm{act}})$ trên chuỗi `timesteps` độ dài $N$), số bước hoạt động toàn ảnh là:
   $$
   N_{\mathrm{act}} = \max\!\big(1,\; \lfloor N \cdot s_{\mathrm{top}} \rfloor\big), \qquad t_0, t_1, \dots, t_{N_{\mathrm{act}}-1} = \mathrm{timesteps}[N - N_{\mathrm{act}} : ].
   $$
5. **Ngưỡng kích hoạt theo từng bước và vị trí latent:** với mỗi bước $k \in \{0,\dots,N_{\mathrm{act}}-1\}$, định nghĩa ngưỡng $\tau_k = (N_{\mathrm{act}} - k)/N$ và mask kích hoạt tại bước $k$:
   $$
   A_k(u,v) = \mathbb{I}\!\left[S_{\mathrm{lat}}(u,v) \ge \tau_k - 10^{-6}\right].
   $$
   *Lưu ý chính xác về làm tròn và độ phân giải:* với $N=50$, một vùng đồng nhất có $s=0{,}45$ thỏa $s \ge \tau_k$ tại các ngưỡng $0{,}44, 0{,}42, \dots, 0{,}02$, tương ứng **22 bước hoạt động** ($\lfloor 50 \times 0{,}45 \rfloor = 22$), không phải 23 bước (23 bước bắt đầu từ $s \ge 0{,}46$). Ngoài ra, số bước chẩn đoán tính trên $S_{\mathrm{smooth}}$ ở độ phân giải pixel (`pixel_max_active_steps`, `inpaint_mean_steps`) có thể hơi khác số bước thực thi trên $S_{\mathrm{lat}}$ (`latent_active_steps`) do phép lấy trung bình khối $8\times 8$ tại biên vùng nhỏ.
6. **Mask điều kiện hóa nhị phân cho U-Net 9 kênh:** $M_{\mathrm{lat}} = \mathbb{I}[S_{\mathrm{lat}} > 0]$ (1 kênh), ghép cùng `masked_latent` $= \gamma_{\mathrm{vae}}\operatorname{VAE}_{\mathrm{enc}}\!\big(b_a \odot (1 - M_{\mathrm{edit}})\big)$ (4 kênh, dùng `generator` từ `noise_seed`) để tạo tensor điều kiện inpainting 5 kênh cố định qua mọi bước.
7. **Mã hóa latent gốc:** $z_0 = \gamma_{\mathrm{vae}}\operatorname{VAE}_{\mathrm{enc}}(b_a)$ ở FP32.
8. **Tensor nhiễu dùng chung:** sinh duy nhất một tensor nhiễu chuẩn $\epsilon \sim \mathcal{N}(0, I)$ bằng `torch.Generator("cuda").manual_seed(noise_seed)` và giữ cố định suốt vòng lặp để các vị trí bước vào quá trình khử nhiễu ở các timestep khác nhau vẫn đồng bộ về phân bố nhiễu nền.
9. **Khởi tạo và ControlNet conditioning:** khởi tạo $z^{(0)} = \operatorname{add\_noise}(z_0, \epsilon, t_0)$. Tại mỗi bước $k$, chuẩn hóa đầu vào theo scheduler, chạy ControlNet Depth 4 kênh với `conditioning_scale` của điều kiện thực thi (`guess_mode=False`), rồi chạy U-Net 9 kênh với CFG để thu ước lượng nhiễu có hướng dẫn $\tilde{\epsilon}_k$.
10. **Bước khử nhiễu DPM-Solver++:** cập nhật tạm $\hat{z}^{(k+1)} = \operatorname{step}(\tilde{\epsilon}_k, t_k, z^{(k)})$.
11. **Bảo toàn latent trước thời điểm kích hoạt (Differential clamping):** tại mỗi bước $k < N_{\mathrm{act}} - 1$, các vị trí latent chưa đạt ngưỡng kích hoạt được ghim về đúng trạng thái nhiễu thuận của $z_0$ tại timestep kế tiếp; sau bước cuối cùng, các vị trí ngoài $M_{\mathrm{lat}}$ được ghim trực tiếp về $z_0$:
    $$
    z^{(k+1)} = A_k \odot \hat{z}^{(k+1)} + (1 - A_k) \odot \operatorname{add\_noise}(z_0, \epsilon, t_{k+1}), \qquad k < N_{\mathrm{act}} - 1,
    $$
    $$
    z^{(N_{\mathrm{act}})} = M_{\mathrm{lat}} \odot \hat{z}^{(N_{\mathrm{act}})} + (1 - M_{\mathrm{lat}}) \odot z_0.
    $$
    *Lưu ý trường hợp biên $0 < S_{\mathrm{lat}}(u,v) < \tau_{N_{\mathrm{act}}-1} = 1/N$:* tại các vị trí latent có cường độ dương (vượt ngưỡng cắt nhiễu $10^{-5}$) nhưng nhỏ hơn ngưỡng kích hoạt của bước khử nhiễu cuối cùng $\tau_{N_{\mathrm{act}}-1} = 0{,}02$, mask điều kiện hóa `mask_any` ($M_{\mathrm{lat}} = 1$) khác với mask kích hoạt bước cuối $A_{N_{\mathrm{act}}-1} = 0$. Ở bước triển khai core (`T094`), trường hợp biên này phải có kiểm thử hồi quy tường minh đối chiếu hành vi giữa `mask_any` và `active_k` tại bước khử nhiễu cuối cùng để tránh sai lệch không kiểm soát giữa mô tả toán học và thực thi.
12. **Giải mã VAE và cắt padding:** giải mã $z^{(N_{\mathrm{act}})} / \gamma_{\mathrm{vae}}$ ở FP32, kiểm tra hữu hạn toàn tensor, cắt phần padding về đúng $(H, W)$ để thu proposal $z \in [0,1]^{H\times W\times 3}$.

**Phân biệt sáu loại bản đồ/mask trong Stage 3 (không đồng nhất với nhau):**

| Tên bản đồ / mask | Không gian & kiểu | Vai trò |
|---|---|---|
| 1. Semantic permission map (`caps`) | $(H, W)$, rời rạc $\{K, L, R\}$ | Quyết định routing, sở hữu $L_i$, quyền bảo vệ và đầu vào tạo strength |
| 2. Pixel-level strength map ($S_{\mathrm{raw}}, S_{\mathrm{smooth}}$) | $(H, W)$, FP32 trong $[0, 1]$ | Cường độ khử nhiễu liên tục chỉ dương trên $R$; $=0$ trên $K, L$, UI |
| 3. Latent-level strength map ($S_{\mathrm{lat}}$) | $(H'/8, W'/8)$, FP32 trong $[0, 1]$ | Nội suy `area` của $S_{\mathrm{smooth}}$ đã pad (cắt nhiễu $\le 10^{-5}$), điều khiển lịch bước |
| 4. Binary diffusion conditioning mask ($M_{\mathrm{edit}}, M_{\mathrm{lat}}$) | Pixel $(H', W')$ & Latent $(H'/8, W'/8)$, nhị phân | $M_{\mathrm{edit}}$ che ảnh vào `masked_latent`; $M_{\mathrm{lat}}=(S_{\mathrm{lat}}>0)$ làm kênh thứ 5 của U-Net 9 kênh |
| 5. Active denoising mask ($A_k$) | $(H'/8, W'/8)$, nhị phân theo bước $k$ | Chọn vị trí latent được cập nhật ở timestep $t_k$ dựa trên $S_{\mathrm{lat}} \ge \tau_k - 10^{-6}$ |
| 6. Final compositing masks | $(H, W)$, FP32 trong $[0, 1]$ | Trọng số hòa trộn biên địa lý $r$ px và biên lưới $r_{\mathrm{grid}}=24$ px ở bước ghép cuối |

*Lưu ý về bất biến tại biên khối latent:* vì $S_{\mathrm{lat}}$ là trung bình khối $8\times 8$ của $S_{\mathrm{smooth}}$, một ô latent nằm vắt ngang ranh giới $R/K$ hoặc $R/L$ có thể mang giá trị $S_{\mathrm{lat}} > 0$ và tham gia khử nhiễu ở các bước cuối. Do đó, kiến trúc **không** tuyên bố mọi ô latent chứa pixel $K/L$ đều bất biến tuyệt đối trong không gian latent; thay vào đó, tính chất **`Keep pixel error = 0`** được đảm bảo chặt chẽ ở bước **ghép pixel cuối cùng** (V.6) bằng phép gán trực tiếp byte $b_a$ trên toàn bộ $K$ và byte ảnh nguồn trên UI.

### V.6. Ghép ảnh nhận thức ánh sáng (Light-Aware Compositing — R3.3/R4.2)

Quá trình ghép ảnh chạy hoàn toàn trong **RGB tuyến tính (FP32)** ở độ phân giải gốc $(H, W)$ nhằm vừa bảo toàn tuyệt đối chi tiết trên $K$ và UI, vừa xử lý mượt hai loại ranh giới khác bản chất: biên đối tượng địa lý thật và biên cắt nhân tạo của lưới XAI $3\times 3$.

1. **Điều biến ánh sáng trên vùng $L$ (`Light only`):** đặt $Y$ là độ chói tuyến tính $(0{,}2126, 0{,}7152, 0{,}0722)$ và $G$ là lọc Gaussian với $\sigma=\max(3, 0{,}02\min(H, W))$. Tính riêng tỷ số chiếu sáng tần số thấp $h_i$ cho từng vùng sở hữu $L_i$ không rỗng (đã phân xử tất định ở V.1):
   $$
   \mu_i(v) = \frac{G(L_i Y(v))}{G(L_i) + 10^{-6}}, \qquad
   h_i = \operatorname{clip}\!\left(\frac{\mu_i(z) + 0{,}01}{\mu_i(b_a) + 0{,}01},\; 0{,}80,\; 1{,}20\right).
   $$
   Mục tiêu của vùng $L_i$ là $\operatorname{clip}(h_i b_a, 0, 1)$ (giữ nguyên kết cấu ảnh nguồn, chỉ đổi sáng cục bộ tối đa $\pm 20\%$).

2. **Phân tách biên địa lý và biên nhân tạo lưới XAI $3\times 3$:**
   - **Biên địa lý thật:** dùng bán kính làm mềm nhỏ $r = \max(2, \operatorname{round}(0{,}004\min(H, W)))$ (`3 px` ở cả `1536×662` và `1030×703`) nhằm giữ sắc nét đường chân trời, tòa nhà, tán cây và vạch đường.
   - **Biên nhân tạo lưới $3\times 3$ trong cùng đối tượng cha (`parent_region_id`):** với mỗi đối tượng đã chia ô (`tile is not None`), chỉ đặt hạt giống dọc các đường cắt lưới $3\times 3$ nơi hai pixel kề nhau thuộc **cùng `parent_region_id`** nhưng khác quyền giữa $R$ và $K$ (biên `R–K`) hoặc giữa $R$ và $L$ (biên `R–L`). Tính khoảng cách geodesic 8-liên thông (chi phí $1$ trực giao, $\sqrt{2}$ đường chéo) **thuần túy bên trong phần $R$ của chính đối tượng cha đó** tới bán kính $r_{\mathrm{grid}} = 24\text{ px}$:
     - **Tại biên `R–K`:** làm mềm tuyến tính về ảnh tham chiếu $b_a$ (`T`).
     - **Tại biên `R–L`:** lan truyền tỷ số chiếu sáng $h_i$ từ pixel $L$ kề biên vào dải geodesic $24\text{ px}$ bên trong $R$ để tạo ảnh tham chiếu nhận thức ánh sáng $b_{\mathrm{ref},L} = \operatorname{clip}(h_{\mathrm{prop}}\, b_a, 0, 1)$, rồi làm mềm $R$ về $b_{\mathrm{ref},L}$ (kết hợp trọng số nghịch đảo khoảng cách nếu một pixel đồng thời nằm trong dải $24\text{ px}$ của cả cạnh `R–K` và `R–L`). Đồng thời, cầu nối `R–L` cùng đối tượng cha loại trừ cạnh `R–L` nhân tạo khỏi phép làm mềm 3 px về $b_a$ thô ở cả hai phía $L$ và $R$, tránh tạo dải sáng giả màu $b_a$ dọc đường cắt.
   - **Chống rò rỉ (Zero leakage):** khoảng cách geodesic chỉ lan bên trong `R ∩ parent_mask`; không bao giờ vượt qua biên đối tượng địa lý, cột/biển báo `T1`, vùng `Keep` hay vùng UI.

3. **Hoàn thiện và khóa PNG:** chuyển kết quả tuyến tính về sRGB 8 bit, sao chép trực tiếp byte $b_a$ lên toàn bộ $K$ và byte ảnh nguồn đã che lên toàn bộ vùng UI (các nút bên trái giữ chặt `(128, 128, 128)`), lưu PNG lossless ở độ phân giải gốc và đọc lại để xác minh kích thước, `Keep pixel error == 0` và toàn vẹn UI. Nhánh Exposure Only trả trực tiếp $b_a$. Nguyên tắc phục hồi chi tiết vùng bảo vệ tham khảo [14].

> **Lưu ý kiến trúc về vai trò `Light-only` ($L$) dưới Differential Diffusion ($S_L = 0$):** Ở kiến trúc gốc G0, diffusion chạy trên toàn bộ $E=L\cup R$, nên proposal $z$ mang thay đổi chiếu sáng trực tiếp trong $L$ làm đầu vào cho tỷ số $h_i \in [0{,}80, 1{,}20]$. Ở kiến trúc Differential Diffusion hiện hành (R3.3/R4.2), vùng $L$ có $S=0$ ở mức pixel. Ô latent hoàn toàn ngoài vùng khử nhiễu được ghim về latent nguồn thêm nhiễu ở các bước trung gian và về $z_0$ sau bước cuối. Ô latent vắt qua biên với $R$ vẫn có thể nhận strength dương. Trên mẫu B/D của Round 5, $h_i$ trung bình theo pixel trong $L$ khoảng $0{,}942$. Đối chứng chỉ tái tạo VAE cho mức tương đương và giải thích phần lớn sai lệch sáng đã đo. **Quyết định baseline đã xác nhận:** giữ nguyên hành vi `Light-only` của R4.2 làm baseline khởi đầu cho integration và official pilot, đồng thời ghi nhận rõ vấn đề độ nhạy của illumination ratio $h_i$ là hạng mục cần kiểm chứng định lượng trong quá trình integration (`T095`, `T102`) và trình bày trung thực giới hạn này khi báo cáo.

### V.7. Stage 3 pipeline

```mermaid
flowchart TD
    A["Ảnh gốc đã che UI và điều kiện yêu cầu"] --> C["Trần ngữ nghĩa theo điều kiện"]
    B["Điểm vùng u và cờ thận trọng Stage 2"] --> M["Phân quyền bảo thủ K / L / R"]
    C --> M
    M --> T{"Đủ diện tích E và đúng vùng R?"}
    T -->|Không| F["Thử mã khả thi khác rồi Exposure Only nếu hết mã"]
    F -->|Còn mã| C
    T -->|Có| S["Xây Strength Map có chặn R4.2 trên R · K/L = 0"]
    B --> S
    S --> SM["Làm mượt Neumann zero-flux · sky 600 / road 160"]
    SM --> D["Differential Diffusion · SD1.5 Inpaint 9-ch + ControlNet Depth 4-ch"]
    D --> R["R · proposal khử nhiễu thích ứng"]
    D --> L["L · tỷ số sáng tần số thấp trong 0.80–1.20"]
    M --> K["K và UI · giữ ảnh tham chiếu và byte UI gốc"]
    R --> O["Light-aware Compositing · biên địa lý 3px và lưới 24px"]
    L --> O
    K --> O
    O --> Q["PNG native lossless và kiểm tra kỹ thuật Keep = 0"]
    F -->|Hết mã| Q
```

### V.8. Technical Validation and Budget Matching

Áp dụng cùng quy trình cho T và B1–B3. Real Only dùng toàn bộ train thật.

1. **Kiểm tra kỹ thuật.** Kiểm tra ID nguồn, nhãn, kích thước gốc, khả năng giải mã PNG, pixel hữu hạn, `Keep pixel error == 0`, bảo toàn byte UI và trùng pixel với train thật hoặc trong cùng pool. Sửa lỗi kỹ thuật và chạy lại đúng cấu hình khi cần.
2. **Chốt pool.** Giữ toàn bộ đầu ra hợp lệ và duy nhất. Xử lý trùng theo thứ tự class/slot cố định. Lưu hash, kết quả kiểm tra và lý do slot thiếu. Báo số yêu cầu, số hợp lệ, số duy nhất, số trùng, tỷ lệ hoàn thành và tỷ lệ chỉ đổi phơi sáng theo phương pháp và nhóm lớp. Chỉ ghi `full_budget` khi mọi lớp đủ $B_c$.
3. **Xử lý thiếu ngân sách.** Trình người dùng báo cáo và chốt cách tiếp tục trước khi khóa manifest chính thức. Giữ nguyên seed và gain của slot, tránh tự sinh bù hoặc nhân bản ảnh.

| So sánh | Manifest dùng để đánh giá |
|---|---|
| RQ1 | Real Only dùng toàn bộ train thật. B3 thêm toàn bộ ảnh B3 hợp lệ và duy nhất. Báo số bổ sung thực tế |
| RQ2 | Lấy giao slot hợp lệ của T, B1, B2, B3 theo lớp, ID nguồn và chỉ số slot |

Khóa giao slot cho RQ2 trước khi train. Báo ngân sách giảm và lớp mất toàn bộ slot nếu có. Chỉ tái sử dụng kết quả classifier khi manifest và cấu hình train trùng khớp.

### V.9. Tiến hóa thiết kế Stage 3 (Design Evolution)

Kiến trúc Stage 3 hiện hành được hiệu chỉnh dựa trên chuỗi thí nghiệm phát triển phương pháp (Generation Refinement Round 1–4) thực hiện trên tập 40 slot B3 Train đã khóa (không phải official classification pilot): từ baseline global-strength G0 ([phase5-qualitative-b3](reports/phase5-qualitative-b3/README.md)), tới thử nghiệm tách thành phần prompt/strength/depth G1/G2/G4 ([phase5-refinement-b3](reports/phase5-refinement-b3/README.md)) và CFG/G6/G7 feather 24px ([phase5-refinement-round2](reports/phase5-refinement-round2/README.md)), tiếp đến Differential Diffusion kèm làm mượt Neumann và ghép nhận thức ánh sáng R3.0–R3.3 ([phase5-refinement-round3](reports/phase5-refinement-round3/README.md)), và hiệu chuẩn strength bất đối xứng R4.0–R4.3 ([phase5-refinement-round4](reports/phase5-refinement-round4/README.md)). R4.2 được tiếp nhận làm baseline Stage 3 mới vì cân bằng tốt nhất trên tập chẩn đoán 40 ảnh giữa khả năng biến đổi thời tiết vùng trời, hạn chế hạt/vạch giả mặt đường và làm mềm biên lưới XAI; hiệu quả phân loại downstream và khả năng tổng quát hóa toàn tập vẫn cần được kiểm chứng bằng official pilot và các thí nghiệm Stage 5.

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
- **Phân biệt sáu metric chính thức với chỉ số chẩn đoán (Diagnostics):** Các chỉ số phụ trợ như `LPIPS(T → Synthetic)`, độ nhảy biên lưới XAI (`grid_residual`), tỷ số kết cấu mặt đường (`road_texture_ratio`), phân bố cường độ (`strength_distribution`) và số bước khử nhiễu hoạt động (`active_denoising_steps`) chỉ dùng làm chẩn đoán phân tích Stage 3; chúng **không** thay thế sáu metric chính thức của Stage 4 và không dùng để lọc ảnh hay kích hoạt sinh lại sau khi pool đã khóa.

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

Để đảm bảo so sánh ablation công bằng, **B1, B2 và B3 sử dụng chung một generation backbone và toàn bộ thành phần kỹ thuật của Stage 3 mới** (cùng semantic strength bounds, $\gamma$, Neumann smoothing, Differential Diffusion, Light-aware compositing, ControlNet Depth, DPM-Solver++, prompt, CFG và depth scale). Không được triển khai R4.2 riêng cho B3 trong khi giữ B1/B2 ở global-strength G0, và không hiệu chỉnh siêu tham số riêng từng phương pháp.

| Thành phần kỹ thuật | B1 — Semantic Prior | B2 — Target-Only Evidence | B3 — Full GeoCERA |
|---|---|---|---|
| Semantic prior | Có | Có | Có |
| Common caution (C2 & uninformative) | Có | Có | Có |
| Target-only region evidence ($u_i^{(2)}$) | Không | Có | Không |
| Contrastive region evidence ($u_i^{(3)}$) | Không | Không | Có |
| Semantic strength bounds ($s_{\min}, s_{\max}$) | Có ($s_i = s_{\max}(c_i)$ trên $R$) | Có (điều biến theo $u_i^{(2)}$) | Có (điều biến theo $u_i^{(3)}$) |
| Differential Diffusion | Có | Có | Có |
| Neumann spatial smoothing | Có | Có | Có |
| Light-aware compositing (24px grid) | Có | Có | Có |
| ControlNet Depth | Có | Có | Có |

| Experiment | Configuration | Research question |
|---|---|---|
| Real Only | Toàn bộ ảnh train thật | RQ1 · mốc gốc |
| T — Exposure Only | Cùng nguồn và gain thực thi của B3 theo từng slot, không diffusion | RQ2 · T vs B3, hiệu quả tổng thể ngoài đổi sáng |
| B1 — Semantic Prior | Trần ngữ nghĩa + cờ chung + chính sách cường độ chỉ theo ngữ nghĩa $s_i = s_{\max}(c_i)$ trên $R$; **không** truy cập $u_i^{(2)}$ hay $u_i^{(3)}$ (tường minh, không phải missing-evidence fallback) | RQ2 · đối chứng dùng chung backbone Stage 3, không dùng XAI theo vùng |
| B2 — Target-Only Evidence | Dùng $u_i^{(2)}$ cho cả phân quyền vùng và điều biến cường độ thích ứng có chặn; không đọc $u_i^{(3)}$ | RQ2 · B1 vs B2 đo đóng góp tổng hợp của target-only region evidence |
| **B3 — Full GeoCERA** | Dùng $u_i^{(3)}$ (target–confuser) cho cả phân quyền vùng và điều biến cường độ thích ứng có chặn (kế thừa R4.2), đủ A/B/C/D | RQ1 và RQ2 · phương pháp đầy đủ |

### VIII.2. Controlled ablations

| Cặp đối chứng | Thành phần thay đổi | Giả thuyết cần kiểm chứng và phạm vi diễn giải |
|---|---|---|
| T → B1 | Bổ sung semantic-controlled Differential Diffusion (ControlNet Depth, semantic bounds $s_{\max}(c_i)$, smoothing và light-aware compositing) so với chỉ đổi phơi sáng | Đánh giá tác động của diffusion có kiểm soát ngữ nghĩa; cần lưu ý khác biệt condition/gain nếu B1 và B3 chạy khác mã, không tách riêng ControlNet khỏi semantic prior |
| B1 → B2 | Bổ sung target-only region evidence ($u_i^{(2)}$) cho **cả hai** vai trò: phân quyền $K/L/R$ và điều biến cường độ trên $R$ | Đánh giá đóng góp **tổng hợp** của bằng chứng vùng target-only; **không** tuyên bố cặp này tách riêng được tác động của strength modulation khỏi tác động của phân quyền rời rạc |
| B2 → B3 | Thay điểm target-only $u_i^{(2)}$ bằng điểm đối chứng target–confuser $u_i^{(3)}$ trên cùng chính sách generation | Đánh giá tác động riêng của việc đưa confuser vào hàm chấm điểm bằng chứng khi toàn bộ backbone và quy tắc strength giữ cố định |

Đọc đồng thời sáu metric Stage 4, chẩn đoán thay đổi quyền/cường độ/route và bốn chỉ số F1 trên tập test thật; phân biệt rõ khác biệt cảm nhận (LPIPS), tương đồng đặc trưng (DINOv3), nhất quán hình học (Depth), bảo toàn bằng chứng địa lý và hiệu quả phân loại downstream. Không mặc định mỗi thành phần đều cải thiện điểm. Khi B1 dùng mã khác B3, báo tỷ lệ lệch gain và phân tích thêm các cặp cùng gain. Lưu ý: biến thể thực nghiệm `R4.1` trong Round 4 **không** tương đương `B1`, vì `R4.1` vẫn kế thừa bản đồ quyền $K/L/R$ từ XAI của `B3`, còn `B1` không sử dụng bằng chứng theo vùng ở cả bước phân quyền lẫn bước tính strength.

### VIII.3. Generation and artifact reuse

- T không chạy diffusion, dùng ảnh tham chiếu của slot B3. B1, B2, B3 dùng chung split, artifact Stage 1, điểm Stage 2, nguồn, seed ban đầu, ngân sách và cấu hình Stage 3 dùng chung; chỉ khác chính sách bằng chứng vùng (không dùng / $u^{(2)}$ / $u^{(3)}$). Mỗi biến thể có pool riêng.
- Một synthetic pool cố định dùng chung cho ba seed classifier. Không sinh lại ảnh cho từng seed.
- **Official Pilot:** Chốt số slot pilot sau khi đo classifier throughput trên UIT và được người dùng xác nhận ngân sách cùng tiêu chí. Baseline khởi đầu của official pilot là kiến trúc GeoCERA tích hợp R4.2 (không mặc định G0). Trong nhóm tham số diffusion/generation của pilot, giữ mở không gian hiệu chuẩn theo từng điều kiện cho `CFG` và `Road Strength` (bên cạnh các tham số Stage 3 thích hợp khác được thu hẹp từ Round 1–4), chưa chốt thêm siêu tham số ngoài baseline trước khi đo throughput và duyệt kế hoạch pilot. Tập con pilot cố định từ slot manifest Train cần bảo đảm độ phủ thực tế cho kiến trúc mới: bao gồm Tail và Medium, đủ bốn điều kiện A/B/C/D, cả hai kích thước ảnh (`1536×662` và `1030×703`), cả hai trạng thái cờ thận trọng C2 (bật/tắt), nhánh exposure fallback, cả vùng `sky`/`cloud` lẫn `road`/`sidewalk`, cả vùng có $u$ thấp và $u$ cao, các nguồn có nhiều slot và các lớp có nhiều mẫu synthetic để có support tính Intra-class và Intra-source Pairwise LPIPS khi khả thi. Các candidate dùng cùng nguồn, slot và noise seed; classifier dùng toàn bộ Train thật cộng giao slot hợp lệ kỹ thuật. Kết quả trên tập con có thể khác khi mở rộng lên toàn ngân sách.

**Chẩn đoán tác động của XAI trong RQ2 (không tạo thêm classifier run).** Khi sinh ảnh, lưu bản đồ quyền $K/L/R$, Strength Map, số bước hoạt động hiệu dụng, điều kiện và gain thực thi của B1–B3 trên cùng nguồn, mã yêu cầu và noise ban đầu. Sau khi khóa manifest, đối chiếu B1–B2 và B2–B3 trên toàn bộ slot hợp lệ kỹ thuật và báo cáo đầy đủ: (i) tỷ lệ pixel đổi quyền $K/L/R$, (ii) phân bố thay đổi strength và tỷ lệ pixel $R$ có điều biến strength thực sự ($s_i < s_{\max}(c_i)$), (iii) số bước khử nhiễu hoạt động hiệu dụng (`latent_active_steps`, `inpaint_mean_steps`), (iv) tỷ lệ slot đổi điều kiện thực thi, đổi gain hoặc chuyển sang Exposure Only fallback, (v) phân bố strength theo lớp ngữ nghĩa (`sky`, `cloud`, `road`, `sidewalk`), tách riêng theo **Tail / Medium** và theo nhóm **StreetCLIP đoán đúng / đoán sai** (top-1 và dấu margin). Nếu quyết định chỉnh sửa gần như trùng nhau, kiểm tra tính tái lập trước khi quy chênh lệch F1 cho XAI.

### VIII.4. Ablation pipeline

```mermaid
flowchart TD
    A["Stage 0–2 · Thông tin dùng chung"] --> B["B1 · Semantic Prior · s = s_max trên R"]
    A --> C["B2 · Target-only XAI · K/L/R và s từ u_B2"]
    A --> D["B3 · Confuser-aware XAI · K/L/R và s từ u_B3"]
    B --> E["Stage 3 dùng chung · R4.2 DiffDiff + Light-aware · Ảnh B1"]
    C --> F["Stage 3 dùng chung · R4.2 DiffDiff + Light-aware · Ảnh B2"]
    D --> G["Stage 3 dùng chung · R4.2 DiffDiff + Light-aware · Ảnh B3"]
    D --> T["T · Cùng gain với B3 · không diffusion"]
    E --> M["Kiểm tra kỹ thuật và khóa giao slot RQ2"]
    F --> M
    G --> M
    T --> M
    M --> N["Stage 4 · Sáu metric ảnh + chẩn đoán RQ2"]
    M --> O["Stage 5 · F1 trên test thật"]
```


## IX. Reproducibility and Resume

| Phạm vi | Dữ liệu cần khóa |
|---|---|
| Chung cho dự án Geo | Inventory, ánh xạ nhãn, split manifest và SHA-256, ngân sách từng lớp, ba seed classifier, cấu hình có phiên bản và revision trọng số |
| Stage 1–4 | Prototype, top 5 confuser, mask, cờ thận trọng, điểm vùng, kế hoạch slot, phiên bản thuật toán Stage 3, bảng semantic bounds/$\gamma$/smoothing, hash $S_{\mathrm{smooth}}$, lịch bước Differential Diffusion, prompt/negative đã giải quyết, phiên bản compositing, seed con, kết quả kiểm tra kỹ thuật, hash pixel và manifest đã nhận |
| Stage 5 | Hash manifest train và split, trạng thái model, optimizer, scheduler, epoch, bước optimizer, batch kế tiếp, hoán vị sampler, RNG Python/NumPy/PyTorch CPU và CUDA, seed worker, best score và best epoch |

- **Sinh ảnh.** Phân tách cache giữa diffusion proposal và final composite: proposal cache phải phụ thuộc toàn bộ tham số tạo proposal (phiên bản thuật toán Stage 3, quyền/strength theo phương pháp, hash $S_{\mathrm{smooth}}$, cấu hình smoothing/Differential Diffusion/scheduler, prompt/CFG/depth scale, depth, noise seed, ảnh tham chiếu $b_a$, model revision) để không nhận nhầm cache G0 thành R4.2; trong khi thay đổi riêng compositing giữ nguyên khóa proposal và tái sử dụng proposal đã xác minh. Chỉ bỏ qua slot đã hoàn tất khi hash nguồn, cấu hình và đầu ra khớp. Xử lý trùng theo thứ tự lớp và slot. Classifier chỉ đọc bộ ảnh đã khóa.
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
17. [Differential Diffusion: Giving Each Pixel Its Strength](https://arxiv.org/pdf/2306.00950) (Levin & Fried, Eurographics 2025).
