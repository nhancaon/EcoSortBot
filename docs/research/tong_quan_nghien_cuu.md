# Tổng quan nghiên cứu: Object Detection bằng YOLO11 cho robot phân loại rác

> Tài liệu phục vụ chương "Cơ sở lý thuyết" và "Các công trình liên quan" của đồ án EcoSortBot.
> Cập nhật: 2026-12-28. Mọi số liệu đều có nguồn kèm theo. Mục nào chưa kiểm chứng được thì ghi rõ.

---

## 1. Kiến thức nền từ CS231n (Stanford, Spring 2025)

Playlist: https://www.youtube.com/playlist?list=PLoROMvodv4rOmsNzYBMe0gJY2XS8AQg16

Mình đã đọc phụ đề của 5 bài liên quan trực tiếp đến đồ án. Mốc thời gian `[mm:ss]` lấy từ phụ đề, bấm vào link rồi tua đến đó để xem.

### 1.1. Bài 9 — Object Detection, Segmentation, Visualizing ⭐ (bài quan trọng nhất)
Link: https://www.youtube.com/watch?v=PTypu6GqEd4

| Mốc | Nội dung | Liên hệ với đồ án |
|---|---|---|
| [17:29]–[31:54] | **Semantic segmentation**: gán nhãn cho từng pixel. Fully Convolutional Network: downsample rồi upsample (unpooling, transposed convolution). **U-Net** có skip connection để giữ chi tiết biên. | Biết để so sánh. Đồ án chỉ cần bounding box, không cần mask. |
| [33:58]–[35:58] | **Phát hiện 1 vật** = phân loại (softmax loss) + hồi quy hộp (x, y, w, h; L2 loss), cộng lại thành **multi-task loss**. | Đây chính là ý tưởng của loss YOLO: `box_loss` + `cls_loss` (+ `dfl_loss`) mà ta thấy trong `results.csv`. |
| [35:58]–[36:59] | Nhiều vật thì số đầu ra không cố định. **Sliding window** không khả thi vì có quá nhiều tổ hợp hộp. | Lý do cần kiến trúc riêng cho detection. |
| [38:00]–[44:07] | **Họ two-stage**: R-CNN (cắt từng vùng đề xuất rồi chạy CNN, rất chậm), Fast R-CNN (chạy CNN 1 lần trên cả ảnh rồi cắt vùng trên feature map), Faster R-CNN với **Region Proposal Network** (lấy top-K vùng). Nhược điểm: cần 2 mạng, 2 lượt, nặng. | Lý do **không** chọn họ R-CNN cho robot chạy trên Raspberry Pi. |
| [44:07]–[48:10] | **YOLO (single-stage)**: chia ảnh thành lưới S×S. Mỗi ô dự đoán B hộp kèm độ tin cậy và xác suất lớp, tất cả trong **một lượt**. Sau đó lọc bằng ngưỡng và **Non-Maximum Suppression**. Giảng viên nhấn mạnh YOLO vẫn là nền tảng trong công nghiệp và robotics vì nhanh. | Chính là YOLO11 của đồ án. `--conf 0.5` trong `detect_webcam.py` là bước "thresholding" được nói ở đây. |
| [48:10]–[57:25] | **DETR**: transformer encoder–decoder, *object queries* học được, không cần NMS. Mô hình **closed-set** không tự phát hiện lớp mới; chỉ có lớp "no object" [56:24]. | Giải thích vì sao model báo nhầm **mặt người là rác**: closed-set chỉ chọn trong 6 lớp đã học. Vì vậy cần ảnh nền và lọc người. |
| [57:25]–[60:29] | **Mask R-CNN**: thêm nhánh dự đoán mask. Ví dụ ứng dụng công nghiệp: phân loại cà chua hỏng/tốt trên dây chuyền [60:29]. | Cùng dạng bài toán với phân loại rác trên băng tải hoặc trên sàn. |
| [61:29]–[72:45] | **Visualization**: saliency (gradient của score theo pixel), CAM, **Grad-CAM**, attention map của ViT. | Dùng Grad-CAM để chứng minh model nhìn vào vật chứ không nhìn vào nền. Nên đưa vào phần đánh giá của đồ án. |

### 1.2. Bài 5 — CNN cho phân loại ảnh
Link: https://www.youtube.com/watch?v=f3g1zGdxptI
- [13:13] **Pooling**, [53:47] **stride**: các cách giảm độ phân giải. Backbone YOLO11 dùng conv stride 2 và SPPF (một dạng pooling nhiều cỡ).
- [49:40] **Receptive field**: lớp càng sâu thì càng "nhìn" được vùng ảnh rộng. Đây là lý do YOLO có 3 đầu ra ở 3 tỉ lệ (P3/P4/P5) cho vật nhỏ, vừa và lớn. Rác nằm xa camera robot sẽ là vật nhỏ.

### 1.3. Bài 6 — Kiến trúc CNN và cách train
Link: https://www.youtube.com/watch?v=aVJy4O5TOk8
- [31:45]–[32:45] **Residual connection (ResNet)**: học phần chênh lệch F(x) thay vì toàn bộ H(x), nhờ đó mạng sâu vẫn train được. Các block C3k2/C2f trong YOLO11 đều dựa trên bottleneck có residual.
- [50:05]–[51:05] **Data augmentation**: "gần như luôn dùng" trong thị giác máy tính hiện đại. Ultralytics bật sẵn mosaic, HSV, flip, scale.
- [60:17]–[63:22] **Transfer learning**: lấy model đã pretrain trên tập lớn rồi fine-tune trên tập nhỏ. Đồ án dùng đúng cách này (`yolo11n.pt` pretrain trên COCO, fine-tune trên 6 lớp rác).

### 1.4. Bài 3 — Regularization & Optimization
Link: https://www.youtube.com/watch?v=dyNGd06MWn4
- [13:29] Overfitting và regularization. [53:07] Optimizer **Adam**, [57:16] **weight decay (AdamW)**. [61:21] **Learning-rate schedule** (cosine).
- Liên hệ: `optimizer=auto` của Ultralytics chọn AdamW hoặc SGD; `patience=25` (early stopping) là một dạng chống overfit.

### 1.5. Bài 17 — Robot Learning
Link: https://www.youtube.com/watch?v=XSfmOH_xVSU
- [09:06]–[11:06] Bài toán robot gồm **goal, state, action, reward**. Robot ra quyết định tuần tự, không chỉ dự đoán một lần.
- [13:09]–[14:09] Thế giới thực "lộn xộn": **che khuất, cảm biến nhiễu**, và "robot cố gắp vật nhưng không phải lúc nào cũng thành công, đôi khi làm rơi". Hệ thống nhận thức phải xử lý được các tình huống này. Liên hệ: `TargetLock` giữ mục tiêu khi bị che vài khung hình; sau này cần kiểm tra lại sau khi gắp.
- [14:09]–[15:09] Robotics thường **kết hợp nhiều cảm biến** (độ sâu, xúc giác...). Camera cho thông tin tổng quát, xúc giác cho biết gắp có chắc không. Liên hệ: có thể thêm cảm biến siêu âm hoặc công tắc hành trình trên tay gắp.
- [15:09] Khác biệt giữa robot vision và computer vision: phải hiểu **affordance** (vật có thể tương tác thế nào), không chỉ khoanh vùng 2D.
- [31:33]–[40:42] **Sim-to-real gap** và **domain randomization**: train với môi trường được ngẫu nhiên hóa đủ nhiều thì thế giới thực chỉ là "một điểm dữ liệu" trong phân phối đó. Với manipulation, đây vẫn là câu hỏi mở. Liên hệ trực tiếp: dataset ảnh mạng 416×416 khác ảnh camera robot trên sàn, tức là **domain gap**. Cách xử lý: tự chụp ảnh thật, tăng augmentation, giữ riêng bộ `real_test`.

---

## 2. YOLO11: kiến trúc và số liệu chính thức

### 2.1. Kiến trúc
Nguồn chính: R. Khanam, M. Hussain, *"YOLOv11: An Overview of the Key Architectural Enhancements"*, arXiv:2410.17725, 10/2024. https://arxiv.org/abs/2410.17725

- **Backbone**: thay block C2f (YOLOv8) bằng **C3k2**, một biến thể CSP Bottleneck hiệu quả hơn, dùng hai conv kernel nhỏ.
- **SPPF** (Spatial Pyramid Pooling – Fast): gộp đặc trưng nhiều tỉ lệ, giữ nguyên từ YOLOv8.
- **C2PSA**: block có **spatial attention**, giúp mô hình tập trung vào vùng quan trọng (vật nhỏ, bị che một phần). Lưu ý: tên đầy đủ của C2PSA khác nhau giữa các nguồn; nên dùng cách gọi trong bài arXiv.
- **Head**: anchor-free, decoupled (tách nhánh phân loại và hồi quy hộp), 3 tỉ lệ.
- Hỗ trợ detect, segment, pose, OBB, classify trong cùng một framework.

Tham khảo thêm:
- So sánh YOLOv12/YOLO11 với các phiên bản trước: arXiv:2411.00201, https://arxiv.org/pdf/2411.00201
- Tổng quan họ Ultralytics (YOLOv5 → YOLO26): arXiv:2510.09653, https://arxiv.org/pdf/2510.09653

### 2.2. Số liệu chính thức (Ultralytics docs, COCO, 640px)
Nguồn: https://docs.ultralytics.com/models/yolo11/

| Model | mAP50-95 | CPU ONNX (ms) | GPU TensorRT FP16 (ms) | Params (M) | FLOPs (B) |
|---|---|---|---|---|---|
| YOLO11n | 39.5 | 8.66 | 0.399 | 2.6 | 6.5 |
| YOLO11s | 47.0 | 19.01 | 0.523 | 9.4 | 21.6 |

Điều kiện đo theo trang docs: CPU là 8 nhân EPYC 9655 (ONNX Runtime FP32), GPU là RTX PRO 6000 (TensorRT FP16), không tính tiền xử lý và NMS ngoài.

### 2.3. Trên Raspberry Pi 5
Nguồn: https://docs.ultralytics.com/guides/raspberry-pi/

- Bảng YOLO11 (ONNX, Pi 5): **YOLO11n 147.20 ms/ảnh** (~6.8 FPS), YOLO11s 366.83 ms/ảnh.
- Bảng chi tiết theo định dạng chỉ có YOLO26n: PyTorch 357.77 ms, ONNX 123.24 ms, **NCNN FP32 142.71 ms, NCNN FP16 64.96 ms** (~15 FPS).
- Ultralytics khuyến nghị dùng **NCNN** trên Pi. Đồ án đã có sẵn `scripts/export_pi.py`.
- Số đo ở 640px. Đồ án dùng **416px**, khối lượng tính khoảng (416/640)² ≈ 42%, nên dự kiến nhanh hơn đáng kể. Cần tự đo lại trên Pi thật.
- Bài so sánh độc lập của Arm (YOLO26n, Pi 5): NCNN 67.20 ms. https://learn.arm.com/learning-paths/embedded-and-microcontrollers/yolo26-arm-runtime/compare-performance/
- Hướng dẫn cộng đồng: LearnOpenCV, *YOLO11 on Raspberry Pi*. https://learnopencv.com/yolo11-on-raspberry-pi/

> **Gợi ý cho đồ án**: Ultralytics đã có YOLO26. Có thể ghi trong phần "hướng phát triển" là thử YOLO26n và so sánh, vì nó nhanh hơn trên Pi khi dùng NCNN FP16.

---

## 3. Các công trình liên quan — TRONG NƯỚC 🇻🇳

| # | Công trình | Phương pháp | Kết quả | Bài học cho EcoSortBot |
|---|---|---|---|---|
| VN1 | Duc Thien Tran, Tran Buu Thach Nguyen, *"An Intelligent Plastic Waste Classification System Based on Deep Learning and Delta Robot"*, **Tạp chí Khoa học Giáo dục Kỹ thuật (JTE, ĐH SPKT TP.HCM)**, Vol. 20, No. 01, tr. 33–42, 2025. DOI: 10.54644/jte.2025.1555. https://jte.edu.vn/index.php/jte/article/view/1555 | YOLOv5 (transfer learning) phát hiện rác nhựa trên băng tải. Robot Delta. Chuyển tọa độ bounding box sang hệ robot bằng **ma trận biến đổi** và vị trí camera. | >1000 mẫu, 2 điều kiện ánh sáng. Precision 96%, Recall 97%. | Gần đồ án nhất trong nước. Cho thấy cần **đánh giá dưới nhiều điều kiện ánh sáng** và cần bước chuyển pixel sang tọa độ robot. |
| VN2 | Le Duc Hanh, Vo Duy Cong, *"Computer vision for plastic bottle classification moving on conveyor"*, **VNUHCM Journal of Engineering and Technology (ĐHQG TP.HCM)**, Vol. 7, No. 2, tr. 2238–2247, 2024. DOI: 10.32508/stdjet.v7i2.1314. https://et.vnuhcmjournal.com.vn/index.php/et/article/view/1314 | Xử lý ảnh cổ điển (trừ nền, Otsu, hình thái học) và SVM, **không dùng deep learning**. Robot công nghiệp Nachi 6 bậc tự do, camera gắn trên tay (eye-in-hand). **Hiệu chuẩn bàn cờ** bằng MATLAB (ma trận nội K, ngoại [R T]) ở Z cố định. | Độ chính xác >90% (18/20 chai). Nhận dạng ~200 ms. Robot thực hiện ~3.6–3.9 s. | Dùng làm **baseline so sánh**: ML cổ điển so với deep learning (YOLO). Phương pháp hiệu chuẩn bàn cờ ở Z cố định áp dụng được cho camera nhìn xuống sàn của EcoSortBot. |
| VN3 | Thi-Mai-Phuong Dao, ..., Ngoc-Khoat Nguyen, *"Simulation–Based Control and Vision Prototype for a 5-DOF Waste-Sorting Robot"*, **JESA**, Vol. 59, No. 3, tr. 759–774, 2026. DOI: 10.18280/jesa.590319. https://iieta.org/node/23041 (nhóm tác giả Việt Nam, đăng tạp chí quốc tế) | **YOLO11** phân loại Cardboard/Glass/Metal/Paper/Plastic. Gửi tọa độ qua UDP sang MATLAB để giải động học ngược. Tay máy 5 bậc tự do điều khiển bằng PD-Fuzzy tối ưu PSO. Chỉ mô phỏng. | F1 > 0.87 mọi lớp. Khớp đạt giá trị đặt sau 1–1.5 s (mô phỏng). | **Cùng YOLO11, gần cùng bộ lớp.** Kiến trúc "vision → gửi tọa độ → bộ điều khiển tay máy" đáng tham khảo. Hạn chế của họ là chỉ mô phỏng, đó là điểm EcoSortBot có thể vượt nếu làm phần cứng thật. |

**Căn cứ pháp lý** (dùng cho phần "Tính cấp thiết của đề tài"):
- **Luật Bảo vệ môi trường 2020, Khoản 1 Điều 75**: chất thải rắn sinh hoạt từ hộ gia đình, cá nhân được phân thành **3 nhóm**: (a) có khả năng tái sử dụng, tái chế; (b) chất thải thực phẩm; (c) chất thải rắn sinh hoạt khác. https://hethongphapluat.com/luat-bao-ve-moi-truong-2020/khoan-1-dieu-75
- Thời hạn thực hiện phân loại: **chậm nhất 31/12/2024**; Bộ TN&MT hướng dẫn tại Công văn 9368/BTNMT-KSONMT (2023). https://cdn.thuvienphapluat.vn/uploads/danluatfile/2023/11/08/cong-van-9368-btnmt-kson-2023-ve-phan-loai-chat-thai-ran-sinh-hoat.pdf
- ⚠️ Trước khi trích chính thức, nên đối chiếu với văn bản gốc trên https://vbpl.moj.gov.vn.
- **Ánh xạ sang 6 thùng của EcoSortBot**: PLASTIC/PAPER/METAL/GLASS thuộc nhóm (a) tái chế; ORGANIC (BIODEGRADABLE) thuộc nhóm (b) thực phẩm; OTHER thuộc nhóm (c). Như vậy thiết kế thùng khớp với luật.

> Chưa tìm thấy đồ án tốt nghiệp tiếng Việt công khai (dạng PDF) nào làm đúng "YOLO + xe di chuyển + tay gắp rác". Nên tra thêm thư viện số của trường mình và các trường kỹ thuật (lib.hcmute.edu.vn, thư viện ĐH Bách Khoa). Đây cũng là một luận điểm về **tính mới** của đề tài.

---

## 4. Các công trình liên quan — NƯỚC NGOÀI 🌍

### 4.1. Robot phân loại rác dùng YOLO + tay máy

| # | Công trình | Phương pháp | Kết quả | Bài học |
|---|---|---|---|---|
| QT1 | J. Lahoti, et al., *"Multi-class waste segregation using computer vision and robotic arm"*, **PeerJ Computer Science** 10:e1957, 2024. DOI: 10.7717/peerj-cs.1957. https://pmc.ncbi.nlm.nih.gov/articles/PMC11157593/ | YOLOv5, **6 lớp biodegradable/cardboard/glass/metal/paper/plastic** (trùng 6 lớp của EcoSortBot). Raspberry Pi 3, sau chuyển sang Jetson Nano. Arduino điều khiển tay in 3D 5 bậc tự do. Giả sử vật nằm giữa ảnh. | Phân loại đúng 8/10 lần. | **Đối chứng trực tiếp** vì cùng bộ lớp. Điểm yếu của họ là không chuyển đổi tọa độ (vật luôn ở giữa) và Pi 3 quá yếu. EcoSortBot có `offset_x` để xe căn giữa vật, rồi có thể dùng hiệu chuẩn. |
| QT2 | U. Prakash, et al., *"Real-Time Solid Waste Sorting Using a Vision-Enabled Robotic Platform"*, **Waste (MDPI)** 4(2):16, 2026. DOI: 10.3390/waste4020016. https://www.mdpi.com/2813-0391/4/2/16 | YOLOv8 trên **Raspberry Pi 5** và camera RealSense. Pi → Arduino → MATLAB → tay SCORBOT 5 bậc tự do. Vị trí gắp lập trình sẵn theo lớp. | Phân loại đúng ~81.8%. mAP ~0.87. Chỉ ~0.5–0.8 FPS (số FPS chưa kiểm chứng nguyên văn). | Cảnh báo: chạy PyTorch thẳng trên Pi rất chậm, nên cần **export NCNN**. |
| QT3 | K.N.L. Partosan, E.J.R. Villanueva, R.G. Garcia, *"Campus-Scale Real-Time Waste Classification on Raspberry Pi 5 Using YOLOv8"*, **Engineering Proceedings (MDPI)** 134(1):28, 2026. DOI: 10.3390/engproc2026134028. https://www.mdpi.com/2673-4591/134/1/28 | YOLOv8n trên Pi 5 và Camera v3. 5 lớp. 3718 ảnh 640px. Chia 80/10/10. So sánh n/s/m/l. | mAP50 0.990. Test trực tiếp 97% (20 mẫu/lớp). | Cách trình bày **so sánh nhiều kích cỡ model** và **test trực tiếp theo từng lớp** nên làm theo. Lưu ý: mAP 0.99 trên dataset tự chụp, nền đơn giản, không so sánh ngang được với dataset ảnh mạng. |
| QT4 | Hiwonder, *"YOLO11 x ArmPi Ultra: AI waste sorting"* (dự án, không phải bài báo). https://www.hackster.io/HiwonderRobot/yolo11-x-armpi-ultra-the-future-of-ai-waste-sorting-e75689 | YOLO11 trên Pi và tay máy thương mại. | Demo. | Tham khảo cách bố trí phần cứng. |
| QT5 | jansistonen/waste-sorter (đồ án môn học robotics 2026). https://github.com/jansistonen/waste-sorter | Pi 5, YOLO fine-tune, ánh xạ lớp sang loại rác, servo. | Mã nguồn. | Tham khảo code ánh xạ lớp sang thùng. |

### 4.2. Dataset và vấn đề báo nhầm / domain gap

| # | Công trình | Ý chính | Liên hệ |
|---|---|---|---|
| D1 | P. F. Proença, P. Simões, *"TACO: Trash Annotations in Context for Litter Detection"*, arXiv:2003.06975, 2020. https://arxiv.org/abs/2003.06975 | 1500 ảnh, 4784 nhãn, **rác trong bối cảnh thật** (bãi biển, đường phố). Tác giả lập luận cần ảnh rác "trong ngữ cảnh" thay vì ảnh rác trên nền trắng. Định dạng COCO. Baseline Mask R-CNN. | Củng cố lý do EcoSortBot **tự chụp ảnh rác trên sàn**. Có thể trộn TACO vào để tăng ảnh ngữ cảnh. |
| D2 | D. Bashkirova, et al., *"ZeroWaste Dataset"*, arXiv:2106.02740 (CVPR 2022). https://arxiv.org/abs/2106.02740 | Dataset rác trên băng tải nhà máy tái chế, rất khó (vật biến dạng, chồng lấn). | Cho thấy mAP thực tế thấp hơn nhiều so với dataset "sạch". |
| D3 | Ultralytics, *Tips for Best Training Results*, khuyến nghị **0–10% ảnh nền** để giảm FP. https://docs.ultralytics.com/yolov5/tutorials/tips_for_best_training_results/ | Ảnh nền không có nhãn dạy model biết khi nào "không có gì". | Đã áp dụng trong `add_captured.py` (`--bg-max` 10%). |
| D4 | Bài toán **open-set detection** (ví dụ arXiv:2207.09775). https://arxiv.org/abs/2207.09775 | Detector closed-set gán vật lạ vào lớp đã biết với confidence cao. | Giải thích lỗi "mặt người bị nhận là rác". Hướng xử lý: lọc bằng model COCO-person (đã làm). |

### 4.3. Từ ảnh đến hành động gắp (hiệu chuẩn camera–robot)

| # | Nguồn | Ý chính |
|---|---|---|
| G1 | R. Y. Tsai, R. K. Lenz, *"A new technique for fully autonomous and efficient 3D robotics hand/eye calibration"*, IEEE Trans. Robotics and Automation, 1989 (bài kinh điển, giải bài toán AX = XB). | Nền tảng lý thuyết cho hiệu chuẩn hand-eye. |
| G2 | Luận văn Politecnico di Torino: YOLO và **eye-to-hand calibration** để gắp cốc. https://webthesis.biblio.polito.it/39622/1/tesi.pdf | mAP50-95 94.1%, suy luận 5.4 ms, **tỉ lệ gắp thành công 93.33%** khi triển khai thực tế. Là ví dụ cụ thể về cách báo cáo "success rate" ngoài mAP. |
| G3 | Ultralytics, *Vision-guided robotics: pick and place*. https://www.ultralytics.com/blog/vision-guided-robotics-pick-and-place | Chất lượng hiệu chuẩn quyết định sai số gắp. |
| G4 | Survey robot thu gom rác: IEEE Access 9966530. https://ieeexplore.ieee.org/document/9966530 · Soft gripper cho rác: Frontiers, PMC9752139. https://pmc.ncbi.nlm.nih.gov/articles/PMC9752139/ | Thiết kế tay gắp mềm cho vật có hình dạng khác nhau (chai, giấy, lon). |

---

## 5. Tổng hợp: EcoSortBot đứng ở đâu?

| Tiêu chí | VN1 | VN2 | VN3 | QT1 | QT2 | **EcoSortBot** |
|---|---|---|---|---|---|---|
| Model | YOLOv5 | SVM | YOLO11 | YOLOv5 | YOLOv8 | **YOLO11n** |
| Số lớp | nhựa | 2 | 5 | 6 | 4 | **6** (khớp 3 nhóm luật) |
| Môi trường | băng tải | băng tải | mô phỏng | bàn cố định | băng tải | **robot di động, sàn nhà** |
| Xử lý báo nhầm (người, nền) | – | – | – | – | – | **lọc người + ROI + ảnh nền** |
| Ổn định theo thời gian | – | – | – | – | – | **ByteTrack + TargetLock** |
| Đánh giá domain gap | 2 ánh sáng | – | – | – | – | **bộ real_test riêng** |
| Thiết bị biên | PC | PC | PC | Pi 3 / Jetson | Pi 5 (PyTorch) | **Pi + NCNN** (kế hoạch) |

**Điểm mới có thể nêu trong đồ án:**
1. Robot **di động** tìm rác trên sàn; các công trình trên hầu hết dùng băng tải cố định.
2. Xử lý có hệ thống **báo nhầm trong môi trường có người** (lọc người theo IoA, ROI, ảnh nền), kèm số liệu trước/sau.
3. **Khóa mục tiêu theo thời gian** (tracking) để robot không đổi mục tiêu giữa chừng.
4. Đánh giá **domain gap** bằng bộ test ảnh thật tách riêng, không chỉ báo cáo mAP trên dataset gốc.

**Kết quả hiện có của đồ án** (để so sánh, xem `reports/training/`):
- Lần 1 (split gốc lệch): mAP50 valid 0.538 / test 0.447.
- Lần 2 (chia lại phân tầng): mAP50 valid 0.639 / test 0.678. Suy luận 1.2 ms/ảnh trên RTX 4060.
- So với QT1 (cùng 6 lớp, chỉ báo cáo 8/10 lần đúng) thì số liệu của ta đầy đủ hơn. So với QT3 (mAP 0.99) thì không so ngang được vì dataset khác độ khó.

---

## 6. Đề xuất đưa vào đồ án (từ tài liệu trên)

1. **Chương lý thuyết**: theo trình tự của CS231n Bài 9: classification → localization (multi-task loss) → two-stage (R-CNN) → one-stage (YOLO) → NMS → mAP. Sau đó nói về kiến trúc YOLO11 (mục 2.1).
2. **Chương đánh giá**: ngoài mAP, nên báo cáo thêm:
   - mAP trên `real_test` (domain gap);
   - FPS trên Pi (NCNN, 416px);
   - **tỉ lệ gắp thành công** khi có phần cứng (giống G2, QT1);
   - kiểm tra dưới nhiều điều kiện ánh sáng (giống VN1);
   - Grad-CAM minh họa (Bài 9 [69:41]).
3. **Hiệu chuẩn**: camera cố định nhìn xuống sàn trước mặt xe nên dùng homography/bàn cờ ở mặt phẳng Z cố định (cách của VN2), đơn giản hơn hand-eye đầy đủ.
4. **Hướng phát triển**: YOLO26n (nhanh hơn trên Pi), trộn TACO, thêm cảm biến xác nhận gắp (Bài 17 [15:09]).

---

### Ghi chú về độ tin cậy nguồn
- Các mục VN1, VN2, QT1, QT3 đã đọc trực tiếp trang bài báo. VN3 và QT2 chỉ đọc được một phần (trang quá lớn), nên một số con số (FPS của QT2) chưa kiểm chứng nguyên văn.
- Số liệu Raspberry Pi lấy từ docs Ultralytics tại thời điểm truy cập (12/2026); số có thể thay đổi theo phiên bản.
- Phụ đề CS231n là phụ đề tự động (en-US) nên có thể sai một vài từ; mốc thời gian chính xác khoảng ±1 phút.
