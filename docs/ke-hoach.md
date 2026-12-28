# Kế hoạch đồ án EcoSortBot: từ cơ bản đến nâng cao

> Viết cho người mới bắt đầu với AI và robot. Cập nhật: 2026-12-28.
> Nguồn và số liệu chi tiết: [docs/research/tong_quan_nghien_cuu.md](research/tong_quan_nghien_cuu.md).

---

## 1. Bài toán là gì?

**Một câu:** xe robot tự chạy trên sàn, dùng camera gắn trên xe để tìm rác, chạy tới, gắp lên và bỏ vào đúng ngăn thùng theo loại.

Nghe thì là một việc, nhưng thật ra là **5 bài toán nhỏ** nối tiếp nhau. Robot chỉ làm được việc khi cả 5 bài toán đều chạy đúng:

```
 ① NHÌN          ② CHỌN           ③ TIẾP CẬN        ④ GẮP            ⑤ PHÂN LOẠI
 "Có rác     →   "Gắp cái    →    "Chạy tới    →    "Kẹp lên,   →    "Bỏ vào ngăn
  không, loại     nào trước,       cho đến khi       đã chắc          đúng loại"
  gì, ở đâu?"     đừng đổi ý"      rác nằm vừa       chưa?"
                                   tầm tay"
   (AI)          (thuật toán)     (điều khiển xe)   (cánh tay)       (cơ khí)
```

Trong 5 phần trên, chỉ phần ① là AI (deep learning). Các phần còn lại là thuật toán, điều khiển và cơ khí. Nhiều đồ án chỉ làm tốt phần ① rồi gặp khó ở các phần sau, nên ta làm phần ① cho chắc trước rồi mới đi tiếp.

---

## 2. Từng bài toán: khó ở đâu, người khác gặp gì, mình làm sao

### ① NHÌN: nhận diện rác bằng YOLO11

**Làm gì:** mỗi khung hình từ camera đưa vào model YOLO11n. Model trả về các **khung chữ nhật** (bounding box), mỗi khung kèm tên loại rác và độ tin cậy (confidence) từ 0 đến 1.

**Vì sao chọn YOLO:** YOLO nhìn ảnh **một lần** là ra mọi vật nên rất nhanh. Các model kiểu R-CNN phải xét từng vùng ảnh nên chậm, không hợp với Raspberry Pi (CS231n bài 9, [44:07]).

**Vì sao chọn bản `n` (nano):** nhỏ nhất, chỉ 2,6 triệu tham số, chạy được trên Pi. Chưa đủ chính xác thì nâng lên bản `s`.

**Ba cái khó và cách xử lý:**

| Cái khó | Người khác gặp | Mình làm | Trạng thái |
|---|---|---|---|
| **Ảnh mạng khác ảnh thật** (domain gap). Model học từ ảnh mạng 416×416 rõ nét, còn camera trên xe nhìn rác nằm trên sàn, nghiêng, tối, mờ. | Luận văn Arcada (Phần Lan, 2025): precision **92,7% trên tập test, chỉ còn 70,9% khi chạy thật**. | Tự chụp ảnh rác trên sàn bằng chính camera của robot. Giữ riêng bộ `real_test` không dùng để train, chỉ dùng để chấm điểm thật. | Code xong, **chờ bạn chụp ảnh** |
| **Báo nhầm mặt người, đồ vật là rác.** Model chỉ biết 6 loại rác, nên thấy gì nó cũng cố xếp vào 1 trong 6 loại (gọi là "closed-set", CS231n bài 9, [56:24]). | Phổ biến ở mọi detector. Ultralytics khuyên thêm 0–10% ảnh nền (ảnh không có rác). | (a) Chạy thêm model nhận diện người, bỏ khung trùng người. (b) Chỉ xét nửa dưới ảnh (ROI), vì rác nằm trên sàn. (c) Thêm ảnh nền khi train. | (a), (b) xong; (c) chờ ảnh |
| **Ảnh tập test "giống" tập train** nên điểm cao giả. | Quy tắc chung: ảnh của cùng một vật phải nằm trong cùng một tập. | Chụp với `--tag chai01`; script tự giữ nguyên nhóm khi chia. | **Vừa sửa xong** |

**Về YOLO11n-seg (phân đoạn):** bản này cho biết hình dạng chính xác của vật (mask), không chỉ khung chữ nhật. Nghiên cứu của ĐH Bình Dương (2026) cho thấy gắp đúng **trên 85% khi dùng mask, so với 70% khi chỉ dùng khung**. Tuy nhiên:
- nghiên cứu đó dùng YOLOv8 và tay gắp đặt cố định, chưa kiểm chứng trên YOLO11 hay xe di chuyển;
- dataset hiện tại **chỉ có khung**, muốn dùng seg phải vẽ lại mask (rất tốn công).

→ **Đề xuất:** giữ **YOLO11n thường** đến hết phần cơ bản. Seg để ở phần nâng cao, làm thành **thí nghiệm so sánh** nếu còn thời gian (mục 4, giai đoạn 7).

### ② CHỌN: chọn một mục tiêu và giữ ổn định

**Cái khó:** model chạy mỗi khung hình một lần. Khung này thấy chai, khung sau mất (do mờ, bị che), khung sau nữa lại thấy lon. Robot nghe theo từng khung thì sẽ quay qua quay lại liên tục.

**Người khác làm:** ĐH Bình Dương **bỏ phiếu qua nhiều khung hình**, tức là loại nào xuất hiện nhiều nhất thì chốt loại đó.

**Mình làm** (đã xong, trong `detect_webcam.py`):
- **ByteTrack** gán một **ID** cho mỗi vật để biết "chai ở khung này là chai ở khung trước".
- **TargetLock**: vật phải xuất hiện **5 khung liên tiếp** mới được xác nhận; đã khóa thì giữ mục tiêu kể cả khi mất dạng tối đa 10 khung.
- **Còn thiếu:** bỏ phiếu nhãn. Hiện tại nếu cùng một ID mà khung này ra PLASTIC, khung kia ra GLASS thì mình chưa gộp lại. Đây là việc nhỏ, làm ở giai đoạn 2.

### ③ TIẾP CẬN: lái xe tới rác

Đây là chỗ **xe di chuyển khác hẳn** các đồ án tay máy đứng yên. Rác không nằm sẵn trong tầm tay, xe phải tự chạy tới.

**Ý tưởng cơ bản (visual servoing, tức là "lái bằng mắt"):**
- `offset_x` = rác lệch trái hay phải so với giữa ảnh. Lệch trái thì quay trái, lệch phải thì quay phải.
- Rác càng gần thì càng nằm **thấp** trong ảnh (`cy` lớn) và **to** ra (`size` lớn). Chạy tiến cho đến khi rác vào **"vùng gắp"**, một ô cố định ở đáy ảnh ngay trước xe.
- Code hiện đã in ra `offset_x`, `cy`, `size` cho mỗi mục tiêu. Chỉ cần nối vào động cơ.

**Đổi pixel sang milimét:**
- Camera gắn chặt trên xe, còn sàn là mặt phẳng. Vì vậy **mỗi điểm ảnh trên sàn luôn ứng với một vị trí cố định so với xe**.
- Ta đặt 4 điểm đánh dấu trên sàn, đo khoảng cách thật (mm) từ chúng đến xe, rồi tính **ma trận homography**. Từ đó mọi tâm rác (pixel) đổi được sang tọa độ (mm) trước xe.
- Đây cũng là cách các đồ án tay máy dùng cho mặt bàn (VN2 trong tài liệu nghiên cứu). Chỉ khác là "mặt bàn" của mình là sàn trước mũi xe.
- Lưu ý: phải đo lại nếu thay đổi độ cao hoặc góc camera.

**Cái khó:**
- Xe chạy làm ảnh rung, mờ, nên cần chạy **chậm** khi gần rác.
- Khi xe tới thật gần, rác có thể **lọt khỏi khung hình** (camera không nhìn thấy sát mũi xe). Cách xử lý: chốt vị trí cuối cùng khi còn thấy rác, rồi chạy thêm một quãng đã tính trước.

### ④ GẮP: cánh tay kẹp rác lên

**Cách đơn giản nhất (nên làm trước):**
- Xe luôn đưa rác vào **đúng một vùng gắp cố định** (nhờ bước ③).
- Tay gắp chỉ cần **một động tác cố định**: hạ xuống, kẹp, nâng lên. Không cần tính động học phức tạp.
- Nhóm ở Fiji (MDPI 2026) cũng dùng vị trí gắp lập trình sẵn.

**Cách nâng cao:**
- Dùng tọa độ (mm) từ homography để tính **động học ngược** (inverse kinematics), tức là từ vị trí rác suy ra góc của từng khớp tay.
- Khi đó xe không cần đỗ chính xác tuyệt đối.
- Hai đại lượng cơ bản: góc xoay đế α = atan2(y, x) và tầm với d = √(x² + y²).

**Cái khó và bài học từ người khác:**
- **Kẹp trượt trên chai trơn** (Fiji): nên bọc cao su hoặc silicone cho đầu kẹp.
- **Robot không biết đã gắp được chưa** (Fiji tự nhận là hạn chế). Nên thêm **bước kiểm tra**: công tắc hoặc cảm biến lực ở đầu kẹp, hoặc dùng camera xem rác còn nằm trong vùng gắp không. Gắp hụt thì thử lại.
- CS231n bài 17, [13:09]: "robot cố gắp nhưng không phải lúc nào cũng thành công", nên hệ thống phải tính trước trường hợp thất bại.

### ⑤ PHÂN LOẠI: bỏ vào ngăn đúng loại

**Đề xuất:** đặt **thùng ngay trên xe**, chia thành các ngăn. Có hai cách:
- Một máng xoay bằng servo hướng vật vào đúng ngăn.
- Tay gắp xoay tới ngăn tương ứng rồi thả.

**Số ngăn:** model vẫn nhận **6 loại**, nhưng thùng có thể chỉ cần **3 ngăn** theo **Luật BVMT 2020, Điều 75**:

| Ngăn | Loại rác model nhận |
|---|---|
| Tái chế | PLASTIC, PAPER, CARDBOARD, METAL, GLASS |
| Thực phẩm | BIODEGRADABLE |
| Khác | phần còn lại |

Làm vậy thì phần cơ khí đơn giản hơn nhiều, mà vẫn có căn cứ pháp lý để bảo vệ trước hội đồng. Đây là quyết định của bạn, xem mục 6.

---

## 3. Bộ não của robot: máy trạng thái

Robot hoạt động theo các "chế độ", mỗi lúc chỉ ở một chế độ. Đây là phần lập trình chính sau phần AI:

```
          ┌──────────── gắp hụt (thử lại tối đa 3 lần) ─────────────┐
          ▼                                                         │
  [TÌM RÁC] ── xác nhận được mục tiêu ──▶ [TIẾP CẬN] ── rác vào vùng gắp ──▶ [GẮP] ──▶ [KIỂM TRA]
   quay chậm /                            căn offset_x,                          │ đã kẹp
   đi tới                                 tiến chậm dần                          ▼
          ▲                                     │ mất mục tiêu > 10 khung   [BỎ VÀO NGĂN]
          └─────────────────────────────────────┘                                │
          └───────────────────────────────────────────────────────────────────────┘
```

Mỗi mũi tên là một điều kiện kiểm tra được (có số liệu), nên dễ gỡ lỗi: robot đứng sai chế độ nào thì biết ngay lỗi nằm ở bài toán nào.

---

## 4. Lộ trình: từ cơ bản đến nâng cao

Nguyên tắc: **làm từng phần riêng cho chạy được rồi mới ghép.** Ghép cả 5 phần cùng lúc mà robot gắp hụt thì không biết lỗi ở "mắt", "chân" hay "tay".

### 🟢 Cơ bản: chưa cần phần cứng (làm ngay trên laptop)

**Giai đoạn 0: Nền móng** ✅ *đã xong*
- [x] Môi trường, GPU, dataset 6 lớp
- [x] Train lần 2: mAP50 0,678 trên test
- [x] Chống báo nhầm: lọc người, ROI, tracking, TargetLock
- [x] Tài liệu nghiên cứu

**Giai đoạn 1: Mắt nhìn tốt ở ngoài đời** ⏳ *đang ở đây, phần lớn do bạn làm*
1. Test lại webcam với code mới: `python scripts/detect_webcam.py --roi-top 0.4`
2. Đặt webcam thấp, nhìn xuống sàn **giống góc camera trên xe** (ví dụ cao khoảng 20–30 cm, chúc xuống).
3. Chụp **ảnh nền** (sàn không có rác), mỗi chỗ một tag, ví dụ `--tag phongkhach`, rồi nhấn B. Mục tiêu 500–1000 ảnh, nhiều chỗ, nhiều ánh sáng.
4. Chụp **ảnh rác thật**: nhấn phím loại (1 nhựa … 6 hữu cơ), rồi S nhiều lần, đổi góc và vị trí; sang vật khác thì nhấn N. Mục tiêu 30–60 vật, mỗi vật 5–10 ảnh.
5. Máy tự lưu nhãn sơ bộ vào `datasets/captured/trash_auto/`. **Kiểm tra và sửa** (Roboflow / X-AnyLabeling) rồi chuyển sang `datasets/captured/trash_labeled/`. **Giữ nguyên tên file** để giữ nhóm vật.
6. `python scripts/add_captured.py` → `waste_v3` + `real_test`, rồi train lần 3, rồi so sánh với lần 2 **trên real_test**.

→ **Kết quả cần có:** con số "mAP trên ảnh thật" lần 2 so với lần 3. Đây là số quan trọng nhất cho chương đánh giá.

**Giai đoạn 2: Giả lập bộ não trên laptop** (mình làm được, không cần phần cứng)
1. Thêm **bỏ phiếu nhãn** cho mỗi ID trong TargetLock.
2. Viết **máy trạng thái** (mục 3). Thay vì điều khiển động cơ, chương trình **in lệnh**: `QUAY_TRAI`, `TIEN_CHAM`, `DUNG`, `GAP`, `NGAN=TAI_CHE`...
3. Tách phần điều khiển thành một module có giao diện rõ ràng. Sau này chỉ cần thay "in lệnh" bằng "gửi lệnh cho động cơ".
4. Viết script **hiệu chuẩn homography**: click 4 điểm trên ảnh, nhập mm, lưu ma trận. Test bằng thước trên sàn với webcam đặt cố định.

→ **Kết quả:** cầm webcam di chuyển như xe, màn hình hiện đúng lệnh lái, có video demo.

### 🟡 Trung cấp: có phần cứng

**Giai đoạn 3: Đưa mắt lên Raspberry Pi**
1. Cài Raspberry Pi OS 64-bit và picamera2, export model NCNN (`scripts/export_pi.py`).
2. **Đo FPS thật** ở 416px. Docs Ultralytics cho Pi 5: YOLO11n (ONNX, 640px) 147 ms/ảnh, YOLO26n (NCNN FP16) 65 ms/ảnh. Cần ít nhất khoảng 5 FPS để lái chậm.
3. Chạy pipeline của giai đoạn 2 trên Pi, vẫn chỉ in lệnh.
4. Lọc người dùng thêm một model nữa nên tốn thêm thời gian. Nếu Pi chậm quá thì chỉ chạy lọc người mỗi 3–5 khung một lần.

**Giai đoạn 4: Chân chạy**
1. Motor driver và điều khiển tiến, lùi, quay, **tốc độ thấp trước**.
2. Nối lệnh từ máy trạng thái vào động cơ: căn giữa theo `offset_x`, dừng khi rác vào vùng gắp.
3. Đo: xe dừng cách điểm mong muốn bao nhiêu mm (sai số đỗ).

**Giai đoạn 5: Tay gắp (làm riêng, chưa ghép AI)**
1. Đặt rác vào vùng gắp **bằng tay**, cho tay gắp chạy động tác cố định. Đo tỉ lệ nhấc lên được trên 20 lần thử mỗi loại.
2. Thêm cảm biến xác nhận đã kẹp.
3. Chỉnh kẹp (bọc cao su, độ mở) cho các loại khó: chai trơn, giấy mỏng.

**Giai đoạn 6: Ghép toàn bộ và đánh giá**
1. Ghép ① đến ⑤. Chạy thử với rác rải **rời nhau** trên sàn sáng, đồng màu (dễ trước).
2. Ghi lại **từng lần thất bại và nguyên nhân** (nhìn sai, đỗ lệch, kẹp trượt...). Bảng này rất có giá trị khi bảo vệ.
3. Báo cáo các chỉ số ở mục 5.

### 🔴 Nâng cao (chọn 1–2 mục nếu còn thời gian)

**Giai đoạn 7:**
- **YOLO11n-seg so với YOLO11n**: vẽ mask cho một phần ảnh tự chụp, so sánh tỉ lệ gắp đúng (kiểm chứng kết quả 70% so với 85% của ĐH Bình Dương trên xe di chuyển).
- **YOLO26n**: bản mới hơn, Ultralytics công bố nhanh hơn trên Pi. Chuẩn bị câu trả lời cho câu hỏi "vì sao chọn YOLO11".
- **Động học ngược** thay cho động tác cố định.
- **Tránh vật cản** bằng cảm biến siêu âm.
- **Grad-CAM**: ảnh minh họa model "nhìn vào đâu" để chứng minh model nhìn vào rác chứ không nhìn vào nền (CS231n bài 9, [69:41]).
- Trộn **TACO** (dataset rác ngoài trời) để tăng đa dạng.

---

## 5. Đo cái gì để chứng minh đồ án chạy tốt

| Chỉ số | Đo bằng cách | Mốc tham khảo (khác dữ liệu, khác robot, chỉ để tham khảo) |
|---|---|---|
| mAP50 trên test (ảnh mạng) | `train_report.py` | Lần 2 của mình: 0,678 |
| **mAP50 trên real_test (ảnh thật)** | `train_report.py`, tự chấm | chưa có, cần đo ở giai đoạn 1 |
| Báo nhầm khi có người | đếm khung sai trên video có người | trước/sau khi lọc: đã có số trên ảnh mẫu |
| FPS trên Pi | đo ở giai đoạn 3 | Pi 5 YOLO11n ONNX 640px: ~6,8 FPS (Ultralytics) |
| Sai số đỗ xe (mm) | thước đo | chưa tìm được mốc |
| Tỉ lệ gắp được | số lần nhấc / số lần thử | 70% (khung) / 85% (mask), ĐH Bình Dương |
| Tỉ lệ vào đúng ngăn | số vật đúng ngăn / tổng số | 81,8% (Fiji), 76,7% (Arcada, vùng cố định) |
| Thời gian mỗi vật | từ lúc thấy đến lúc thả | ~30 giây (ĐH Việt Đức, ước tính) |

> Nguồn ĐH Bình Dương, Arcada, ĐH Việt Đức lấy từ tài liệu nghiên cứu bạn gửi. Mình chưa tự mở bản gốc để kiểm tra, nên cần mở bản gốc trước khi trích dẫn vào báo cáo.

---

## 6. Những điều bạn cần chốt (mình không tự giả định)

- [ ] **Tay gắp:** đã có chưa? Loại gì (tay servo mấy bậc tự do, hay chỉ kẹp nâng hạ)? Nhấc được nặng bao nhiêu?
- [ ] **Xe:** khung xe, động cơ, driver đã có chưa? Chạy trong nhà hay ngoài trời?
- [ ] **Máy chạy model trên xe:** Raspberry Pi mấy (Pi 4 hay Pi 5)? Có tính Jetson không?
- [ ] **Số ngăn thùng:** 3 ngăn theo luật (đề xuất) hay 6 ngăn?
- [ ] **Ngân sách và hạn nộp:** để biết dừng ở mức cơ bản, trung cấp hay nâng cao.

## 7. Quy tắc an toàn khi có phần cứng
- Mình sẽ **hỏi bạn trước** khi chạy bất kỳ lệnh nào làm xe hoặc tay robot chuyển động.
- Lần chạy đầu luôn ở **tốc độ thấp**, có nút dừng khẩn cấp hoặc cách tắt nguồn nhanh.
- Tọa độ trong code hiệu chuẩn mẫu chỉ là ví dụ, phải thay bằng **số đo thật**.
