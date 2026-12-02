# Hand Magic: vẽ neon và tung chưởng bằng cử chỉ tay

## 1. Ý tưởng

**App:** "phép thuật" bằng webcam cho một **kiosk tương tác không chạm**, ví dụ góc trải nghiệm ở triển lãm, ngày hội khoa học hay lớp STEM. Người chơi đứng trước camera và không chạm vào thiết bị nào:
- ☝ vẽ nét neon trên không;
- ✌ để **biến hình**: tóc chuyển vàng rực, có hào quang lửa và tia điện;
- 👍 đổi màu bút;
- 🖐 hiện lốc xoáy năng lượng bám theo lòng bàn tay;
- giữ ✊ một giây để xoá;
- chụm hai nắm tay ✊✊ để **tích năng lượng**; khi đầy, **thả tay ra** để **bắn chưởng kéo dài 10 giây** theo hướng bàn tay.

**Vai trò của model:** model là bộ phân loại cử chỉ tự train. App biến kết quả của model thành hành động: đếm thời gian giữ, tích năng lượng, quyết định bắn hay không.

**Con số cho biết app dùng được:** trên tập test gồm **những người chưa từng xuất hiện** khi train, đạt **macro-F1 ≥ 0.90** cho 6 lớp (5 cử chỉ và "không cử chỉ"). Lý do chọn mức này:
- Cử chỉ nhận sai sẽ kích hoạt nhầm hành động, như xoá tranh hay bắn chưởng.
- Bộ ổn định 4/5 frame của app chỉ che được lỗi lẻ tẻ, không che được lỗi có hệ thống.

**Yêu cầu phụ:** app chạy mượt (≥ 15 FPS) trên laptop chỉ có CPU.

## 2. Dữ liệu (data card)

**Nguồn: tải về, không tự chụp.**
- Bộ dữ liệu: [HaGRID](https://github.com/hukenovs/hagrid) (HAnd Gesture Recognition Image Dataset, Kapitanov và cộng sự), bản thu nhỏ 384p [cj-mills/hagrid-sample-30k-384p](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p), ghim revision `40b00da`.
- **License: CC BY-SA 4.0.**
- Ảnh do người tham gia HaGRID tự chụp và đồng ý cho dùng. Box tay và nhãn cử chỉ do nhóm tác giả HaGRID gán.
- Repo **không chứa ảnh gốc** (`data/` nằm trong .gitignore) vì ảnh có khuôn mặt. Chạy `src/download_data.py` để tải lại đúng tập ảnh này.

**Phần tôi tự làm (tuyển chọn và chuẩn bị, không gán nhãn mới):**
1. Chọn 5 cử chỉ ứng với 5 hành động của app (`fist`, `palm`, `one`, `peace`, `like`), cộng lớp `no_gesture`. Trong HaGRID, đây là bàn tay thứ hai thả lỏng trong ảnh, rất hợp làm lớp "không làm gì".
2. Viết [`src/download_data.py`](src/download_data.py) để chỉ lấy đúng phần cần: dùng HTTP Range, **1.000 ảnh đầu mỗi lớp theo thứ tự trong zip**. Tên ảnh là UUID, nên thứ tự này không theo người.
3. Viết [`src/prepare_data.py`](src/prepare_data.py): chạy MediaPipe HandLandmarker để lấy 21 landmark mỗi tay, rồi **ghép với box HaGRID theo IoU ≥ 0.3**. Nhãn của tay là nhãn của box. Tay không ghép được thì bỏ và được đếm lại.
4. **Rà nhãn test:** sinh bảng ảnh cho từng lớp ([`docs/test-review/`](docs/test-review/), mỗi ô một bàn tay test, phần ngoài tay đã làm mờ) và xem hết **795 tay test**. Không thấy nhãn HaGRID nào sai. Có vài tay bị MediaPipe đặt landmark lệch, ví dụ ô peace #674.

**Số lượng** (theo [`docs/data-summary.txt`](docs/data-summary.txt)):
- 5.000 ảnh của 2.538 người, 6.159 box tay có nhãn.
- MediaPipe ghép được **5.375 tay (87,3%)**, bỏ sót 784 box. Lớp `no_gesture` bị bỏ sót nhiều nhất (26,7%), vì tay thả lỏng thường nhỏ, bị che hoặc nằm ở mép ảnh.

**Chia theo người (`user_id`)**, trước mọi bước học. Người được xáo với seed 18 rồi cắt 70/15/15 theo số ảnh. Một người chỉ nằm trong một split. Danh sách đầy đủ ở [`docs/split.csv`](docs/split.csv).

| Split | Người | Ảnh | Tay | fist | palm | one | peace | like | no_gesture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1.810 | 3.500 | 3.788 | 649 | 670 | 626 | 650 | 591 | 602 |
| val | 352 | 749 | 792 | 128 | 145 | 122 | 127 | 137 | 133 |
| test | 376 | 751 | 795 | 132 | 131 | 142 | 142 | 133 | 115 |

Script tự kiểm số người trùng giữa train∩val, train∩test và val∩test: kết quả là **0, 0, 0**. Không có augmentation nên không có nguy cơ rò rỉ qua ảnh biến đổi.

**Riêng tư:**
- Không đưa ảnh gốc lên repo.
- Ảnh lỗi và bảng rà nhãn chỉ là crop quanh bàn tay, phần ngoài tay bị làm mờ mạnh để che mặt.
- Demo dùng tay của chính tôi.

## 3. Model và train

**Bài toán:** phân loại cử chỉ cho từng bàn tay, 6 lớp. Pipeline gồm 2 tầng:
1. **MediaPipe HandLandmarker** (pretrained, giữ nguyên, [`models/hand_landmarker.task`](models/hand_landmarker.task), Apache-2.0) tìm bàn tay và 21 điểm khớp 3D.
2. **MLP do tôi train** trên vector 63 chiều đã chuẩn hoá ([`src/features.py`](src/features.py)):
   - lật trục x của tay trái để model chỉ phải học một loại tay;
   - dời cổ tay về gốc toạ độ;
   - chia cho khoảng cách cổ tay đến khớp gốc ngón giữa, để không phụ thuộc tay to hay nhỏ, gần hay xa camera.

**Lý do chọn:**
- Landmark đã loại bỏ nền, màu da và ánh sáng. Bộ phân loại vì thế nhỏ, train vài giây trên CPU và chạy thời gian thực.
- Fine-tune CNN trên ảnh crop sẽ nặng hơn nhiều với một máy chỉ có CPU.
- App dùng đúng pipeline này, nên đặc trưng lúc train và lúc chạy app giống hệt nhau.

**Cấu hình** ([`src/train.py`](src/train.py)): scikit-learn `MLPClassifier`, Adam, lr 1e-3, batch 64, seed 18, tối đa 80 epoch, early stopping theo **val macro-F1** với patience 12. Thử 4 cấu hình và chọn **trên val**:

| Cấu hình | Epoch tốt nhất | Val macro-F1 | Val acc |
|---|---:|---:|---:|
| 1 lớp ẩn 64, alpha 1e-4 | 14 | 0.9791 | 0.9798 |
| 128-64, alpha 1e-4 | 17 | 0.9827 | 0.9836 |
| 128-64, alpha 1e-3 | 17 | 0.9827 | 0.9836 |
| **256-128, alpha 1e-3 (chọn)** | **15** | **0.9828** | **0.9836** |

**Ngưỡng confidence:** cũng chọn trên val. Nếu xác suất cao nhất thấp hơn ngưỡng, tay được coi là `no_gesture`, tức không kích hoạt hành động nào. Các ngưỡng 0–0.5 cho cùng macro-F1 0.9828, ngưỡng cao hơn làm F1 giảm. Tôi chọn **0.5**, mức cao nhất không làm giảm F1, vì kích hoạt nhầm tệ hơn bỏ lỡ một frame. Kết quả lưu trong [`models/config.json`](models/config.json).

**Nơi train:** laptop CPU 8 nhân, **khoảng 16 giây** cho cả 4 cấu hình.

**Log:** [`docs/train-log.csv`](docs/train-log.csv), ghi từng epoch của mọi cấu hình: train loss/acc, val loss/acc, val macro-F1. Chạy lại `src/train.py` cho ra log và config **giống hệt từng byte**; tôi đã chạy hai lần để kiểm.

Model đã chọn được **commit trước khi đo test** (commit `f7f8bf8`).

## 4. Đo trung thực

Kết quả test: Macro-F1 = 0.9963

- **Accuracy = 0.9962** trên **795 bàn tay** test, thuộc 690 ảnh của 359 người không có trong train/val. Ngưỡng 0.5 chọn trên val.
- Khoảng tin cậy 95% (Wilson) của accuracy: [0.989, 0.999].
- Log: [`docs/test-metrics.txt`](docs/test-metrics.txt) (báo cáo theo lớp, ma trận nhầm lẫn, md5 của model), [`docs/test-predictions.csv`](docs/test-predictions.csv), [`docs/confusion-matrix.png`](docs/confusion-matrix.png).
- Test chỉ đo **một lần**. `src/evaluate.py` từ chối chạy lại nếu đã có `docs/test-metrics.txt`. Sau đó tôi chạy lại với `--force` một lần, chỉ để thêm bước làm mờ mặt trong ảnh lỗi; số liệu ra giống hệt.
- Test đạt cao hơn val (0.996 so với 0.983). Với chỉ 3 lỗi trên 795 tay, chênh lệch này nằm trong dao động do lấy mẫu. Không có lựa chọn nào dựa trên test.

![Ma trận nhầm lẫn trên test](docs/confusion-matrix.png)

**Chỉ số đầu-cuối:** coi cả tay bị MediaPipe bỏ sót là lỗi ([`src/end_to_end.py`](src/end_to_end.py), [`docs/end-to-end.txt`](docs/end-to-end.txt)). Trên test có 903 tay có nhãn. **792/903 = 0.877** tay vừa được tìm thấy vừa được phân loại đúng (CI 95% [0.854, 0.897]). Recall đầu-cuối theo lớp:

| one | fist | no_gesture | like | peace | palm |
|---:|---:|---:|---:|---:|---:|
| 0.922 | 0.863 | 0.757 | 0.868 | 0.928 | 0.929 |

**Đây là con số thật mà người dùng cảm nhận trên ảnh tĩnh.** Nút thắt là bước tìm tay của MediaPipe trên ảnh 384p, không phải MLP.

**Phân tích toàn bộ 3 lỗi của MLP** (ảnh crop quanh tay, đường xanh là landmark MediaPipe):

| Ảnh | Nhãn → dự đoán (conf) | Vì sao sai |
|---|---|---|
| ![](docs/errors/err00_palm_as_fist_0.98.jpg) | palm → fist (0.98) | Bàn tay **ngược sáng** trước cửa sổ, chỉ còn là bóng đen. MediaPipe đặt cả 4 đầu ngón vào giữa lòng bàn tay như đang nắm, nên MLP nhận đúng "hình nắm tay" mà nó được cho xem. Confidence 0.98: **ngưỡng không cứu được lỗi do landmark sai**. |
| ![](docs/errors/err01_like_as_one_0.92.jpg) | like → one (0.92) | Ảnh mờ, tay nhỏ. MediaPipe gán **ngón cái đang giơ lên vào chuỗi khớp ngón trỏ**, nên skeleton trông như "giơ một ngón trỏ". |
| ![](docs/errors/err02_peace_as_one_0.54.jpg) | peace → one (0.54) | Chữ V khép sát, độ phân giải thấp. Landmark ngón giữa **chồng lên ngón trỏ**. Đây là lỗi duy nhất có confidence sát ngưỡng 0.5. Trong app, bộ ổn định 4/5 frame và video liên tục có thể sửa được lỗi kiểu này. |

**Bài học:** cả 3 lỗi đều do landmark của tầng pretrained sai. MLP chỉ tốt bằng landmark nó nhận được.

**Giới hạn của phép đo:**
1. HaGRID là **ảnh tĩnh, người dùng tạo dáng rõ ràng**. App nhận video có chuyển động, mờ do rung tay, và các tư thế chuyển tiếp giữa hai cử chỉ không có trong dữ liệu. Tôi chưa đo trên video webcam có nhãn.
2. Macro-F1 0.996 chỉ tính trên tay MediaPipe tìm thấy (88%). Chỉ số đầu-cuối 0.877 công bằng hơn.
3. Chưa đo theo nhóm (tuổi, màu da, tay trái/phải), ánh sáng hay khoảng cách. Lỗi #1 cho thấy ngược sáng là điểm yếu.
4. Tư thế chưởng hai tay là **logic ghép** từ hai nhãn một tay, không có dữ liệu riêng nên không có số đo.

## 5. App

[`src/app.py`](src/app.py) chạy với webcam hoặc file video. Mỗi frame trải qua các bước:
1. MediaPipe tìm tối đa 2 bàn tay trên ảnh **chưa lật gương**, giống ảnh HaGRID lúc train.
2. MLP phân loại từng tay. Xác suất cao nhất dưới 0.5 thì coi là `no_gesture`.
3. **Bộ ổn định theo từng tay:** cử chỉ phải chiếm ≥ 4 trên 5 frame gần nhất mới được đổi, nên hiệu ứng không chớp theo từng frame.
4. **Máy trạng thái** `idle → charging → firing` biến cử chỉ thành hành động. Trong lúc tích và bắn, các thao tác một tay bị khoá:

| Cử chỉ | App làm gì |
|---|---|
| ✊ + ✊ hai cổ tay cách nhau < 30% bề rộng khung | Tích năng lượng: thanh năng lượng tăng dần, đầy sau 1,5 giây. Quả cầu to dần, có tia điện phân nhánh và hạt sáng hút vào tâm. Khi đầy, app hiện "THẢ TAY ĐỂ BẮN!" |
| đầy rồi **thả tay ra** (xoè tay, tách tay hay hạ tay ra khỏi khung đều được) | **Bắn chưởng 10 giây.** Tư thế tích phải vỡ 4 frame liền mới tính là thả, để mất dấu tay 1–2 frame không gây bắn sớm. Tia hình côn vươn ra trong 0,35 giây, **bám theo tay** và **hướng theo hướng từ cổ tay đến đầu ngón giữa** (làm mượt bằng trung bình góc 12 frame). Nếu ngón tay chĩa lên trời, tức đang đẩy tay về phía camera, tia bắn ngang về phía tay đang đứng. Có chớp trắng, rung mạnh lúc phát rồi rung nhẹ, viền vignette; thanh năng lượng rút dần trong 10 giây. Thả tay khi chưa đầy thì không bắn |
| ☝ | Vẽ neon theo đầu ngón trỏ: nét dày khi tay chậm, mảnh khi tay nhanh, bỏ nét nhảy khi mất dấu tay |
| ✌ (mỗi lần giơ) | **Biến hình**, bật hoặc tắt chế độ tóc vàng: chớp sáng, rung khung hình, hạt vàng bung ra. Tóc chuyển dần sang vàng rực trong 0,4 giây nhưng vẫn giữ vân tóc. Quanh mép tóc có hào quang như lửa bốc lên, kèm tia điện và hạt sáng. Khi đang biến hình, quả cầu và tia chưởng cũng chuyển sang màu vàng |
| 👍 (mỗi lần giơ) | Đổi màu bút |
| 🖐 một tay | Lốc xoáy năng lượng bám theo **tâm lòng bàn tay**, to nhỏ theo cỡ bàn tay, di chuyển mượt bằng lerp |
| ✊ một tay giữ 1 giây | Xoá tranh, có vòng đếm giờ quanh nắm tay |

**Tóc vàng** dùng thêm hai model MediaPipe pretrained, **chỉ để trang trí** (Apache-2.0), không phải phần được chấm là model tự train:
- [`models/hair_segmenter.tflite`](models/hair_segmenter.tflite) tách vùng tóc;
- [`models/face_detector.tflite`](models/face_detector.tflite) tìm mặt.

Mask tóc được lọc trong `refine_hair` theo ba bước:
- chỉ giữ vùng quanh mặt, và chỉ giữ các mảng **nối liền với vùng đầu**, để loại áo tối hay rèm bị nhận nhầm là tóc;
- bỏ phần có xác suất thấp;
- khoét vùng mặt để mặt không bị nhuộm.

Toàn bộ chạy ở nửa độ phân giải.

**Tốc độ** (laptop chỉ có CPU, khung 960 px, webcam 640×480 @ 30 FPS):
- Bản đầu chạy tuần tự, khoảng 12 FPS khi biến hình. Mỗi frame cộng dồn: nhận diện tay khoảng 26 ms, tách tóc khoảng 31 ms, vẽ hiệu ứng 38–50 ms.
- Ba thay đổi ở bản hiện tại:
  - Với webcam, nhận diện tay và tách tóc chạy ở luồng riêng, song song với luồng vẽ (lớp `LivePipeline`). Tóc được tách tối đa 8 lần mỗi giây.
  - Quầng sáng chỉ tính một lượt, phần blur rộng chạy ở 1/4 độ phân giải.
  - Vignette, nhuộm tóc và hào quang dùng `cv2.blendLinear`/LUT thay cho phép tính float trên cả khung hình.
- Thời gian vẽ còn 16–21 ms.
- Đo trên webcam (log trong lúc chạy thử, mỗi lần 10 s):
  - chế độ thường: 30 FPS, bằng giới hạn của camera;
  - khi biến hình: trung vị 27 FPS, phân vị 10% là 22 FPS.
- Khi chạy từ file video, app vẫn chạy tuần tự, nên kết quả chạy lại giống hệt nhau.

**Hiệu ứng** ([`src/effects.py`](src/effects.py)) đều vẽ tay bằng OpenCV, không dùng hình, âm thanh hay tên nhân vật có bản quyền. Kỹ thuật tham khảo, tôi tự viết lại chứ không chép code:
- [Ashfak-Kausik/Kamehameha](https://github.com/Ashfak-Kausik/Kamehameha) (repo không ghi license): tia côn nhiều lớp với lõi trắng, tia vươn dần, hướng tia theo bàn tay, chớp trắng và vignette.
- [vietnh1009/Naruto](https://github.com/vietnh1009/Naruto) (Apache-2.0): hiệu ứng neo vào tâm lòng bàn tay, tỉ lệ theo cỡ tay, làm mượt bằng lerp.

Điểm khác của bài này: cả hai repo trên **phát hiện cử chỉ bằng luật if/else**, trong khi bài này dùng bộ phân loại tự train và **có đo so sánh với luật** (mục 6).

Demo: docs/demo/demo.mp4

Video ([`docs/demo/demo.mp4`](docs/demo/demo.mp4), 41 s, 3.1 MB) quay bằng webcam laptop, chỉ có tôi trong khung hình. Nội dung theo thời gian:
- 0–6 s: vẽ neon bằng ngón trỏ;
- khoảng 7 s: giơ ✌ để bật tóc vàng;
- 13–24 s: lốc xoáy trên lòng bàn tay;
- 25–29 s: hai tay tích năng lượng, rồi thả tay;
- 29.5–38.7 s: chưởng bắn liên tục khoảng 10 s;
- sau đó: quay về trạng thái chờ.

Ghi chú trung thực về hậu kỳ:
- Bản ghi gốc bị nhanh khoảng 2–4 lần, vì app chạy 8–13 FPS nhưng file được ghi ở 30 FPS. Tôi đã sửa lỗi này trong `app.py`: khi lưu từ webcam, mỗi khung được lặp lại theo đồng hồ thực.
- Video nộp được dãn lại thời gian bằng ffmpeg theo FPS đo được trên HUD của từng đoạn, và cắt bỏ đoạn thừa ở cuối.
- Không thêm hay sửa hiệu ứng nào. Vì khung hình không có người lạ, video được nén bằng `src/make_demo.py --no-blur`.

![Demo: tích năng lượng rồi bắn chưởng](docs/demo/demo.gif)

Ảnh minh hoạ hiệu ứng ([`docs/effects-preview.jpg`](docs/effects-preview.jpg)) là **khung hình giả lập**: landmark thật của các tay trong train được đưa thẳng vào máy trạng thái, không qua camera. Thứ tự các ô: tích năng lượng, hai khung bắn chưởng, lốc xoáy, vẽ neon. Hiệu ứng tóc vàng xem trong demo.

![Hiệu ứng (khung hình giả lập)](docs/effects-preview.jpg)

## 6. Thử nghiệm thêm (tuỳ chọn)

**MLP tự train so với luật đếm ngón tay**, cách các repo OpenCV thường làm, so sánh công bằng:
- Luật ([`rule_baseline`](src/features.py)) coi một ngón là duỗi khi đầu ngón xa cổ tay hơn khớp giữa × `ratio`, rồi ánh xạ số ngón duỗi sang cử chỉ.
- `ratio` được chọn **trên val** trong {1.0; 1.05; 1.1; 1.2; 1.3}. Tốt nhất là 1.1, val macro-F1 0.8299.
- MLP được chốt trên val như mục 3.
- Cả hai được đo **một lượt trên cùng tập test**.

| Phương pháp (chốt trên val) | Val macro-F1 | **Test macro-F1** | Test accuracy |
|---|---:|---:|---:|
| Luật đếm ngón, ratio 1.1 | 0.8299 | **0.8358** | 0.8654 |
| MLP 256-128, ngưỡng 0.5 | 0.9828 | **0.9963** | 0.9962 |

Luật yếu nhất ở `no_gesture` (recall 0.313): tay thả lỏng thường bị đếm thành một số ngón nào đó, nên **luật sẽ kích hoạt hành động khi người chơi không có ý định**. Luật cũng có precision `palm` chỉ 0.72. MLP học được ranh giới giữa các tư thế "lưng chừng" mà luật cứng không mô tả được.

## 7. Hạn chế và bước tiếp

**App sẽ hỏng ở đâu ngoài đời:**
- **Ngược sáng, tay mờ hoặc tay nhỏ:** MediaPipe đặt landmark sai thì MLP sai theo với confidence cao (lỗi #1, #2).
- **Tay bị che hoặc ở mép khung:** không tìm thấy tay, tương ứng với 12% box bị bỏ sót trên ảnh tĩnh.
- **Nhiều người cùng đứng trước camera:** app chỉ theo dõi 2 tay và ghép theo nhãn trái/phải của MediaPipe. Nếu hai người cùng giơ tay, app có thể ghép tay của hai người thành "hai nắm tay".
- **Tư thế chuyển tiếp** giữa hai cử chỉ không có trong dữ liệu. Bộ ổn định 4/5 frame giảm được nhưng không loại hết.
- Hướng tia đi theo ngón tay. Khi ngón chĩa lên trời, app đoán người chơi đang đẩy tay về phía camera và cho tia bắn ngang. Màn hình 2D không vẽ được tia lao thẳng vào camera.
- **Tóc vàng** hỏng khi đội mũ, tóc rất ngắn hoặc ánh sáng yếu, vì Hair Segmenter không thấy tóc. Khi có nhiều người, app chọn mặt lớn nhất.

**Nếu có thêm một tuần:**
1. Quay 5–10 phút video webcam của vài người trong nhiều điều kiện ánh sáng. Gán nhãn theo đoạn để có tập test **trên video thật**, chia theo người, và đo cả độ trễ đổi cử chỉ.
2. Thêm dữ liệu ngược sáng hoặc tay nhỏ, thử thêm đặc trưng về góc khớp, hoặc một CNN nhỏ trên crop tay để bớt phụ thuộc landmark.
3. Thêm lớp riêng cho tư thế chưởng hai tay và cử chỉ "dừng" để thoát.
4. Deploy lên web (MediaPipe JS cộng MLP xuất ONNX) để chạy trên điện thoại.

## 8. Cách chạy lại

Chạy từ gốc repo với Python 3.10+, chỉ cần CPU, khoảng 10 phút cộng thời gian tải khoảng 125 MB dữ liệu.

```sh
python -m venv .venv && . .venv/bin/activate      # Windows: xem README
pip install -r requirements.txt

# 1. Dữ liệu: tải 5 lớp × 1.000 ảnh HaGRID 384p vào data/raw/ (có tải tiếp nếu bị ngắt)
python src/download_data.py
# 2. Trích landmark, ghép với nhãn, chia theo người → data/processed/hands.csv, docs/split.csv, docs/data-summary.txt
python src/prepare_data.py
# 3. Train và chọn cấu hình/ngưỡng trên val → models/gesture_mlp.joblib, models/config.json, docs/train-log.csv
python src/train.py
# 4. Đo test một lần → docs/test-metrics.txt, docs/confusion-matrix.png, docs/errors/
#    (repo đã có kết quả nên cần --force; số phải trùng docs/test-metrics.txt)
python src/evaluate.py --force
python src/end_to_end.py        # chỉ số đầu-cuối → docs/end-to-end.txt
python src/review_sheets.py     # bảng rà nhãn test → docs/test-review/

# 5. App
python src/app.py                                    # webcam, phím q thoát, c xoá tranh, m lật gương, s chụp ảnh
python src/app.py --source video.mp4 --save outputs/out.mp4 --headless   # chạy trên file video
```

**Các tệp đã có sẵn trong repo**, nên chạy app ngay không cần bước 1–4:
- `models/gesture_mlp.joblib` (0,8 MB) và `models/config.json`;
- `models/hand_landmarker.task` (7,8 MB);
- `models/hair_segmenter.tflite` (0,8 MB) và `models/face_detector.tflite` (0,2 MB).

Ba model MediaPipe trên tải từ `storage.googleapis.com/mediapipe-models/` (Apache-2.0).

Dữ liệu ảnh không nằm trong Git. Bước 1 tải lại đúng các ảnh này nhờ revision đã ghim.
