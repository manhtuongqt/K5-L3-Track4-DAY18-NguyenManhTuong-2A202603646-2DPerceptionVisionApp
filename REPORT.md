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

**Kết quả so với mục tiêu** (chi tiết ở mục 4):

| Mục tiêu | Kết quả | Đạt? |
|---|---|---|
| macro-F1 ≥ 0.90 trên người chưa gặp, ảnh HaGRID | 0.990 với model app dùng (B) | Đạt |
| macro-F1 ≥ 0.90 trên **video webcam thật** (buổi s3, chưa dùng khi train) | 0.792 theo từng tay. Ở mức app, cử chỉ thật được nhận đúng 0.904 số khung, nhưng tay thả lỏng bị nhận nhầm thành cử chỉ ở 86% số khung | **Chưa đạt** |
| ≥ 15 FPS trên CPU | 27–30 FPS | Đạt |

## 2. Dữ liệu (data card)

Dữ liệu gồm hai phần:
- **Phần A, tải về rồi tuyển chọn:** ảnh HaGRID.
- **Phần B, tự quay và tự gán nhãn:** webcam, 3 buổi.

### Phần A: HaGRID (tải về, tôi tuyển chọn và chuẩn bị)

- Bộ dữ liệu: [HaGRID](https://github.com/hukenovs/hagrid) (HAnd Gesture Recognition Image Dataset, Kapitanov và cộng sự), bản thu nhỏ 384p [cj-mills/hagrid-sample-30k-384p](https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p), ghim revision `40b00da`.
- **License: CC BY-SA 4.0.**
- Ảnh do người tham gia HaGRID tự chụp và đồng ý cho dùng. Box tay và nhãn cử chỉ do nhóm tác giả HaGRID gán.
- Repo **không chứa ảnh gốc** (`data/` nằm trong .gitignore) vì ảnh có khuôn mặt. Chạy `src/download_data.py` để tải lại đúng tập ảnh này.

**Phần tôi làm trên HaGRID (tuyển chọn và chuẩn bị, không gán nhãn mới):**
1. Chọn 5 cử chỉ ứng với 5 hành động của app (`fist`, `palm`, `one`, `peace`, `like`), cộng lớp `no_gesture`. Trong HaGRID, đây là bàn tay thứ hai thả lỏng trong ảnh.
2. Viết [`src/download_data.py`](src/download_data.py) để chỉ lấy đúng phần cần: dùng HTTP Range, **1.000 ảnh đầu mỗi lớp theo thứ tự trong zip**. Tên ảnh là UUID, nên thứ tự này không theo người.
3. Viết [`src/prepare_data.py`](src/prepare_data.py): chạy MediaPipe HandLandmarker để lấy 21 landmark mỗi tay, rồi **ghép với box HaGRID theo IoU ≥ 0.3**. Nhãn của tay là nhãn của box. Tay không ghép được thì bỏ và được đếm lại.
4. **Rà nhãn test:** sinh bảng ảnh cho từng lớp ([`docs/test-review/`](docs/test-review/)), và trợ lý AI xem hết **795 tay test** trên các bảng này (xem mục "Dùng AI" ở mục 8). Không thấy nhãn HaGRID nào sai. Có vài tay bị MediaPipe đặt landmark lệch, ví dụ ô peace #674.

**Số lượng** (theo [`docs/data-summary.txt`](docs/data-summary.txt)): 5.000 ảnh của 2.538 người, 6.159 box tay có nhãn. MediaPipe ghép được **5.375 tay (87,3%)**. Lớp `no_gesture` bị bỏ sót nhiều nhất (26,7%), vì tay thả lỏng thường nhỏ, bị che hoặc nằm ở mép ảnh.

**Chia theo người (`user_id`)**, trước mọi bước học. Người được xáo với seed 18 rồi cắt 70/15/15 theo số ảnh. Một người chỉ nằm trong một split ([`docs/split.csv`](docs/split.csv)). Số người trùng giữa các cặp train/val, train/test, val/test đều bằng **0**.

| Split | Người | Ảnh | Tay | fist | palm | one | peace | like | no_gesture |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1.810 | 3.500 | 3.788 | 649 | 670 | 626 | 650 | 591 | 602 |
| val | 352 | 749 | 792 | 128 | 145 | 122 | 127 | 137 | 133 |
| test | 376 | 751 | 795 | 132 | 131 | 142 | 142 | 133 | 115 |

### Phần B: video webcam tự quay và tự gán nhãn

Tôi làm phần này vì HaGRID là **ảnh tĩnh, tạo dáng rõ ràng**, còn app nhận **video webcam** có chuyển động, góc nghiêng và tư thế chuyển tiếp. Giao thức thu thập, chia split và so sánh được **commit trước khi quay**: [`docs/webcam-protocol.md`](docs/webcam-protocol.md), commit `d953c4f`.

- **Thu thập:** công cụ [`src/record_session.py`](src/record_session.py) hiện lời nhắc trên màn hình cho từng bước: 6 lớp × (tay phải, tay trái, hai tay) × 4 s, giữa các bước có 1.5 s chuyển tư thế không gán nhãn. Thứ tự lớp được xáo theo buổi. Người quay là chính tôi; chỉ có tay và mặt của tôi trong khung hình.
- **Ba buổi là ba nguồn**, mỗi buổi khoảng 103 s, 30 FPS, 640×480, quay ngày 02/12/2026:
  - s1 (train): ngồi bàn;
  - s2 (val): cùng phòng, khung hình và tư thế ngồi hơi khác s1;
  - s3 (test): đứng xa hơn khoảng 1–1.5 m.
- **Gán nhãn:** nhãn nháp lấy theo lời nhắc. Bỏ 0.5 s đầu mỗi đoạn để trừ thời gian phản ứng. Lấy mẫu 5 khung/giây vì các khung liền nhau gần như giống hệt. Đoạn một tay chỉ giữ khung có đúng 1 tay được tìm thấy ([`src/prepare_webcam.py`](src/prepare_webcam.py)).
- **Soát nhãn:** trợ lý AI (Claude) xem **từng crop trong cả 1.177 tay** trên bảng rà ([`webcam/review/`](webcam/review/), viền đỏ là crop bị loại). Các crop còn nghi ngờ được phóng to để xem lại.
  - **Quy tắc:** chỉ loại khi tư thế rõ ràng thuộc lớp khác hoặc không nhìn ra tư thế. Không dùng dự đoán của model để quyết định giữ hay loại.
  - Like xoay ngang và palm nghiêng cạnh vẫn được giữ, vì người dùng thật cũng làm như vậy.
  - **Kết quả:** loại **128 tay** ([`webcam/rejects.csv`](webcam/rejects.csv), có lý do từng tay):
    - 74 tay: được nhắc "thả lỏng" nhưng tôi lại **xoè tay như palm**, gần hết ở s1;
    - 40 tay: tư thế của lớp khác lúc vào muộn hoặc rời sớm;
    - 12 tay: không nhìn rõ;
    - 2 tay: "thả lỏng" nhưng nắm chặt như fist.
- **Số lượng sau khi rà** ([`webcam/summary.txt`](webcam/summary.txt)): còn 1.049 tay.

| Buổi (split) | Tay | fist | palm | one | peace | like | no_gesture |
|---|---:|---:|---:|---:|---:|---:|---:|
| s1 (train) | 244 | 55 | 35 | 46 | 34 | 70 | **4** |
| s2 (val) | 393 | 72 | 62 | 56 | 72 | 71 | 60 |
| s3 (test) | 412 | 72 | 71 | 69 | 67 | 72 | 61 |

- **Lưu trong repo:**
  - landmark của mọi khung (`webcam/frames_s*.csv.gz`), thời điểm của từng khung và các đoạn có nhãn;
  - nhãn đã rà (`webcam/hands.csv`, cột `rejected`);
  - bảng rà đã làm mờ phần ngoài bàn tay.

  Video gốc không được commit (`data/webcam/`). Mọi số liệu ở mục 4 chạy lại được từ các file trong repo.
- **License và riêng tư:** dữ liệu tự quay, tác giả đồng ý dùng cho bài lab. Không có người khác trong khung hình.

**Riêng tư chung:** không đưa ảnh gốc lên repo; ảnh lỗi và bảng rà chỉ là crop quanh bàn tay, phần ngoài tay bị làm mờ mạnh. Demo chỉ có tôi.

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

**Model B: thêm dữ liệu webcam tự quay.** Chạy `python src/train.py --with-webcam`.
- Cùng quy trình, cùng 4 cấu hình, train trên **HaGRID train + webcam s1**.
- Chọn cấu hình, epoch và ngưỡng trên **HaGRID val + webcam s2**.
- Kết quả chọn: vẫn là 256-128, alpha 1e-3, nhưng ở **epoch 37**, ngưỡng 0.5, val gộp 0.9499. Ba cấu hình còn lại đạt 0.9416, 0.9439 và 0.9406.
- Log: [`docs/train-log-b.csv`](docs/train-log-b.csv); model: [`models/gesture_mlp_b.joblib`](models/gesture_mlp_b.joblib) và [`models/config_b.json`](models/config_b.json).
- **Chọn model cho app** bằng luật chốt trước trong giao thức: so A với B **trên cùng val**, trước khi chạm vào s3 ([`docs/webcam-selection.txt`](docs/webcam-selection.txt)).

| Val macro-F1 | Val gộp | HaGRID val | webcam s2 |
|---|---:|---:|---:|
| A (chỉ HaGRID) | 0.8634 | 0.9828 | **0.5979** |
| B (HaGRID + webcam s1) | **0.9499** | 0.9815 | **0.8672** |

Val gộp của B lớn hơn A, nên **app dùng model B**. Mới ở bước val đã thấy model A, tuy đạt 0.98 trên HaGRID, chỉ được 0.60 trên webcam của chính tôi.

Chạy lại `train.py` (cả hai chế độ) ra model giống hệt md5. Chế độ mặc định vẫn ra đúng model A cũ.

## 4. Đo trung thực

Kết quả test: Macro-F1 = 0.9963

Dòng trên là model A trên HaGRID test. Bảng dưới tổng hợp mọi phép đo trên test. Mỗi ô được đo **một lần**, sau khi đã chốt model trên val:

| Model (chốt trên val) | HaGRID test, 795 tay của 359 người | **Webcam s3**, 412 tay, theo từng tay | Webcam s3, mức app (khung đúng) |
|---|---:|---:|---:|
| A: chỉ HaGRID | 0.9963 | 0.4239 | 0.455 |
| **B: HaGRID + webcam s1 (app dùng)** | 0.9901 | **0.7924** | **0.777** |
| Luật đếm ngón (mục 6) | 0.8358 | 0.7780 | — |

### 4a. HaGRID test (model A, đo trước khi có dữ liệu webcam)

Phần dưới giữ nguyên báo cáo test của model A trên HaGRID.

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

### 4b. Webcam s3: video thật, buổi không dùng để train hay chọn

Script [`src/eval_webcam.py`](src/eval_webcam.py) từ chối chạy lại nếu đã có kết quả. Log: [`docs/webcam-test.txt`](docs/webcam-test.txt), [`docs/webcam-test-predictions.csv`](docs/webcam-test-predictions.csv). Chạy lại với `--force` ra file giống hệt.

**Theo từng tay** (412 tay đã rà nhãn):

| | macro-F1 | accuracy (CI 95% Wilson) |
|---|---:|---:|
| A | 0.4239 | 0.473 [0.426, 0.522] |
| **B** | **0.7924** | **0.818 [0.778, 0.852]** |
| Luật đếm ngón | 0.7780 | 0.799 [0.757, 0.834] |

- **A sụp đổ trên webcam** dù đạt 0.996 trên HaGRID: 56 trên 67 tay peace bị đoán là no_gesture, và 47 trên 72 tay fist bị đoán là like.
- Luật đếm ngón, vốn kém hơn hẳn trên HaGRID, lại **vượt A** ở đây. Lý do: luật không học phân bố của HaGRID nên không bị lệch miền. Đây là bằng chứng rõ rằng **số đo trên ảnh tĩnh không nói lên chất lượng trên video thật**.
- B, với chỉ 244 tay webcam thêm vào, tăng macro-F1 từ 0.42 lên 0.79 và chỉ giảm 0.006 trên HaGRID test.

![Ma trận nhầm lẫn của model B trên webcam s3](docs/webcam-confusion.png)

**Mức app:** mọi khung của s3 (3.089 khung) được chạy qua **đúng bộ ổn định 4/5 khung của app**. Một khung "đúng" khi trạng thái ổn định khớp lời nhắc; ở đoạn hai tay, cả hai tay phải khớp.

| | Khung đúng | Đoạn có cử chỉ | Tay thả lỏng bị kích hoạt nhầm | Tích chưởng nhầm | Độ trễ trung vị* |
|---|---:|---:|---:|---:|---:|
| A | 0.455 | 0.527 | 285/316 khung (6 lần bật) | 0 khung | 0.95 s |
| **B** | **0.777** | **0.904** | **271/316 khung (8 lần bật)** | **0 khung** | 0.85 s |

\*Độ trễ tính từ lúc lời nhắc hiện đến khung đúng đầu tiên, **gồm cả thời gian phản xạ của người**.

- **Cử chỉ thật được nhận tốt:** fist 0.90, one 0.91, peace 0.96, like 0.93, palm 0.82 số khung.
- **Hành động nguy hiểm nhất** (tích chưởng bằng hai nắm tay) **không bị kích hoạt nhầm khung nào**.
- **Điểm yếu lớn nhất là tay thả lỏng giơ trước camera:** 86% số khung bị nhận thành một cử chỉ. Trong app, việc này có thể kích hoạt vẽ, lốc xoáy hay đổi màu ngoài ý muốn.

**Phân tích lỗi của B** (75 lỗi theo từng tay; crop trong [`docs/errors-webcam/`](docs/errors-webcam/)). Lỗi theo cặp nhãn → dự đoán:

| Nhóm | Số tay |
|---|---:|
| no_gesture → like / fist / palm / one / peace | 14 / 12 / 12 / 5 / 2 |
| palm → no_gesture / peace | 11 / 2 |
| fist → like / no_gesture | 5 / 1 |
| like → no_gesture | 5 |
| one → no_gesture / like / peace | 3 / 1 / 1 |
| peace → like | 1 |

| Ảnh | Nhãn → dự đoán | Vì sao sai |
|---|---|---|
| ![](docs/errors-webcam/s3_f01231R_no_gesture_as_palm.jpg) | no_gesture → palm | Tay thả lỏng với các ngón **duỗi nửa chừng**. Trong s3, định nghĩa "thả lỏng" chồng lên palm và fist. Nguyên nhân gốc là **dữ liệu**: s1 chỉ còn 4 tay no_gesture sau khi rà, vì lúc quay tôi xoè tay thay vì thả lỏng. Còn no_gesture của HaGRID là tay **hạ thấp, ở xa**, không phải tay giơ trước camera. Model chưa từng thấy kiểu này. |
| ![](docs/errors-webcam/s3_f01573R_no_gesture_as_fist.jpg) | no_gesture → fist | Tay co lỏng, các đầu ngón chạm lòng bàn tay. Về hình học, landmark gần như một nắm tay. Đây là lỗi **khó về bản chất**: cần ngữ cảnh thời gian (tay đang đứng yên hay đang ra hiệu) chứ không chỉ một khung. |
| ![](docs/errors-webcam/s3_f02704R_palm_as_no_gesture.jpg) | palm → no_gesture | Bàn tay **nghiêng cạnh** về camera. Trên ảnh 2D, 4 ngón chồng thành một đường nên vector landmark không còn giống palm. 11 lỗi palm → no_gesture phần lớn là kiểu này hoặc mu bàn tay bị mờ do chuyển động. |
| ![](docs/errors-webcam/s3_f01044R_fist_as_like.jpg) | fist → like | Nắm tay **quay mặt về camera**, ngón cái vắt ngang phía trước. Điểm đầu ngón cái nhô ra khỏi khối nắm nên giống like. HaGRID phần lớn chụp nắm tay nghiêng nên ít gặp góc này. |
| ![](docs/errors-webcam/s3_f02500R_like_as_no_gesture.jpg) | like → no_gesture | Ngón cái **chĩa ngang** (like xoay 90°). Gần như không có trong HaGRID, và s1 cũng chỉ có vài khung kiểu này. |
| ![](docs/errors-webcam/s3_f00545R_one_as_no_gesture.jpg) | one → no_gesture | Ngón trỏ **chĩa thẳng vào camera**. Trên ảnh 2D ngón bị co ngắn nên giống ngón đang gập. Đặc trưng chỉ dùng x, y đã chuẩn hoá; z của MediaPipe quá nhiễu để cứu trường hợp này. |

**Giới hạn của phép đo:**
1. Webcam s3 chỉ có **một người** (chính tôi), một phòng, một máy. Kết quả 0.79 không nói được gì về người khác. Buổi s2 lại khá giống s1 (cùng phòng, ánh sáng tương tự), ít khác biệt hơn kế hoạch, nên val webcam có thể dễ hơn s3.
2. Nhãn webcam đến từ lời nhắc và được rà bằng mắt, không gán tay từng khung. Quy tắc loại tay là phán đoán của tôi. 128 tay bị loại, phần lớn do tôi làm sai lời nhắc.
3. Ở 4b, `no_gesture` chỉ gồm tay thả lỏng giơ trong khung, chưa có tay hạ xuống hay tay đang cầm đồ vật.
4. Macro-F1 trên HaGRID chỉ tính các tay MediaPipe tìm thấy (88%); chỉ số đầu-cuối 0.877 công bằng hơn.
5. Chưa đo theo nhóm (tuổi, màu da) hay ngược sáng. Lỗi #1 ở 4a cho thấy ngược sáng là điểm yếu.
6. Tư thế chưởng hai tay là **logic ghép** từ hai nhãn một tay. Số khung "tích chưởng nhầm" ở trên là con số duy nhất đo được cho nó.

**Thay đổi so với giao thức** ([`docs/webcam-protocol.md`](docs/webcam-protocol.md)):
- Buổi s2 không đổi ánh sáng nhiều như dự định.
- Bảng rà cho thấy cần thêm hai quy tắc giữ ảnh (like xoay ngang, palm nghiêng cạnh). Tôi chốt hai quy tắc này trước khi train model B.

Ngoài hai điểm trên, phép đo không lệch khỏi giao thức.

## 5. App

[`src/app.py`](src/app.py) chạy với webcam hoặc file video. Mỗi frame trải qua các bước:
1. MediaPipe tìm tối đa 2 bàn tay trên ảnh **chưa lật gương**, giống ảnh HaGRID lúc train.
2. MLP phân loại từng tay. App dùng **model B** (`models/gesture_mlp_b.joblib`), vì model này thắng A trên val (mục 3). Xác suất cao nhất dưới 0.5 thì coi là `no_gesture`.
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

**Thí nghiệm 2: thêm dữ liệu webcam tự quay (A so với B)**, chi tiết ở mục 3 và 4b:
- Cùng quy trình train, cùng không gian cấu hình, đều chọn trên val.
- Giao thức được chốt và commit trước khi quay.
- Mỗi model đo một lần trên cùng buổi s3.
- **Kết quả:** chỉ thêm 244 tay webcam của một buổi mà macro-F1 trên video thật tăng từ **0.42 lên 0.79**, còn trên HaGRID chỉ giảm 0.006 (0.996 → 0.990).

Luật yếu nhất ở `no_gesture` (recall 0.313): tay thả lỏng thường bị đếm thành một số ngón nào đó, nên **luật sẽ kích hoạt hành động khi người chơi không có ý định**. Luật cũng có precision `palm` chỉ 0.72. MLP học được ranh giới giữa các tư thế "lưng chừng" mà luật cứng không mô tả được.

## 7. Hạn chế và bước tiếp

**App sẽ hỏng ở đâu ngoài đời:**
- **Tay thả lỏng giơ trước camera** bị nhận thành cử chỉ ở 86% số khung (mục 4b). Người chơi có thể vô tình vẽ, đổi màu hay hiện lốc xoáy. Cách giảm: thêm dữ liệu "thả lỏng" thật, bắt giữ tư thế lâu hơn mới kích hoạt, và dùng ngữ cảnh thời gian.
- **Người khác tôi:** dữ liệu webcam chỉ có một người, nên chưa biết app hoạt động thế nào với người chơi khác.
- **Tay nghiêng cạnh, ngón chĩa vào camera, like xoay ngang:** landmark 2D mất thông tin (lỗi ở 4b).
- **Ngược sáng, tay mờ hoặc tay nhỏ:** MediaPipe đặt landmark sai thì MLP sai theo với confidence cao (lỗi #1, #2).
- **Tay bị che hoặc ở mép khung:** không tìm thấy tay, tương ứng với 12% box bị bỏ sót trên ảnh tĩnh.
- **Nhiều người cùng đứng trước camera:** app chỉ theo dõi 2 tay và ghép theo nhãn trái/phải của MediaPipe. Nếu hai người cùng giơ tay, app có thể ghép tay của hai người thành "hai nắm tay".
- **Tư thế chuyển tiếp** giữa hai cử chỉ không có trong dữ liệu. Bộ ổn định 4/5 frame giảm được nhưng không loại hết.
- Hướng tia đi theo ngón tay. Khi ngón chĩa lên trời, app đoán người chơi đang đẩy tay về phía camera và cho tia bắn ngang. Màn hình 2D không vẽ được tia lao thẳng vào camera.
- **Tóc vàng** hỏng khi đội mũ, tóc rất ngắn hoặc ánh sáng yếu, vì Hair Segmenter không thấy tóc. Khi có nhiều người, app chọn mặt lớn nhất.

**Nếu có thêm một tuần:**
1. Mở rộng công cụ quay webcam (đã có) cho 5–10 người khác, mỗi người một split. Quay kỹ lớp "thả lỏng", vì đây là lỗi lớn nhất hiện nay.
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

# 5. Dữ liệu webcam tự làm (repo đã có landmark và nhãn đã rà trong webcam/, nên bỏ qua 5a nếu không quay mới)
python src/record_session.py --session s1       # 5a. quay một buổi (s1, s2, s3) → data/webcam/
python src/prepare_webcam.py                    # 5b. landmark + bảng rà → webcam/ (cần video ở data/webcam/)
python src/train.py --with-webcam               # 5c. model B và chọn model cho app trên val → docs/webcam-selection.txt
python src/eval_webcam.py --force               # 5d. đo một lần trên s3 → docs/webcam-test.txt (repo đã có, cần --force)

# 6. App
python src/app.py                                    # webcam, phím q thoát, c xoá tranh, m lật gương, s chụp ảnh
python src/app.py --source video.mp4 --save outputs/out.mp4 --headless   # chạy trên file video
```

**Các tệp đã có sẵn trong repo**, nên chạy app ngay không cần bước 1–4:
- `models/gesture_mlp_b.joblib` và `models/config_b.json` (model app dùng), cùng `models/gesture_mlp.joblib` và `models/config.json` (model A);
- `models/hand_landmarker.task` (7,8 MB);
- `models/hair_segmenter.tflite` (0,8 MB) và `models/face_detector.tflite` (0,2 MB).

Ba model MediaPipe trên tải từ `storage.googleapis.com/mediapipe-models/` (Apache-2.0).

**Dùng AI** (RULES cho phép dùng AI để viết code và hỗ trợ gán nhãn):
- **Code:** viết cùng trợ lý AI Claude Code (Anthropic). Tôi chạy, thử app và kiểm kết quả.
- **Rà nhãn:** việc xem các bảng crop do trợ lý AI thực hiện theo quy tắc ghi ở mục 2, gồm 795 tay test HaGRID và 1.177 tay webcam. Danh sách tay bị loại và lý do nằm trong `webcam/rejects.csv`. Bảng rà nằm trong repo (`docs/test-review/`, `webcam/review/`, viền đỏ là tay bị loại), để người đọc tự kiểm chứng.
- **Không dùng AI để sinh nhãn hay dữ liệu:**
  - Nhãn HaGRID là của nhóm tác giả HaGRID.
  - Nhãn webcam lấy theo lời nhắc lúc quay.
  - Video webcam do tôi tự quay.


Dữ liệu ảnh không nằm trong Git. Bước 1 tải lại đúng các ảnh này nhờ revision đã ghim. Video webcam gốc cũng không nằm trong Git. Các bước 5c và 5d chỉ cần `webcam/` và `data/processed/hands.csv` (sinh ở bước 2); bước 5d cần thêm video s3 để cắt ảnh lỗi, nếu không có thì vẫn ra đủ số đo.
