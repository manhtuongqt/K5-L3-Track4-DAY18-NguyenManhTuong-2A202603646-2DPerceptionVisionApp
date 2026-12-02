# Giao thức dữ liệu webcam tự làm (chốt TRƯỚC khi quay)

File này được commit trước khi có bất kỳ khung hình webcam nào. Mọi lựa chọn bên dưới không được sửa sau khi
thấy kết quả. Nếu phải lệch khỏi giao thức, ghi lại lý do ở mục "Thay đổi so với giao thức" trong REPORT.

## Thu thập

- Công cụ: [`src/record_session.py`](../src/record_session.py).
- Người quay: chỉ một người, là tác giả bài này, quay tay của chính mình.
- Mỗi buổi gồm 6 lớp × 3 kiểu tay (tay phải, tay trái, hai tay) × 4 s giữ tư thế, mỗi bước có thêm 1.5 s chuyển tư thế không gán nhãn. Thứ tự lớp được xáo theo tên buổi.
- **Ba buổi khác điều kiện, mỗi buổi là một nguồn:**

| Buổi | Điều kiện | Split |
|---|---|---|
| s1 | ngồi bàn, ánh sáng bình thường | **train** |
| s2 | chỗ khác hoặc ánh sáng khác (tối hơn, đèn bên cạnh, cửa sổ phía sau) | **val** |
| s3 | đứng xa hơn khoảng 1–1.5 m, nền khác | **test** |

## Nhãn và soát nhãn

- Nhãn nháp lấy theo lời nhắc trên màn hình.
- Bỏ **0.5 s đầu** mỗi đoạn để trừ thời gian phản ứng.
- Lấy mẫu **5 khung/giây** cho tập ảnh tay, vì các khung liền nhau gần như giống hệt.
- Tay được giữ theo số tay tìm thấy:
  - đoạn một tay: chỉ giữ khung có đúng 1 tay được tìm thấy;
  - đoạn hai tay: giữ mọi tay tìm thấy, mỗi tay mang nhãn của đoạn.
- **Soát nhãn:** rà từng crop tay của cả ba buổi bằng mắt. Crop có tư thế không khớp nhãn (làm chậm, làm sai) bị loại, kèm ghi chú lý do. Không dùng dự đoán của model để quyết định loại hay giữ.
- Chỉ commit landmark, nhãn và bảng rà đã làm mờ phần ngoài tay. Video gốc nằm trong `data/` (.gitignore).

## So sánh công bằng

- **A:** model hiện tại, chỉ train trên HaGRID, đã khoá trước khi có dữ liệu webcam. md5 `1be8a664d000dfbb6b8b1c3a9bbcb869`.
- **B:** cùng quy trình `src/train.py` (4 cấu hình, early stopping, ngưỡng) trên **HaGRID train + s1**, chọn cấu hình, epoch và ngưỡng trên **HaGRID val + s2**.
- **Model đưa vào app:** chọn B nếu macro-F1 của B trên val (HaGRID val + s2) ≥ của A; ngược lại giữ A. Quyết định này được chốt trước khi chạm vào s3.
- **Đo một lần trên s3:**
  - **theo từng tay:** macro-F1 của A và của B;
  - **mức app:** chạy cả video s3 qua bộ ổn định 4/5 frame giống app. Ba chỉ số:
    - tỉ lệ khung có trạng thái ổn định đúng trong các đoạn có nhãn;
    - tỉ lệ khung **kích hoạt nhầm** (một cử chỉ hành động) trong đoạn `no_gesture`;
    - độ trễ trung vị từ đầu đoạn đến khi trạng thái ổn định đúng.
- **B được đo thêm một lần trên HaGRID test**, để biết thêm dữ liệu webcam có làm giảm chất lượng trên HaGRID hay không.
