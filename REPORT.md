# Hand Magic: vẽ neon và tung chưởng bằng cử chỉ tay

## 1. Ý tưởng

**App:** một "phép thuật" bằng webcam cho kiosk tương tác không chạm, ví dụ ở góc trải nghiệm của triển lãm, ngày hội khoa học hay lớp học STEM. Người chơi đứng trước camera và không chạm vào thiết bị nào:
- giơ ☝ để vẽ nét neon trên không;
- ✌ để đổi màu, 🖐 để tẩy;
- giữ ✊ một giây để xoá, 👍 để chụp ảnh;
- chụm hai nắm tay ✊✊ để **tích năng lượng**, rồi xoè hai tay 🖐🖐 để **bắn chưởng** sáng rực qua màn hình.

**Model:** một bộ phân loại cử chỉ tự train. App biến cử chỉ thành hành động: đếm thời gian giữ, tích năng lượng, ra quyết định bắn hay không.

**Con số cho biết app dùng được:** trên tập test gồm **người chưa từng xuất hiện** khi train, phải đạt **macro-F1 ≥ 0.90** cho 6 lớp (5 cử chỉ + "không cử chỉ"). Lý do chọn mức này:
- Một cử chỉ nhận sai sẽ kích hoạt nhầm hành động (xoá tranh, bắn chưởng).
- Bộ ổn định 4/5 frame của app chỉ che được lỗi lẻ tẻ, không che được lỗi có hệ thống.

**Yêu cầu phụ:** app chạy ≥ 15 FPS trên laptop chỉ có CPU.

## 2. Dữ liệu (data card)

TODO

## 3. Model và train

TODO

## 4. Đo trung thực

TODO

## 5. App

TODO

## 6. Thử nghiệm thêm (tuỳ chọn)

TODO

## 7. Hạn chế và bước tiếp

TODO

## 8. Cách chạy lại

TODO
