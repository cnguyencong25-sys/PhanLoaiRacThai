# Phát hiện và phân loại rác thải bằng YOLO26s

Ứng dụng khoanh từng vật trong ảnh và gán một trong sáu nhãn vật liệu. Nhóm tổng hợp **4.000 ảnh từ 11 nguồn**, chuẩn hóa nhãn thành 5.700 khung và huấn luyện YOLO26s từ trọng số COCO trên Google Colab với GPU T4.

[Danh mục đường dẫn cố định cho báo cáo](Dan_chung_GitHub.md)

## Chạy thử trên máy

Tải thư mục [Web](Web/) về máy, giữ ba tệp cùng thư mục và mở [index.html](Web/index.html) bằng Chrome hoặc Edge. Khi trạng thái chuyển sang **Đã sẵn sàng**, chọn hoặc kéo thả ảnh JPG, PNG hay WebP. Ngưỡng mặc định là 25%. Có thể điều chỉnh ngưỡng rồi tải ảnh đã vẽ khung.

Mô hình ONNX và ONNX Runtime Web đã được nhúng trong [script.js](Web/script.js). Trình duyệt xử lý ảnh tại chỗ. Để đọc phần mã nhận diện trên GitHub, xem [bản trích JavaScript](Source/inference.js) đã lược bỏ dữ liệu nhị phân. Bản trích chỉ dùng để đối chiếu mã.

## Bộ dữ liệu Waste6

| Tập | Ảnh | Ảnh có nhiều khung | Ảnh có nhiều lớp | Số khung | Khung mỗi lớp |
|---|---:|---:|---:|---:|---:|
| Huấn luyện | 3.200 | 863 | 314 | 4.560 | 760 |
| Validation | 400 | 108 | 39 | 570 | 95 |
| Test | 400 | 108 | 39 | 570 | 95 |
| **Tổng** | **4.000** | **1.079** | **392** | **5.700** | **950** |

[Thống kê theo tập](Results/phan_bo.csv) · [Danh sách ảnh, nguồn và nhóm](Results/manifest.csv) · [Nguồn và giấy phép](Results/nguon.md) · [Thứ tự nhãn](Results/data.yaml)

Các ảnh thuộc cùng một mã nhóm được đặt trong cùng một tập. Mỗi dòng nhãn YOLO ghi mã lớp và bốn giá trị chuẩn hóa gồm tâm x, tâm y, chiều rộng và chiều cao. Số khung của sáu lớp bằng nhau. Số ảnh chứa mỗi lớp có thể khác nhau vì một ảnh có thể chứa nhiều vật.

[Gói Waste6_COCO40.zip](https://github.com/cnguyencong25-sys/PhanLoaiRacThai-Dataset/releases/tag/waste6-v1) được lưu riêng và cần quyền truy cập. Các bảng thống kê, thông tin nguồn và kết quả huấn luyện có thể xem trực tiếp trong kho này.

## Huấn luyện trên Colab

1. Mở [notebook 18 cell](YOLO26s_Waste6_COCO40.ipynb) trên Google Colab, chọn GPU T4.
2. Tải nguyên gói Waste6_COCO40.zip lên /content và giữ tên tệp. Notebook kiểm tra SHA-256, giải nén, kiểm tra tập dữ liệu và nạp yolo26s.pt.
3. Chạy lần lượt các cell. Khi hoàn tất, cell cuối đóng gói trọng số, cấu hình và các bảng kết quả.

Mô hình dùng Ultralytics 8.4.260, ảnh 640 × 640, batch 8, AdamW, tốc độ học ban đầu 0,0005, lịch cosine và seed 42. Lượt huấn luyện hoàn thành 40 epoch với patience 10. Mosaic được tắt trong 10 epoch cuối.

[Cấu hình đầu vào](Results/coco40.yaml) · [Tham số thực thi](Results/args.yaml) · [Nội dung các cell dạng văn bản](Source/colab.ipy)

## Kết quả trên tập validation

| Epoch | Precision | Recall | Macro F1 | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|---:|
| **35** | **77,46%** | **68,61%** | **72,72%** | **74,41%** | **56,80%** |
| 40 | 75,78% | 69,76% | 72,60% | 74,10% | 56,49% |

Chọn [best.pt](best.pt) ở epoch 35 theo mAP@50–95 cao nhất. [last.pt](Results/last.pt) tương ứng epoch 40. Các số liệu trên được tính trên 400 ảnh validation. Chưa có kết quả đo trên tập test độc lập.

![Diễn biến mAP và loss qua 40 epoch](Results/huan_luyen.png)

| ID | Lớp | Tên hiển thị | AP@50–95 tại epoch 35 |
|---:|---|---|---:|
| 0 | cardboard | Bìa carton | 73,25% |
| 1 | glass | Thủy tinh | 66,91% |
| 2 | metal | Kim loại | 63,88% |
| 3 | paper | Giấy | 46,36% |
| 4 | plastic | Nhựa | 50,27% |
| 5 | trash | Rác khác | 40,14% |

[Bảng gốc của Ultralytics](Results/results.csv) · [Chỉ số theo epoch và lớp](Results/waste6.csv) · [Dữ liệu đến epoch 35](Results/check_35.csv)

Trong waste6.csv, mAP95 biểu thị mAP@50–95. Sáu cột cuối là AP@50–95 của từng lớp. Train loss và validation loss lần lượt là tổng box loss, classification loss và L1 loss của mỗi tập. Ngưỡng hiển thị trên web được chọn riêng cho việc chạy thử.

## Xuất ONNX và nhận diện

[Bản ONNX đã triển khai](best.onnx) nhận tensor RGB 1 × 3 × 640 × 640 và trả về 1 × 10 × 8.400. [Quy trình xử lý ảnh](Source/inference.js#L119-L170) giữ tỉ lệ, đệm nền, chuẩn hóa pixel, lọc khung trùng theo từng lớp với IoU 0,50 và đưa tọa độ về ảnh hiển thị.

Để xuất lại từ best.pt trong môi trường Python có Ultralytics 8.4.260, PyTorch 2.9.1 và ONNX 1.20.1, chạy `python Source/export_onnx.py` tại thư mục gốc. [Mã xuất](Source/export_onnx.py) tạo exported.onnx để kiểm tra riêng. Thao tác này giữ nguyên mô hình đã nhúng trong Web.
