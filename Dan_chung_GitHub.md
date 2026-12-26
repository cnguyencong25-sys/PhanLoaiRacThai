# Danh mục dẫn chứng cho báo cáo YOLO26s

Các liên kết trỏ tới [phiên bản cb1c15d4](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/tree/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1). Tất cả chỉ số mô hình trong bảng và đồ thị được tính trên tập validation.

## Dữ liệu và nhãn

| Nội dung cần dẫn | Tệp nguồn |
|---|---|
| Tổng hợp 11 nguồn và điều kiện sử dụng | [Results/nguon.md](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/nguon.md) |
| Danh sách 4.000 ảnh, mã nhóm, nguồn, nhãn và mã kiểm tra | [Results/manifest.csv](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/manifest.csv) |
| Thống kê 3.200 ảnh train, 400 validation và 400 test | [Results/phan_bo.csv](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/phan_bo.csv) |
| Thứ tự sáu lớp và đường dẫn các tập | [Results/data.yaml](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/data.yaml) |
| Kiểm tra nhóm ảnh độc lập và số khung từng lớp | [Source/colab.ipy#L51-L68](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Source/colab.ipy#L51-L68) |

## Huấn luyện trên Google Colab

| Nội dung cần dẫn | Tệp nguồn |
|---|---|
| Notebook đầy đủ, gồm 18 cell | [YOLO26s_Waste6_COCO40.ipynb](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/YOLO26s_Waste6_COCO40.ipynb) |
| Môi trường, xác thực ZIP và giải nén | [Source/colab.ipy#L1-L50](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Source/colab.ipy#L1-L50) |
| Nạp trọng số COCO và cấu hình YOLO26s | [Source/colab.ipy#L69-L86](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Source/colab.ipy#L69-L86) |
| Cấu hình huấn luyện đầu vào | [Results/coco40.yaml](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/coco40.yaml) |
| Tham số thực thi, seed, batch, số epoch và patience | [Results/args.yaml#L1-L44](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/args.yaml#L1-L44) |
| Tốc độ học, warmup và tăng cường dữ liệu | [Results/args.yaml#L75-L110](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/args.yaml#L75-L110) |
| Cách tính loss tổng, macro F1 và AP từng lớp | [Source/colab.ipy#L118-L142](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Source/colab.ipy#L118-L142) |
| Huấn luyện và đóng gói kết quả | [Source/colab.ipy#L143-L171](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Source/colab.ipy#L143-L171) |

## Kết quả trên tập validation

| Nội dung cần dẫn | Tệp nguồn |
|---|---|
| Bảng gốc từ Ultralytics, gồm thời gian và các thành phần loss | [Results/results.csv](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/results.csv) |
| Chỉ số tổng hợp và AP của sáu lớp trong 40 epoch | [Results/waste6.csv](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/waste6.csv) |
| Mốc epoch 35, xem dòng dữ liệu cuối | [Results/check_35.csv](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/check_35.csv) |
| Đồ thị mAP và hàm mất mát | [Results/huan_luyen.png](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/huan_luyen.png) |
| Trọng số được chọn ở epoch 35 | [best.pt](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/best.pt) |
| Trọng số khi kết thúc epoch 40 | [Results/last.pt](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/last.pt) |

## Triển khai và giao diện

| Nội dung cần dẫn | Tệp nguồn |
|---|---|
| Mã xuất ONNX | [Source/export_onnx.py](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Source/export_onnx.py) |
| Mô hình ONNX dùng trên web | [best.onnx](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/best.onnx) |
| Bố cục trang và thanh điều chỉnh độ tin cậy | [Web/index.html](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Web/index.html) |
| Định dạng trang | [Web/style.css](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Web/style.css) |
| Tải ONNX Runtime Web và mô hình nhúng | [Source/inference.js#L35-L89](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Source/inference.js#L35-L89) |
| Chuẩn hóa ảnh và lọc khung bằng NMS | [Source/inference.js#L119-L170](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Source/inference.js#L119-L170) |
| Thay đổi ngưỡng, vẽ khung và hiển thị kết quả | [Source/inference.js#L172-L238](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Source/inference.js#L172-L238) |
| Mã chạy thực tế, gồm cả mô hình nhúng | [Web/script.js](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Web/script.js) |
| Hướng dẫn cài đặt và chạy thử | [README.md](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/README.md) |

## Các mốc kiểm tra

[Epoch 5](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/check_05.csv) · [Epoch 10](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/check_10.csv) · [Epoch 15](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/check_15.csv) · [Epoch 20](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/check_20.csv) · [Epoch 25](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/check_25.csv) · [Epoch 30](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/check_30.csv) · [Epoch 35](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/check_35.csv) · [Epoch 40](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/check_40.csv)

## Tệp dữ liệu giới hạn truy cập

[Waste6_COCO40.zip](https://github.com/cnguyencong25-sys/PhanLoaiRacThai-Dataset/releases/tag/waste6-v1) chứa ảnh và nhãn. Để dẫn chứng quy mô dữ liệu cho người đọc chưa được cấp quyền, sử dụng [bảng phân bố](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/phan_bo.csv) và [danh mục ảnh](https://github.com/cnguyencong25-sys/PhanLoaiRacThai/blob/cb1c15d441fae99b8b0631b7b76f2e4ce2ccbea1/Results/manifest.csv).
