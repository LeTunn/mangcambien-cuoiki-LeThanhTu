# Điều khiển rèm cửa tự động bằng giọng nói (Edge AI - TinyML)

Dự án ứng dụng Mạng cảm biến và TinyML để nhận diện từ khóa giọng nói tiếng Việt ("thanh tú", "kéo lên", "kéo xuống", "dừng"). Mô hình được tối ưu hóa để xử lý offline (Edge Computing) với độ trễ thấp và tiết kiệm tài nguyên vi điều khiển.

## 1. Thành viên thực hiện
- **Sinh viên:** Lê Thanh Tú
- **Lớp:** D23CQCI01-N
- **Giảng viên hướng dẫn:** Hồ Nhựt Minh
- **Đơn vị:** Học viện Công nghệ Bưu chính Viễn thông Cơ sở tại TP. Hồ Chí Minh

## 2. Mô tả thư mục
- `1_Model_Training/`: Thư mục chứa mã nguồn cấu trúc mô hình học máy.
  - `custom_keras_model.py`: Script Python định nghĩa kiến trúc Mạng nơ-ron tích chập (CNN). Đoạn code này được viết tùy chỉnh để tích hợp cơ chế **Attention Mechanism** (giúp AI tập trung vào các đoạn âm thanh từ khóa) và hàm suy hao **Focal Loss** (để xử lý triệt để vấn đề mất cân bằng dữ liệu do nhiễu môi trường).

## 3. Các phụ thuộc (Dependencies)
Dự án sử dụng nền tảng đám mây Edge Impulse để trích xuất đặc trưng MFCC và huấn luyện. Tuy nhiên, nếu muốn chạy hoặc kiểm thử script Python này dưới máy cục bộ (Local), bạn cần cài đặt các thư viện sau:
- `Python` (>= 3.8)
- `tensorflow` (>= 2.8.0)
- `keras`
- `numpy`

## 4. Hướng dẫn cài đặt và chạy (Installation & Execution)

### Cài đặt môi trường (Local)
Mở Terminal/Command Prompt và chạy lệnh sau để cài đặt các phụ thuộc:
```bash
pip install tensorflow numpy