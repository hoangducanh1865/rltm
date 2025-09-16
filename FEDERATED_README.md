# Federated Learning for RLTM

Hệ thống federated learning cho mô hình RLTM (Reinforcement Learning Topic Model) sử dụng gRPC.

## Tính năng

- **Server**: Chờ đợi số lượng client tối thiểu trước khi bắt đầu training
- **Client**: Mỗi client train trên cùng một dataset với federated learning
- **Gradient Sharing**: Gradients được chia sẻ và tính trung bình giữa các client ở mỗi iteration
- **Tương thích**: Hoạt động với mô hình RLTM và cấu hình hiện có

## Cài đặt

1. Tạo và kích hoạt virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # macOS/Linux
```

2. Cài đặt dependencies:
```bash
pip install -r requirements.txt
```

3. Generate các file gRPC:
```bash
./generate_grpc.sh
```

## Sử dụng

### Chế độ Federated Learning

1. **Khởi động Server** (Terminal 1):
```bash
python main.py --min_clients 2
```

2. **Khởi động Client 1** (Terminal 2):
```bash
python main.py --id 1
```

3. **Khởi động Client 2** (Terminal 3):
```bash
python main.py --id 2
```

### Chế độ Standalone (Gốc)

```bash
python main.py
```

## Tham số Command Line

- `--min_clients <số>`: Khởi động server với số client tối thiểu
- `--id <số>`: Khởi động client với ID được chỉ định
- `--server <địa_chỉ>`: Địa chỉ server cho client (mặc định: localhost:50051)
- `--port <cổng>`: Cổng cho server (mặc định: 50051)

## Cách thức hoạt động

1. **Server** chờ đợi cho đến khi có đủ số client tối thiểu kết nối
2. **Client** đăng ký với server và chờ đợi các client khác
3. Khi tất cả client đã sẵn sàng, quá trình training bắt đầu
4. **Đồng bộ hóa** ở mỗi iteration:
   - Mỗi client tính toán gradients từ batch hiện tại
   - Client gửi gradients lên server  
   - Client **CHỜ ĐỢI** cho đến khi server nhận được gradients từ TẤT CẢ client
   - Server tính trung bình gradients và gửi lại cho các client
   - Client cập nhật model parameters với aggregated gradients
   - **TẤT CẢ client di chuyển đến iteration tiếp theo cùng lúc**

> **Lưu ý**: Hệ thống đảm bảo các client luôn đồng bộ với nhau. Client nhanh hơn sẽ chờ đợi client chậm hơn ở mỗi iteration.

## Cấu trúc file

- `main.py`: Entry point chính với command line parsing
- `src/federated/server.py`: gRPC server implementation
- `src/federated/client.py`: gRPC client implementation
- `src/trainer/federated_trainer.py`: Federated training logic
- `federated_learning.proto`: Protocol buffer definitions
- `generate_grpc.sh`: Script để generate gRPC Python files

## Troubleshooting

1. **Port conflicts**: Nếu port 50051 đã được sử dụng, thay đổi port:
```bash
python main.py --min_clients 2 --port 50052
```

2. **Dependencies**: Đảm bảo sử dụng đúng phiên bản:
- grpcio==1.74.0
- grpcio-tools==1.48.2
- protobuf==3.20.3

3. **Test system**: Chạy script test:
```bash
./test_federated.sh
```
