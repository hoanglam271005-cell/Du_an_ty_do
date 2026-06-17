from ultralytics import YOLO

def main():
    # Khởi tạo mô hình YOLOv8 bản Nano
    model = YOLO("yolov8n.pt")

    # Tiến hành Train với bộ dữ liệu Version 2 mới tinh của bạn
    model.train(
        data="melon-disease-4/data.yaml" , # Đã đổi từ nhan-dien-cay-1 sang nhan-dien-cay-2
        epochs=30,       # Tăng lên 20 lượt hoặc nhiều hơn để AI học kỹ các ảnh mới
        imgsz=640,       
        device="cpu"     
    )

if __name__ == "__main__":
    main()