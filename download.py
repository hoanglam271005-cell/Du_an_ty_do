from roboflow import Roboflow

# Khởi tạo Roboflow với API key của bạn
rf = Roboflow(api_key="JydzX5Z5BUPTu3Ms63Y8")

# ĐÃ SỬA: Thêm đuôi -9iyeh vào tên project theo đúng tài khoản của bạn
project = rf.workspace("cy-bnh").project("melon-disease-q4cpw-9iyeh")

# Tải phiên bản số 4 bạn đã tạo
dataset = project.version(4).download("yolov8")