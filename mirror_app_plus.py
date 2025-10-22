import cv2
import torch
import numpy as np
import torch.nn.functional as F
import dlib
import time
import os

from single_age import Get_Model, Get_resnet18, Cut_Detect

# =========================
# 初始化模型与检测器
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] 使用设备: {device}")

# 主模型：整体年龄预测
main_model = Get_Model(device=device, resume_path='pretrained/china.pth')
main_model.eval()

# 分区模型列表（15个resnet18）
model_list = Get_resnet18(Weight_path='Bestweight', device=device)

# Dlib人脸检测器
detector = dlib.get_frontal_face_detector()

# 创建临时输出目录
os.makedirs("temp_item/live/img", exist_ok=True)

# 摄像头启动
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] 无法打开摄像头")
    exit()

print("[INFO] 实时识别已启动，请面对镜头... 按 'Q' 退出")

img_size = 224
margin = 0.4
ages = np.arange(0, 101)

# 分区刷新间隔（秒）
REFRESH_INTERVAL = 5
last_refresh_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)  # 镜像翻转
    rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector(rgb_img, 0)

    if len(faces) == 1:
        d = faces[0]
        x1, y1, x2, y2 = d.left(), d.top(), d.right(), d.bottom()
        w, h = x2 - x1, y2 - y1

        # 扩边裁剪
        xw1 = max(int(x1 - margin * w), 0)
        yw1 = max(int(y1 - margin * h), 0)
        xw2 = min(int(x2 + margin * w), frame.shape[1] - 1)
        yw2 = min(int(y2 + margin * h), frame.shape[0] - 1)
        face_img = frame[yw1:yw2, xw1:xw2]

        # 主模型推理
        if face_img.size > 0:
            face_resized = cv2.resize(face_img, (img_size, img_size))
            tensor = torch.from_numpy(np.transpose(face_resized.astype(np.float32), (2, 0, 1))[None] / 255.0).to(device)
            with torch.no_grad():
                outputs = F.softmax(main_model(tensor), dim=-1).cpu().numpy()
                predicted_age = (outputs * ages).sum(axis=-1)[0]

            # 主画面叠加
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Biological Age: {predicted_age:.1f}",
                        (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)

            # 定时刷新分区检测
            if time.time() - last_refresh_time > REFRESH_INTERVAL:
                temp_img_path = "temp_item/live/face.jpg"
                temp_result_path = "temp_item/live/img/Cut_Result.jpg"

                cv2.imwrite(temp_img_path, face_img)
                print("[INFO] 正在刷新分区预测图...")
                success, info = Cut_Detect(model_list, temp_img_path, temp_result_path, item_id="live", device=device)
                if success:
                    overlay = cv2.imread(temp_result_path)
                    cv2.imshow("Smart Mirror - Subregions", overlay)
                last_refresh_time = time.time()

    elif len(faces) > 1:
        cv2.putText(frame, "⚠️ 检测到多张人脸", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    else:
        cv2.putText(frame, "请面对镜头...", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    # 实时显示主画面
    cv2.imshow("Smart Mirror - AgeClock (Offline)", frame)

    # 退出控制
    if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] 已退出实时识别。")
