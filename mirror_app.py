import cv2
import torch
import numpy as np
import torch.nn.functional as F
import dlib
from single_age import Get_Model, read_correct_image

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] 使用设备: {device}")

model = Get_Model(device=device, resume_path='pretrained/china.pth')
model.eval()

detector = dlib.get_frontal_face_detector()

cap = cv2.VideoCapture(0)  # 摄像头设备号，可改为 1 / 2
if not cap.isOpened():
    print("[ERROR] 无法打开摄像头")
    exit()

print("[INFO] 实时识别已启动，请面对镜头... 按 'Q' 退出")

img_size = 224
margin = 0.4
ages = np.arange(0, 101)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 镜面模式（左右翻转）
    frame = cv2.flip(frame, 1)
    rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 人脸检测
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

        # 模型输入格式
        if face_img.size > 0:
            face_resized = cv2.resize(face_img, (img_size, img_size))
            tensor = torch.from_numpy(np.transpose(face_resized.astype(np.float32), (2, 0, 1))[None] / 255.0).to(device)

            # 前向推理
            with torch.no_grad():
                outputs = F.softmax(model(tensor), dim=-1).cpu().numpy()
                predicted_age = (outputs * ages).sum(axis=-1)[0]

            # 在屏幕上绘制结果
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Biological Age: {predicted_age:.1f}",
                        (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)
    elif len(faces) > 1:
        cv2.putText(frame, "⚠️ 检测到多张人脸", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    else:
        cv2.putText(frame, "请面对镜头...", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    # 实时显示
    cv2.imshow("Smart Mirror - AgeClock (Offline)", frame)

    # 退出控制
    if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] 已退出实时识别。")
