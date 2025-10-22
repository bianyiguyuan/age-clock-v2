import cv2
import torch
import numpy as np
import torch.nn.functional as F
import dlib
import time, os
from single_age import Get_Model, Get_resnet18, Get_CAM, Cut_Detect

# =========================
# 初始化
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] 使用设备: {device}")

main_model = Get_Model(device=device, resume_path='pretrained/china.pth')
main_model.eval()
model_list = Get_resnet18(Weight_path='Bestweight', device=device)

detector = dlib.get_frontal_face_detector()

# 摄像头
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] 无法打开摄像头")
    exit()

os.makedirs("temp_item/live/img", exist_ok=True)
print("[INFO] 严格版实时镜面启动，请面对镜头... 按 'Q' 退出")

# 参数
margin = 0.4
img_size = 224
alpha = 0.35
ages = np.arange(0, 101)
REFRESH_INTERVAL = 5
last_refresh_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    faces = detector(rgb_img, 0)

    if len(faces) == 1:
        d = faces[0]
        x1, y1, x2, y2 = d.left(), d.top(), d.right(), d.bottom()
        w, h = x2 - x1, y2 - y1
        xw1 = max(int(x1 - margin * w), 0)
        yw1 = max(int(y1 - margin * h), 0)
        xw2 = min(int(x2 + margin * w), frame.shape[1] - 1)
        yw2 = min(int(y2 + margin * h), frame.shape[0] - 1)
        face_img = frame[yw1:yw2, xw1:xw2]

        # ====== Step 1: CAM 热力图（完全复刻 Single_age.Get_CAM） ======
        cv2.imwrite("temp_item/live/temp.jpg", face_img)
        try:
            # 使用原函数生成热力图
            Get_CAM(main_model, "temp_item/live/temp.jpg", "temp_item/live/img/Heat_Result.jpg")
            heatmap = cv2.imread("temp_item/live/img/Heat_Result.jpg")
            if heatmap is not None:
                heatmap = cv2.resize(heatmap, (xw2 - xw1, yw2 - yw1))
                frame[yw1:yw2, xw1:xw2] = heatmap
        except Exception as e:
            print(f"[WARN] CAM生成失败: {e}")

        # ====== Step 2: 整体年龄预测 ======
        face_resized = cv2.resize(face_img, (img_size, img_size))
        tensor = torch.from_numpy(np.transpose(face_resized.astype(np.float32), (2, 0, 1))[None] / 255.0).to(device)
        with torch.no_grad():
            output = F.softmax(main_model(tensor), dim=-1).cpu().numpy()
            predicted_age = (output * ages).sum(axis=-1)[0]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"Biological Age: {predicted_age:.1f}",
                    (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2)

        # ====== Step 3: 分区检测（每5秒刷新一次） ======
        if time.time() - last_refresh_time > REFRESH_INTERVAL:
            temp_face = "temp_item/live/face.jpg"
            temp_out = "temp_item/live/img/Cut_Result.jpg"
            cv2.imwrite(temp_face, face_img)
            print("[INFO] 正在刷新分区检测结果...")
            try:
                success, _ = Cut_Detect(model_list, temp_face, temp_out, item_id="live", device=device)
                last_refresh_time = time.time()
            except Exception as e:
                print(f"[WARN] 分区检测失败: {e}")

        # ====== Step 4: 右上角叠加分区结果 ======
        sub_img_path = "temp_item/live/img/Cut_Result.jpg"
        if os.path.exists(sub_img_path):
            sub = cv2.imread(sub_img_path)
            sub = cv2.resize(sub, (260, 260))
            h_sub, w_sub, _ = sub.shape
            frame[20:20 + h_sub, frame.shape[1] - w_sub - 20:frame.shape[1] - 20] = sub

    else:
        cv2.putText(frame, "请面对镜头...", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    cv2.imshow("Smart Mirror - Strict Mode", frame)
    if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] 已退出严格版镜面。")
