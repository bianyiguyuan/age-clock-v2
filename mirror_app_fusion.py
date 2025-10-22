import cv2
import torch
import numpy as np
import torch.nn.functional as F
import dlib
import time, os

from single_age import Get_Model, Get_resnet18, Cut_Detect

# =========================
# 初始化模型
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] 使用设备: {device}")

# 主模型（整体年龄）
model = Get_Model(device=device, resume_path='pretrained/china.pth')
model.eval()

# 分区模型（15个区域）
model_list = Get_resnet18(Weight_path='Bestweight', device=device)

# 注册hook获取CAM特征
features_blobs = []
def hook_feature(module, input, output):
    features_blobs.append(output.data.cpu().numpy())

finalconv_name = 'layer4'
model._modules.get(finalconv_name).register_forward_hook(hook_feature)
params = list(model.parameters())
weight_softmax = np.squeeze(params[-2].data.cpu().numpy())

# 人脸检测器
detector = dlib.get_frontal_face_detector()

# 摄像头
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] 无法打开摄像头")
    exit()

# 临时输出
os.makedirs("temp_item/live/img", exist_ok=True)

print("[INFO] 实时融合模式已启动，请面对镜头... 按 'Q' 退出")

# 参数
img_size = 224
margin = 0.4
alpha = 0.35
ages = np.arange(0, 101)
REFRESH_INTERVAL = 5  # 每隔5秒更新一次分区检测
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

        if face_img.size > 0:
            # 模型推理
            face_resized = cv2.resize(face_img, (img_size, img_size))
            tensor = torch.from_numpy(np.transpose(face_resized.astype(np.float32), (2, 0, 1))[None] / 255.0).to(device)

            with torch.no_grad():
                logit = model(tensor)
                h_x = F.softmax(logit, dim=1).data.squeeze()
                probs, idx = h_x.sort(0, True)
                probs, idx = probs.cpu().numpy(), idx.cpu().numpy()
                features = features_blobs.pop()

            predicted_age = (h_x.cpu().numpy() * ages).sum()

            # CAM热力图
            # ===== CAM热力图生成与叠加 =====
            bz, nc, h, w = features.shape
            cam = weight_softmax[idx[0]].dot(features.reshape((nc, h * w)))
            cam = cam.reshape(h, w)
            cam = cam - np.min(cam)
            cam = cam / np.max(cam)  # 归一化到 [0,1]
            cam_img = np.uint8(255 * cam)

            # 仅在人脸区域生成热力图
            heatmap = cv2.applyColorMap(cv2.resize(cam_img, (face_img.shape[1], face_img.shape[0])), cv2.COLORMAP_JET)
            heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)  # 颜色对齐
            overlay = cv2.addWeighted(face_img, 1 - alpha, heatmap, alpha, 0)

            # 只在人脸区域叠加，不覆盖背景
            frame[yw1:yw2, xw1:xw2] = overlay


            # 分区检测（定时刷新）
            if time.time() - last_refresh_time > REFRESH_INTERVAL:
                temp_face = "temp_item/live/face.jpg"
                temp_out = "temp_item/live/img/Cut_Result.jpg"
                cv2.imwrite(temp_face, face_img)
                print("[INFO] 正在刷新分区检测结果...")
                success, _ = Cut_Detect(model_list, temp_face, temp_out, item_id="live", device=device)
                last_refresh_time = time.time()

            # 显示分区图（右上角小窗）
            sub_img_path = "temp_item/live/img/Cut_Result.jpg"
            if os.path.exists(sub_img_path):
                sub = cv2.imread(sub_img_path)
                sub = cv2.resize(sub, (260, 260))
                h, w, _ = sub.shape
                frame[20:20 + h, frame.shape[1] - w - 20:frame.shape[1] - 20] = sub

            # 主画面显示文字
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Biological Age: {predicted_age:.1f}",
                        (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)
    else:
        cv2.putText(frame, "请面对镜头...", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

    cv2.imshow("Smart Mirror - AgeClock (Fusion Mode)", frame)

    if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] 已退出融合模式。")
