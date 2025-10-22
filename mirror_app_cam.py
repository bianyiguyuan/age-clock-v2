import cv2
import torch
import numpy as np
import torch.nn.functional as F
import dlib
from single_age import Get_Model

# =========================
# 初始化模型与检测器
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[INFO] 使用设备: {device}")

# 加载主模型
model = Get_Model(device=device, resume_path='pretrained/china.pth')
model.eval()

# 注册 forward hook（获取最后一层卷积特征）
features_blobs = []
def hook_feature(module, input, output):
    features_blobs.append(output.data.cpu().numpy())

finalconv_name = 'layer4'
model._modules.get(finalconv_name).register_forward_hook(hook_feature)

# 提取 softmax 权重
params = list(model.parameters())
weight_softmax = np.squeeze(params[-2].data.cpu().numpy())

# 人脸检测器
detector = dlib.get_frontal_face_detector()

# 摄像头初始化
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("[ERROR] 无法打开摄像头")
    exit()

print("[INFO] 实时识别 + 热力图 已启动，请面对镜头... 按 'Q' 退出")

img_size = 224
margin = 0.4
ages = np.arange(0, 101)
alpha = 0.35  # 热力图透明度 (0~1)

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

        # 扩边裁剪
        xw1 = max(int(x1 - margin * w), 0)
        yw1 = max(int(y1 - margin * h), 0)
        xw2 = min(int(x2 + margin * w), frame.shape[1] - 1)
        yw2 = min(int(y2 + margin * h), frame.shape[0] - 1)
        face_img = frame[yw1:yw2, xw1:xw2]

        if face_img.size > 0:
            # 模型输入
            face_resized = cv2.resize(face_img, (img_size, img_size))
            tensor = torch.from_numpy(np.transpose(face_resized.astype(np.float32), (2, 0, 1))[None] / 255.0).to(device)

            # 前向推理
            with torch.no_grad():
                logit = model(tensor)
                h_x = F.softmax(logit, dim=1).data.squeeze()
                probs, idx = h_x.sort(0, True)
                probs, idx = probs.cpu().numpy(), idx.cpu().numpy()
                features = features_blobs.pop()  # 当前帧特征图

            # 预测年龄
            predicted_age = (h_x.cpu().numpy() * ages).sum()

            # 绘制热力图（Class Activation Map）
            bz, nc, h, w = features.shape
            cam = weight_softmax[idx[0]].dot(features.reshape((nc, h * w)))
            cam = cam.reshape(h, w)
            cam = cam - np.min(cam)
            cam_img = np.uint8(255 * cam / np.max(cam))
            heatmap = cv2.applyColorMap(cv2.resize(cam_img, (face_img.shape[1], face_img.shape[0])), cv2.COLORMAP_JET)

            # 将热力图叠加到原图上
            overlay = cv2.addWeighted(face_img, 1 - alpha, heatmap, alpha, 0)
            frame[yw1:yw2, xw1:xw2] = overlay

            # 显示预测结果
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

    cv2.imshow("Smart Mirror - AgeClock (Realtime CAM)", frame)

    if cv2.waitKey(1) & 0xFF in [ord('q'), ord('Q')]:
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] 已退出实时识别。")
