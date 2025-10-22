import numpy as np
import dlib
import cv2
import torch.nn as nn
import pretrainedmodels
import pretrainedmodels.utils
import torch
from pathlib import Path
import torch.nn.functional as F
import time
import sys
import os
import math
import secrets
import string
import shutil
import matplotlib.pyplot as plt
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
from torchvision.models import resnet18
from torchvision import transforms
from PIL import Image
from scipy.spatial import Delaunay
from scipy.interpolate import griddata
from log import log_message
from PIL import Image, ExifTags
import cv2
import numpy as np

def read_correct_image(path):
    img = Image.open(path)
    try:
        # 处理 EXIF 方向
        for orientation in ExifTags.TAGS.keys():
            if ExifTags.TAGS[orientation] == 'Orientation':
                break
        exif = img._getexif()
        if exif is not None and orientation in exif:
            if exif[orientation] == 3:
                img = img.rotate(180, expand=True)
            elif exif[orientation] == 6:
                img = img.rotate(270, expand=True)
            elif exif[orientation] == 8:
                img = img.rotate(90, expand=True)
    except:
        pass
    # 转回 OpenCV 格式
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def get_model(model_name="se_resnext50_32x4d", num_classes=101, pretrained="imagenet"):
    model = pretrainedmodels.__dict__[model_name](pretrained=pretrained)
    dim_feats = model.last_linear.in_features
    model.last_linear = nn.Linear(dim_feats, num_classes)
    model.avg_pool = nn.AdaptiveAvgPool2d(1)
    return model

def draw_label(image, point, label, font=cv2.FONT_HERSHEY_SIMPLEX,
               font_scale=0.8, thickness=1):
    size = cv2.getTextSize(label, font, font_scale, thickness)[0]
    x, y = point
    cv2.rectangle(image, (x, y - size[1]), (x + size[0], y), (255, 153, 51), cv2.FILLED)#BGR
    cv2.putText(image, label, point, font, font_scale, (255, 255, 255), thickness, lineType=cv2.LINE_AA)
    return None

def Detect_single(model, img_path, save_path, device='cuda'):
    #device = "cuda" if torch.cuda.is_available() else "cpu"
    img_size=224
    margin=0.4
    detector = dlib.get_frontal_face_detector()
    img = read_correct_image(img_path)
    h, w, _ = img.shape
    r = 640 / max(w, h)
    source_img = img.copy()
    img=cv2.resize(img, (int(w * r), int(h * r)))#, interpolation=cv2.INTER_CUBIC)
    input_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_h, img_w, _ = np.shape(input_img)
    detected = detector(input_img, 1)
    faces = np.empty((1,img_size, img_size, 3))
    if len(detected) > 1 or len(detected) < 1:
        return False,None
    for i, d in enumerate(detected):
        x1, y1, x2, y2, w, h = d.left(), d.top(), d.right() + 1, d.bottom() + 1, d.width(), d.height()
        xw1 = max(int(x1 - margin * w), 0)
        yw1 = max(int(y1 - margin * h), 0)
        xw2 = min(int(x2 + margin * w), img_w - 1)
        yw2 = min(int(y2 + margin * h), img_h - 1)
        cv2.rectangle(source_img, (math.ceil(x1/r), math.ceil(y1/r)), (math.ceil(x2/r), math.ceil(y2/r)), (102, 255, 102), math.ceil(2/r))#BGR
        faces[0,:,:,:] = cv2.resize(img[yw1:yw2 + 1, xw1:xw2 + 1], (img_size, img_size))#, interpolation=cv2.INTER_CUBIC)
    inputs = torch.from_numpy(np.transpose(faces.astype(np.float32), (0, 3, 1, 2))).to(device)
    outputs = F.softmax(model(inputs), dim=-1).cpu().detach().numpy()
    ages = np.arange(0, 101)
    predicted_ages = (outputs * ages).sum(axis=-1)
    label = "{}".format(int(predicted_ages[0]))
    draw_label(source_img, (math.ceil(d.left()/r), math.ceil(d.top()/r)), label,font_scale=0.8/r, thickness=math.ceil(1/r))
    #os.makedirs('./Detect_Result', mode=0o777, exist_ok=True)
    source_img = source_img[math.ceil(yw1/r):math.ceil(yw2/r),math.ceil(xw1/r):math.ceil(xw2/r),:]
    cv2.imwrite(save_path, source_img)
    return True,label

def Get_Model(device='cuda', resume_path='pretrained/china.pth'):
    print("=> creating model se_resnext50_32x4d")
    model = get_model(model_name="se_resnext50_32x4d", pretrained=None)
    #device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    if resume_path:
        if Path(resume_path).is_file():
            print("=> loading checkpoint '{}'".format(resume_path))
            checkpoint = torch.load(resume_path, map_location="cpu")
            start_epoch = checkpoint['epoch']
            model.load_state_dict(checkpoint['state_dict'])
            print("=> loaded checkpoint '{}' (epoch {})"
                  .format(resume_path, checkpoint['epoch']))
        else:
            log_message(f'没有找到在 [{resume_path}] 找到权重文件！[WARRING]')
            print("=> no checkpoint found at '{}'".format(resume_path))
    model.eval()
    return model

##热力图部分
def returnCAM(feature_conv, weight_softmax, class_idx):
    # generate the class activation maps upsample to 224x224
    size_upsample = (224, 224)
    bz, nc, h, w = feature_conv.shape
    output_cam = []
    for idx in class_idx:
        cam = weight_softmax[idx].dot(feature_conv.reshape((nc, h*w)))
        cam = cam.reshape(h, w)
        cam = cam - np.min(cam)
        cam_img = cam / np.max(cam)
        cam_img = np.uint8(255 * cam_img)
        output_cam.append(cam_img)#cv2.resize(cam_img, size_upsample))
    return output_cam

def cut_img(path):
    img_size = 224
    margin = 0.4
    detector = dlib.get_frontal_face_detector()
    img = read_correct_image(path)

    h, w, _ = img.shape
    r = 640 / max(w, h)
    source_img = img.copy()
    img = cv2.resize(img, (int(w * r), int(h * r)))#, interpolation=cv2.INTER_CUBIC)
    input_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_h, img_w, _ = np.shape(input_img)
    detected = detector(input_img, 1)
    faces = np.empty((1,img_size, img_size, 3))
    if len(detected) > 1 or len(detected) < 1:
        log_message(f'图片 [{path}] 检测到多张人脸或没有人脸！[WARRING]')
        raise Exception("检测到多张人脸或没有人脸")
        return None, None
    for i, d in enumerate(detected):
        x1, y1, x2, y2, w, h = d.left(), d.top(), d.right() + 1, d.bottom() + 1, d.width(), d.height()
        xw1 = max(int(x1 - margin * w), 0)
        yw1 = max(int(y1 - margin * h), 0)
        xw2 = min(int(x2 + margin * w), img_w - 1)
        yw2 = min(int(y2 + margin * h), img_h - 1)
        faces[0,:,:,:] = cv2.resize(img[yw1:yw2 + 1, xw1:xw2 + 1], (img_size, img_size))#,interpolation=cv2.INTER_CUBIC)
        source_img = source_img[int(yw1/r):int((yw2+1)/r), int(xw1/r):int((xw2+1)/r)]
    return faces, source_img

def Get_CAM(model, img_path, save_path):
    #model.to('cpu')
    model.eval()
    # hook the feature extractor
    features_blobs = []
    def hook_feature(module, input, output):
        features_blobs.append(output.data.cpu().numpy())
    finalconv_name = 'layer4'
    model._modules.get(finalconv_name).register_forward_hook(hook_feature)
    # get the softmax weight
    params = list(model.parameters())
    weight_softmax = np.squeeze(params[-2].data.numpy())
    img_size=224
    try:
        face, source_img = cut_img(img_path)
    except:
        print('图片裁剪失败！请检查图片中的人脸是否符合要求！')
        log_message(f'图片 [{img_path}] 裁剪失败！请检查图片中的人脸是否符合要求！[WARRING]')
        return False
    img = face[0,:,:,:]
    inputs = torch.from_numpy(np.transpose(face.astype(np.float32), (0, 3, 1, 2)))
    logit = model(inputs)
    h_x = F.softmax(logit, dim=1).data.squeeze()
    probs, idx = h_x.sort(0, True)
    probs = probs.numpy()
    idx = idx.numpy()
    # generate class activation mapping for the top1 prediction
    CAMs = returnCAM(features_blobs[0], weight_softmax, [idx[0]])
    # render the CAM and output
    height, width, _ = source_img.shape #img_size, img_size
    heatmap = cv2.applyColorMap(cv2.resize(CAMs[0],(width, height),interpolation=cv2.INTER_CUBIC), cv2.COLORMAP_JET)
    result = heatmap * 0.3 + source_img * 0.7
    cv2.imwrite(save_path, result)
    return True 

#分块预测部分
def get_min(List):
    Min=List[0]
    for i in range(len(List)):
        if List[i]<Min:
            Min=List[i]
        else :
            pass
    return Min

def get_max(List):
    Max=List[0]
    for i in range(len(List)):
        if List[i]>Max:
            Max=List[i]
        else :
            pass
    return Max

def get_position(point):
    part=np.zeros((15,4),dtype=np.int32)#[上，下，左，右]
    
    #0额头，取21，24点
    bottom=get_max([point[20][1],point[23][1]])
    width=point[23][0]-point[20][0]
    top=bottom-width#这里的顶部是较小的
    lift=point[20][0]
    right=point[23][0]
    part[0][:]=top,bottom,lift,right
    
    #1眉间，取22，23点
    width=point[22][0]-point[21][0]
    lift=point[21][0]
    right=point[22][0]
    mid=int((point[22][1]+point[21][1])/2)
    top=int(mid-width/2)
    bottom=int(mid+width/2)
    part[1][:]=top,bottom,lift,right
    
    #2右上眼皮，取37，40点
    width=point[39][0]-point[36][0]
    lift=point[36][0]
    right=point[39][0]
    bottom=get_max([point[36][1],point[39][1]])
    top=bottom-width
    part[2][:]=top,bottom,lift,right
    
    #3左上眼皮，取43，46点
    width=point[45][0]-point[42][0]
    lift=point[42][0]
    right=point[45][0]
    bottom=get_max([point[42][1],point[45][1]])
    top=bottom-width
    part[3][:]=top,bottom,lift,right
    
    #4右眼角，取1，18，37点
    width=point[36][0]-point[0][0]
    lift=point[0][0]
    right=point[36][0]
    top=point[17][1]
    bottom=top+width
    part[4][:]=top,bottom,lift,right
    
    #5左眼角，取46，27，17点
    width=point[16][0]-point[45][0]
    lift=point[45][0]
    right=point[16][0]
    top=point[26][1]
    bottom=top+width
    part[5][:]=top,bottom,lift,right
    
    #6右下眼袋，取37，40点
    width=point[39][0]-point[36][0]
    lift=point[36][0]
    right=point[39][0]
    top=get_min([point[39][1],point[36][1]])
    bottom=top+width
    part[6][:]=top,bottom,lift,right
    
    #7左下眼袋，取43，46点
    width=point[45][0]-point[42][0]
    lift=point[42][0]
    right=point[45][0]
    top=get_min([point[45][1],point[42][1]])
    bottom=top+width
    part[7][:]=top,bottom,lift,right
    
    #8鼻梁，取40，43，30点
    width=point[42][0]-point[39][0]
    lift=point[39][0]
    right=point[42][0]
    bottom=point[29][1]
    top=bottom-width
    part[8][:]=top,bottom,lift,right
    
    #9右脸颊，取5，32，49点
    width=point[31][0]-point[4][0]
    lift=point[4][0]
    right=point[31][0]
    bottom=point[48][1]
    top=bottom-width
    part[9][:]=top,bottom,lift,right
    
    #10左脸颊，取13，36，55点
    width=point[12][0]-point[35][0]
    lift=point[35][0]
    right=point[12][0]
    bottom=point[54][1]
    top=bottom-width
    part[10][:]=top,bottom,lift,right
    
    #11嘴巴，取49，34，55点
    width=point[54][0]-point[48][0]
    lift=point[48][0]
    right=point[54][0]
    top=point[33][1]
    bottom=top+width
    part[11][:]=top,bottom,lift,right
    
    #12右腮，取5，49
    width=point[48][0]-point[4][0]
    lift=point[4][0]
    right=point[48][0]
    top=point[48][1]
    bottom=top+width
    part[12][:]=top,bottom,lift,right
    
    #13左腮，取55，13
    width=point[12][0]-point[54][0]
    lift=point[54][0]
    right=point[12][0]
    top=point[54][1]
    bottom=top+width
    part[13][:]=top,bottom,lift,right
    
    #14下巴，取8，9，10
    width=point[9][0]-point[7][0]
    lift=point[7][0]
    right=point[9][0]
    bottom=point[8][1]
    top=bottom-width
    part[14][:]=top,bottom,lift,right
    return part

def cv_imread(file_path):
    return cv2.imdecode(np.fromfile(file_path,dtype=np.uint8),-1)

def cv_imwrite(path,img):
    cv2.imencode('.jpg', img)[1].tofile(path)

def Cut_face(path):
    img_size = 224
    margin = 0.4
    detector = dlib.get_frontal_face_detector()
    img = read_correct_image(path)

    h, w, _ = img.shape
    r = 640 / max(w, h)
    source_img = img.copy()
    img = cv2.resize(img, (int(w * r), int(h * r)))#, interpolation=cv2.INTER_CUBIC)
    input_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_h, img_w, _ = np.shape(input_img)
    detected = detector(input_img, 1)
    if len(detected) > 1 or len(detected) < 1:
        log_message(f'图片 [{path}] 检测到多张人脸或没有人脸！[WARRING]')
        raise Exception("检测到多张人脸或没有人脸")
        return None
    for i, d in enumerate(detected):
        x1, y1, x2, y2, w, h = d.left(), d.top(), d.right() + 1, d.bottom() + 1, d.width(), d.height()
        xw1 = max(int(x1 - margin * w), 0)
        yw1 = max(int(y1 - margin * h), 0)
        xw2 = min(int(x2 + margin * w), img_w - 1)
        yw2 = min(int(y2 + margin * h), img_h - 1)
        source_img = source_img[int(yw1/r):int((yw2+1)/r), int(xw1/r):int((xw2+1)/r)]
    return source_img

def Get_key_point(img_path,predictor,if_paint=False):
    img = Cut_face(img_path)
    l = int(1024/img.shape[1]*img.shape[0])
    r = 1024/img.shape[1]
    source = img.copy()
    img = cv2.resize(img,(1024,l))
    source_img=img.copy()
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    detector = dlib.get_frontal_face_detector()
    dets = detector(gray_img, 1)
    face_count=0
    point=[]
    for i, d in enumerate(dets):# 使用predictor进行人脸关键点检测 shape为返回的结果
        shape = predictor(gray_img, d)
        for index, pt in enumerate(shape.parts()):
            #print('Part {}: {}'.format(index, pt))
            pt_pos = (pt.x, pt.y)
            point.append(pt_pos)
            if if_paint:
                cv2.circle(img, pt_pos, 1, (255, 0, 0), 2)
                #    利用cv2.putText标注序号
                font = cv2.FONT_HERSHEY_SIMPLEX
                cv2.putText(img, str(index+1),pt_pos,font, 0.3, (0, 0, 255),1, cv2.LINE_AA)
    return source_img,point,source,r

def Cut_(Img,part):
    pieces=np.zeros((15,64,64,3))
    for i in range(15):
        I=Img[part[i][0]:part[i][1],part[i][2]:part[i][3],:].copy()
        pieces[i,:,:,:]=cv2.resize(I,(64, 64))
    return pieces

def cut_draw_label(image, part, label, r, font=cv2.FONT_HERSHEY_SIMPLEX,
               font_scale=1, thickness=3):
    #size = cv2.getTextSize(label, font, font_scale, thickness)[0]
    cv2.rectangle(image, (int(part[2]/r), int(part[0]/r)), (int(part[3]/r), int(part[1]/r)), 
                  (0,225,0), int(thickness/r))
    cv2.putText(image, label, (int(((part[2]+part[3])//2-20)/r), int(((part[0]+part[1])//2+10)/r)),
                font, font_scale/r, (255, 255, 255), int(thickness/r), lineType=cv2.LINE_AA)
    
def generate_random_string(length):
    alphabet = string.ascii_letters + string.digits
    random_string = ''.join(secrets.choice(alphabet) for _ in range(length))
    return random_string

def generate_circle_points(center, radius, n_points):
    points = []
    for i in range(n_points):
        angle = 2 * math.pi / n_points * i
        x = center[0] + radius * math.cos(angle)
        y = center[1] + radius * math.sin(angle)
        points.append([x, y])
    return np.array(points)

def Cut_Detect(model_list, img_path, save_path, item_id, device='cuda'):
    labels=['额头','眉间','右上眼皮','左上眼皮','右眼角','左眼角','右下眼袋',
        '左下眼袋','眼间','右鼻唇沟','左鼻唇沟','口周','右口角','左口角','下巴']
    predictor_path = "./pretrained/shape_predictor_68_face_landmarks.dat"
    predictor = dlib.shape_predictor(predictor_path)
    try:
        source_img,point,source,r = Get_key_point(img_path=img_path,predictor=predictor)
        part=get_position(point)
        pieces=Cut_(source_img,part)
    except:
        log_message(f'项目 [{item_id}] 裁剪人脸失败！[WARRING]')
        print(f'Error:{img_path}')
        return False, None
    temp_path = f'Cut_temp_{generate_random_string(5)}'
    os.makedirs(f'./{temp_path}', mode=0o777, exist_ok=True)
    index=0
    for img in pieces:
        cv2.imwrite(f'./{temp_path}/'+str(index)+'.png',img.astype(np.uint8))
        index+=1
    Label=[]
    Weight_path='Bestweight'
    tf = transforms.Compose([transforms.Resize((64, 64)),transforms.ToTensor(),
                             transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])])
    for i in range(15):
        Select=i
        img = Image.open(f'./{temp_path}/'+str(Select)+'.png')
        img=tf(img).unsqueeze(0).to(device)
        model = model_list[i]
        model.to(device)
        model.eval()
        with torch.no_grad():
            outputs = F.softmax(model(img), dim=-1).cpu().detach().numpy()
        ages = np.arange(0, 101)
        predicted_ages = (outputs * ages).sum(axis=-1)
        label = "{}".format(int(predicted_ages[0]))
        Label.append(label)
    shutil.rmtree(f'./{temp_path}')
    for p,l in zip(part,Label):
        cut_draw_label(source, p, l, r)
    cv2.imwrite(save_path, source)
    #print('{} has been down.'.format(img_path))
    Info = {}
    for i in range(15):
        Info[labels[i]] = Label[i]
        #print(labels[i]+'年龄：'+Label[i])
    points=[]#点和年龄标签
    ages = []
    index = 0
    for p,l in zip(part,Label):
        if index == 0:
            points.append([(p[2]+p[3])//2+abs(p[2]-p[3])//2,(p[0]+p[1])//2])
            ages.append(l)
            points.append([(p[2]+p[3])//2-abs(p[2]-p[3])//2,(p[0]+p[1])//2])
            ages.append(l)
            index += 1
        points.append([(p[2]+p[3])//2,(p[0]+p[1])//2])
        ages.append(l)
    tri = Delaunay(points)#获取三角剖分网格
    length, width = source_img.shape[0:2]
    # 绘制三角网格
    points= np.array(points,dtype=np.int32)
    age = np.array(ages,dtype=np.int32)
    face_image = source_img.copy()
    #扩展点的个数
    n_points = 36
    #生成新的点集和年龄数组
    center = np.mean(points, axis=0)
    radius = np.linalg.norm(points - center, axis=1).max() * 1.2
    new_points = generate_circle_points(center, radius, n_points)
    new_age = np.zeros(n_points)
    #合并点集和年龄数组
    all_points = np.concatenate([points, new_points])
    all_age = np.concatenate([age, new_age])
    #对点进行Delaunay三角剖分
    tri = Delaunay(all_points)
    #在网格上插值，得到补全后的年龄数组
    grid_x, grid_y = np.meshgrid(np.arange(face_image.shape[1]), np.arange(face_image.shape[0]))
    age_interp = griddata(all_points, all_age, (grid_x, grid_y), method='cubic')
    #绘制热力图
    heatmap = cv2.applyColorMap(cv2.convertScaleAbs(age_interp, alpha=255/np.nanmax(age_interp)), cv2.COLORMAP_JET)
    #叠加在face_image上
    result = cv2.addWeighted(face_image, 0.5, heatmap, 0.5, 0)
    cv2.imwrite(f'./item/{item_id}/Age.png',result)
    return True, Info

def Get_resnet18(Weight_path = 'Bestweight', device = 'cuda'):
    model_list = []
    for i in range(15):
        num_classes = 101
        model = resnet18()
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        model.load_state_dict(torch.load('./'+Weight_path+'/'+str(i)+'.pth', map_location=device))
        model.to(device)
        model.eval()
        model_list.append(model)
    return model_list