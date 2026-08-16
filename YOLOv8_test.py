import cv2
import torch
from ultralytics import YOLO

def resize_image(image, max_size=800):
    h, w = image.shape[:2]
    if max(h, w) > max_size:
        scale = max_size / max(h, w)
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image, (new_w, new_h))
    return image

# 1. 載入官方原廠模型
# model = YOLO('yolov11n.pt') 
model = YOLO('yolov8x.pt')

# 2. 讀取你的測試照片（挑一張同時有建築、遠景、人的照片）
image_path = 'input/data/pic_13.jpg'
img = cv2.imread(image_path)
img = resize_image(img)
h, w, _ = img.shape
print(f"圖片尺寸: {w}x{h}")

# ────────────────────────────────────────────────────────
# 部分 A：測試 YOLO 偵測（人與建築）
# ────────────────────────────────────────────────────────
results = model(img)
for box in results[0].boxes:
    cls_id = int(box.cls[0])
    label = model.names[cls_id]
    
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    print(f"偵測到物件: {label}, 座標: ({x1}, {y1}) 到 ({x2}, {y2})")
    # 在畫面上畫出框框
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # # 原廠 YOLO 預設有 person 等類別
    # if label in ['person', 'building', 'house']:
    #     # 取得左上角與右下角座標
    #     x1, y1, x2, y2 = map(int, box.xyxy[0])
    #     print(f"偵測到物件: {label}, 座標: ({x1}, {y1}) 到 ({x2}, {y2})")
    #     # 在畫面上畫出框框
    #     cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

# # ────────────────────────────────────────────────────────
# # 部分 B：測試 OpenCV 傳統演算法（抓出畫面中的主導線條）
# # ────────────────────────────────────────────────────────
# gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
# # 使用 Canny 偵測邊緣（這會抓出建築輪廓、地平線、河岸邊緣）
# edges = cv2.Canny(gray, 50, 150, apertureSize=3)

# # 使用線條片段偵測 (LSD) 或 概率霍夫變換 (HoughLinesP)
# lines = cv2.HoughLinesP(edges, 1, torch.pi / 180, threshold=100, minLineLength=100, maxLineGap=10)

# if lines is not None:
#     for line in lines:
#         lx1, ly1, lx2, ly2 = line[0]
#         # 在畫面上畫出偵測到的線條（藍色）
#         # 這些線條向遠方延伸的交點，就是你要計算的消失點
#         cv2.line(img, (lx1, ly1), (lx2, ly2), (255, 0, 0), 1)

# 3. 顯示結果
cv2.imshow('PoC Test', img)
cv2.waitKey(0)
cv2.destroyAllWindows()