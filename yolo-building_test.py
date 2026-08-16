# 
import cv2
import numpy as np
import onnxruntime as ort
import torchvision
import torch
from ultralytics import YOLO

# ==================== 1. 載入模型與設定 ====================
model_path = r"yolo-building\1\weights.onnx"
img_path = "input/pic_4.jpg"

session = ort.InferenceSession(model_path)
input_name = session.get_inputs()[0].name

MODEL_SIZE = 224 
CONF_THRESHOLD = 0.25  
IOU_THRESHOLD = 0.45   

# ==================== 2. 影像標準預處理 (Letterbox) ====================
orig_img = cv2.imread(img_path)
if orig_img is None:
    print("找不到圖片！")
    exit()

orig_h, orig_w = orig_img.shape[:2]

# 計算縮放比例 (以長邊為基準)
scale = MODEL_SIZE / max(orig_h, orig_w)
new_w = int(orig_w * scale)
new_h = int(orig_h * scale)

# 等比例縮小圖片
resized_img = cv2.resize(orig_img, (new_w, new_h))

# 建立一張 224x224 的純黑畫布
letterbox_img = np.zeros((MODEL_SIZE, MODEL_SIZE, 3), dtype=np.uint8)

# 計算將縮小後的圖片「置中」所需的黑邊偏移量 (Pad)
pad_x = (MODEL_SIZE - new_w) // 2
pad_y = (MODEL_SIZE - new_h) // 2

# 把縮小圖貼到黑畫布正中央
letterbox_img[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized_img

# 轉換成模型要求的 NCHW 格式
rgb_img = cv2.cvtColor(letterbox_img, cv2.COLOR_BGR2RGB)
input_data = rgb_img.transpose(2, 0, 1)
input_data = np.expand_dims(input_data, axis=0).astype(np.float32) / 255.0

print(f"原始尺寸: {orig_w}x{orig_h} | 縮放後: {new_w}x{new_h} | 輸入模型形狀: {input_data.shape}")

# ==================== 3. 執行推論 ====================
outputs = session.run(None, {input_name: input_data})
output_matrix = outputs[0]  

if len(output_matrix.shape) == 3:
    output_matrix = output_matrix[0]  

if output_matrix.shape[0] < output_matrix.shape[1]:
    output_matrix = output_matrix.T   

# ==================== 4. 解碼原始數據與座標還原 ====================
boxes = []
confidences = []

for pred in output_matrix:
    scores = pred[4:]
    score = np.max(scores) 

    if score > CONF_THRESHOLD:
        cx, cy, w, h = pred[0:4]

        # 🔥 核心修正：先扣除黑邊偏移量(pad)，再除以縮放比例(scale)，完美還原回原圖座標！
        x1 = int((cx - w / 2 - pad_x) / scale)
        y1 = int((cy - h / 2 - pad_y) / scale)
        x2 = int((cx + w / 2 - pad_x) / scale)
        y2 = int((cy + h / 2 - pad_y) / scale)

        # 邊界防禦：防止座標超出原圖範圍
        x1 = max(0, min(x1, orig_w))
        y1 = max(0, min(y1, orig_h))
        x2 = max(0, min(x2, orig_w))
        y2 = max(0, min(y2, orig_h))

        boxes.append([x1, y1, x2, y2])
        confidences.append(float(score))

# ==================== 5. NMS 過濾重複的框 ====================
if len(boxes) > 0:
    torch_boxes = torch.tensor(boxes, dtype=torch.float32)
    torch_confs = torch.tensor(confidences, dtype=torch.float32)
    
    keep_indices = torchvision.ops.nms(torch_boxes, torch_confs, IOU_THRESHOLD).tolist()
    
    # ==================== 6. 直接在「原圖」上畫框 ====================
    for idx in keep_indices:
        x1, y1, x2, y2 = boxes[idx]
        score = confidences[idx]
        
        # 直接畫在乾淨的 orig_img 上，完全不需要黑邊圖片！
        cv2.rectangle(orig_img, (x1, y1), (x2, y2), (0, 255, 0), 3)
        label = f"building: {score:.2f}"
        cv2.putText(orig_img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        print(f"成功偵測！原圖座標: ({x1}, {y1}) 到 ({x2}, {y2})，信心度: {score:.2f}")
else:
    print("未偵測到任何符合門檻的建築物。")
    
# ==================== 7. yolov8x 推論 ====================
show_scale = 900 / max(orig_h, orig_w)
result_1 = cv2.resize(orig_img, (int(orig_w * show_scale), int(orig_h * show_scale)))

model = YOLO('yolov8x.pt')
results = model(result_1)
for box in results[0].boxes:
    cls_id = int(box.cls[0])
    label = model.names[cls_id]
    
    if label in ['building', 'house']:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        print(f"偵測到物件: {label}, 座標: ({x1}, {y1}) 到 ({x2}, {y2})")
        # 在畫面上畫出框框
        cv2.rectangle(result_1, (x1, y1), (x2, y2), (0, 0, 255), 2)

# ==================== 8. 顯示結果 ====================
cv2.imshow("ONNX Pure Result (No Padding)", result_1)
print("\n🎉 畫框完成！")
cv2.waitKey(0)
cv2.destroyAllWindows()
