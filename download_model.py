import os
import cv2

# 儲存資料夾路徑
os.environ["MODEL_CACHE_DIR"] = r"C:\collega\ChronosLens"

from inference import get_model

# 1. 載入模型與讀取圖片
model = get_model(model_id="yolo-building/1", api_key="3eXZIKfw1Tl6PYzcO7Qz")
image = cv2.imread("input/pic_1.jpg")

# 2. 執行推論
results = model.infer(image=image)
print("辨識成功！")
