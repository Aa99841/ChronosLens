import os
import cv2
import tempfile
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image, ImageOps
from matplotlib import gridspec
from matplotlib import pyplot as plt
from scipy import stats
from itertools import combinations
from skimage.measure import label, regionprops

# -------- 加上中文 --------
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']
plt.rcParams['axes.unicode_minus'] = False 
# ----------------------------

def create_ade20k_label_colormap():
    """建立 ADE20K 語義分割基準所使用的顏色表 (RGB)"""
    return np.asarray([
      [0, 0, 0],
      [120, 120, 120],
      [180, 120, 120],
      [6, 230, 230],
      [80, 50, 50],
      [4, 200, 3],
      [120, 120, 80],
      [140, 140, 140],
      [204, 5, 255],
      [230, 230, 230],
      [4, 250, 7],
      [224, 5, 255],
      [235, 255, 7],
      [150, 5, 61],
      [120, 120, 70],
      [8, 255, 51],
      [255, 6, 82],
      [143, 255, 140],
      [204, 255, 4],
      [255, 51, 7],
      [204, 70, 3],
      [0, 102, 200],
      [61, 230, 250],
      [255, 6, 51],
      [11, 102, 255],
      [255, 7, 71],
      [255, 9, 224],
      [9, 7, 230],
      [220, 220, 220],
      [255, 9, 92],
      [112, 9, 255],
      [8, 255, 214],
      [7, 255, 224],
      [255, 184, 6],
      [10, 255, 71],
      [255, 41, 10],
      [7, 255, 255],
      [224, 255, 8],
      [102, 8, 255],
      [255, 61, 6],
      [255, 194, 7],
      [255, 122, 8],
      [0, 255, 20],
      [255, 8, 41],
      [255, 5, 153],
      [6, 51, 255],
      [235, 12, 255],
      [160, 150, 20],
      [0, 163, 255],
      [140, 140, 140],
      [250, 10, 15],
      [20, 255, 0],
      [31, 255, 0],
      [255, 31, 0],
      [255, 224, 0],
      [153, 255, 0],
      [0, 0, 255],
      [255, 71, 0],
      [0, 235, 255],
      [0, 173, 255],
      [31, 0, 255],
      [11, 200, 200],
      [255, 82, 0],
      [0, 255, 245],
      [0, 61, 255],
      [0, 255, 112],
      [0, 255, 133],
      [255, 0, 0],
      [255, 163, 0],
      [255, 102, 0],
      [194, 255, 0],
      [0, 143, 255],
      [51, 255, 0],
      [0, 82, 255],
      [0, 255, 41],
      [0, 255, 173],
      [10, 0, 255],
      [173, 255, 0],
      [0, 255, 153],
      [255, 92, 0],
      [255, 0, 255],
      [255, 0, 245],
      [255, 0, 102],
      [255, 173, 0],
      [255, 0, 20],
      [255, 184, 184],
      [0, 31, 255],
      [0, 255, 61],
      [0, 71, 255],
      [255, 0, 204],
      [0, 255, 194],
      [0, 255, 82],
      [0, 10, 255],
      [0, 112, 255],
      [51, 0, 255],
      [0, 194, 255],
      [0, 122, 255],
      [0, 255, 163],
      [255, 153, 0],
      [0, 255, 10],
      [255, 112, 0],
      [143, 255, 0],
      [82, 0, 255],
      [163, 255, 0],
      [255, 235, 0],
      [8, 184, 170],
      [133, 0, 255],
      [0, 255, 92],
      [184, 0, 255],
      [255, 0, 31],
      [0, 184, 255],
      [0, 214, 255],
      [255, 0, 112],
      [92, 255, 0],
      [0, 224, 255],
      [112, 224, 255],
      [70, 184, 160],
      [163, 0, 255],
      [153, 0, 255],
      [71, 255, 0],
      [255, 0, 163],
      [255, 204, 0],
      [255, 0, 143],
      [0, 255, 235],
      [133, 255, 0],
      [255, 0, 235],
      [245, 0, 255],
      [255, 0, 122],
      [255, 245, 0],
      [10, 190, 212],
      [214, 255, 0],
      [0, 204, 255],
      [20, 0, 255],
      [255, 255, 0],
      [0, 153, 255],
      [0, 41, 255],
      [0, 255, 204],
      [41, 0, 255],
      [41, 255, 0],
      [173, 0, 255],
      [0, 245, 255],
      [71, 0, 255],
      [122, 0, 255],
      [0, 255, 184],
      [0, 92, 255],
      [184, 255, 0],
      [0, 133, 255],
      [255, 214, 0],
      [25, 194, 194],
      [102, 255, 0],
      [92, 0, 255],
  ])

def label_to_color_image(label):
    """將只包含類別 ID 的 2D 矩陣，映射轉換為帶有 RGB 顏色的彩色視覺化圖像"""
    if label.ndim != 2:
        raise ValueError('Expect 2-D input label')

    colormap = create_ade20k_label_colormap()

    if np.max(label) >= len(colormap):
        raise ValueError('label value too large.')

    return colormap[label]

def fill_small_islands(mask, min_size=900):
    """
    升級版孤島消除：透過多輪迭代與面積排序，徹底解決小島鏈式反應殘留的問題
    """
    # 確保使用 int32 避免 ADE20K 超過 127 的標籤溢位
    refined_mask = mask.copy().astype(np.int32)
    
    loop_count = 0
    max_loops = 10 # 設定最大迭代次數，避免極端情況下的死迴圈
    
    while loop_count < max_loops:
        # 重新標記當前地圖的所有連通域
        labeled_mask, num_features = label(refined_mask, return_num=True, background=-1)
        
        # 找出所有小於指定門檻的孤島
        all_props = regionprops(labeled_mask)
        small_islands = [p for p in all_props if p.area < min_size]
        
        # 如果沒有半個小碎塊了，完美退出！
        if not small_islands:
            break
            
        # 【核心修正一】：按面積從小到大排序，由最微小的雜訊開始逐一往外蠶食
        small_islands.sort(key=lambda x: x.area)
        
        changed = False
        H, W = refined_mask.shape
        
        for prop in small_islands:
            current_island_id = prop.label
            
            # 取得該小區域的 Bounding Box 並向外擴大 1~2 像素以捕捉周圍的鄰居
            minr, minc, maxr, maxc = prop.bbox
            r_start = max(0, minr - 1)
            r_end = min(H, maxr + 1)
            c_start = max(0, minc - 1)
            c_end = min(W, maxc + 1)
            
            sub_mask = refined_mask[r_start:r_end, c_start:c_end]
            sub_labeled = labeled_mask[r_start:r_end, c_start:c_end]
            
            # 鄰居過濾器：只要不是目前這個連通域的像素，都是鄰居
            neighbor_filter = (sub_labeled != current_island_id)
            neighbor_pixels = sub_mask[neighbor_filter]
            
            if len(neighbor_pixels) > 0:
                # 計算周圍最主流的類別是什麼
                mode_res = stats.mode(neighbor_pixels, keepdims=False)
                most_frequent_label = mode_res.mode
                
                # 【核心修正二】：直接更新在 refined_mask 上，讓後面的區域能即時參考變更
                refined_mask[labeled_mask == current_island_id] = most_frequent_label
                changed = True
        
        # 如果整輪跑完都沒有任何像素被改變，說明已經到了極限，退出迴圈
        if not changed:
            break
            
        loop_count += 1
        
    return refined_mask

def extract_multi_interface_and_best_horizon(seg_map, sky_id=3, bld_id=2, mount_id=16, floor_ids=[10, 4, 141], water_id = [61, 22, 27]):
    """
    1. 指定多種核心交界對（Channel），分別找出每一種交界的最佳局部線段（做為構圖參考）
    2. 從所有收集到的指定水平線段中，透過綜合評分（最平+最低）選出最終的天際線/地平線
    """

    h, w = seg_map.shape
    
    # 定義你想觀測的指定交界組合 (可自由增減)
    # 格式: (上方類別遮罩, 下方類別遮罩, 構圖線名稱)
    is_sky = (seg_map == sky_id)
    is_bld = (seg_map == bld_id)
    is_mount = (seg_map == mount_id)
    is_floor = np.isin(seg_map, floor_ids)
    is_water = np.isin(seg_map, water_id)
    
    channels = [
        (is_sky, is_bld, "Sky-Building Interface"),
        (is_sky, is_mount, "Sky-Mountain Interface"),
        (is_bld, is_floor, "Building-Floor Interface"),
        (is_mount, is_floor, "Mountain-Floor Interface"),
        (is_floor, is_water, "Shoreline Interface"),
        (is_bld, is_water, "bid-water Interface")
    ]

    all_horizontal_segments = [] # 用來評選最終天際線
    channel_best_lines = {}      # 記錄每一個指定交界的各自最佳解
    
    for up_mask, down_mask, channel_name in channels:
        if np.sum(up_mask) == 0 or np.sum(down_mask) == 0:
            continue
            
        # 嚴格的「上-下」交界矩陣平移檢測
        interface_booleans = up_mask[:-1, :] & down_mask[1:, :]
        interface_mask = np.zeros((h, w), dtype=np.uint8)
        interface_mask[:-1, :][interface_booleans] = 255
        
        # 排除四週邊界雜訊
        interface_mask[:5, :] = 0
        interface_mask[:, :5] = 0
        interface_mask[:, w-5:] = 0
        
        # 對該特定通道進行線段提取
        lines = cv2.HoughLinesP(interface_mask, rho=1, theta=np.pi/180, threshold=12, 
                                minLineLength=20, maxLineGap=6)
        
        ch_candidates = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                slope = np.abs((y2 - y1) / (x2 - x1)) if x2 != x1 else 999
                
                if slope < 0.26: # 限制在約15度以內的水平延伸段
                    avg_y = (y1 + y2) / 2
                    length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                    
                    data = {'pts': (x1, y1, x2, y2), 'slope': slope, 'y': avg_y, 'len': length, 'ch': channel_name}
                    ch_candidates.append(data)
                    all_horizontal_segments.append(data)
        
        # 尋找「該通道內部」最長且最平的最佳解，做為單獨構圖參考資料
        if ch_candidates:
            # 通道內評分：長度長、斜率平優先
            ch_candidates.sort(key=lambda x: (x['len'] / (x['slope'] + 0.01)), reverse=True)
            best_ch_item = ch_candidates[0]
            
            # 延伸成無限長直線方便繪圖
            x1, y1, x2, y2 = best_ch_item['pts']
            k = (y2 - y1) / (x2 - x1) if x2 != x1 else 0
            y_l = int(k * (0 - x1) + y1)
            y_r = int(k * (w - x1) + y1)
            channel_best_lines[channel_name] = ((0, y_l), (w, y_r))

    # ---- 評選出全圖唯一的「最佳天際線」 ----
    if not all_horizontal_segments:
        return None, channel_best_lines

    ys = np.array([l['y'] for l in all_horizontal_segments])
    slopes = np.array([l['slope'] for l in all_horizontal_segments])
    
    max_y, min_y = np.max(ys), np.min(ys)
    max_slope, min_slope = np.max(slopes), np.min(slopes)
    
    y_denom = (max_y - min_y) if max_y != min_y else 1
    slope_denom = (max_slope - min_slope) if max_slope != min_slope else 1

    master_horizon = None
    min_score = float('inf')

    for l in all_horizontal_segments:
        # 正規化得分 (越低越好)
        norm_y_score = (max_y - l['y']) / y_denom         # Y 越大（越低點）分數越低
        norm_slope_score = (l['slope'] - min_slope) / slope_denom # 斜率越小（越平）分數越低
        
        # 綜合評估分數 (各佔50%)
        score = 0.5 * norm_y_score + 0.5 * norm_slope_score
        
        if score < min_score:
            min_score = score
            x1, y1, x2, y2 = l['pts']
            k = (y2 - y1) / (x2 - x1) if x2 != x1 else 0
            master_horizon = ((0, int(k*(0-x1)+y1)), (w, int(k*(w-x1)+y1)))

    return master_horizon, 

def extract_multi_interface_horizon_and_vp(seg_map, sky_id=3, bld_id=2, mount_id=16, floor_ids=[10, 4, 141], water_id=[61, 22, 27]):
    """
    優化最終版：
    1. 地平線：維持多通道指定提取（最平最低優先）。
    2. 消失點：採用「地板核心聚合機制」，只抓與地板/路徑相交的巨觀邊緣，徹底斷絕天空與外圍干擾。
    3. 點集分流：將地板邊緣點依「左傾」與「右傾」分流，確保能擬合出至少兩條（左、右）宏觀長走勢線來求消失點。
    """

    h, w = seg_map.shape
    
    # 建立各物件類別的布林遮罩
    is_sky = (seg_map == sky_id)
    is_bld = (seg_map == bld_id)
    is_mount = (seg_map == mount_id) | (seg_map == 18) # 合併山與植物(18)
    is_floor = np.isin(seg_map, floor_ids)
    is_water = np.isin(seg_map, water_id)
    
    # 【地平線/天際線】專用的多通道定義
    horizon_channels = [
        (is_sky, is_bld, "Sky-Building Interface"),
        (is_sky, is_mount, "Sky-Mountain Interface"),
        (is_bld, is_floor, "Building-Floor Interface"),
        (is_mount, is_floor, "Mountain-Floor Interface"),
        (is_floor, is_water, "Shoreline Interface"),
        (is_sky, is_water, "Sea Level")
    ]
    
    Weighted_table = {
        "Sky-Building Interface": 12,
        "Sky-Mountain Interface": 12,
        "Building-Floor Interface": 3,
        "Mountain-Floor Interface": 3,
        "Shoreline Interface": 5,
        "Sea Level": 1  
    }

    all_horizontal_segments = []  
    channel_best_lines = {}       
    
    # 【消失點專用】核心聚合點集：只收集跟「地板」相接的邊緣點
    vp_pts_left_skew = []   # 存放左傾的點 (斜率為正，在影像坐標系中通常是 \)
    vp_pts_right_skew = []  # 存放右傾的點 (斜率為負，在影像坐標系中通常是 /)

    # 同時進行通道掃描
    for up_mask, down_mask, channel_name in horizon_channels:
        if np.sum(up_mask) == 0 or np.sum(down_mask) == 0:
            continue
            
        interface_booleans = up_mask[:-1, :] & down_mask[1:, :]
        interface_mask = np.zeros((h, w), dtype=np.uint8)
        interface_mask[:-1, :][interface_booleans] = 255
        
        # 排除影像四周極邊緣的裁切雜訊
        interface_mask[:5, :] = 0
        interface_mask[:, :5] = 0
        interface_mask[:, w-5:] = 0
        
        lines = cv2.HoughLinesP(interface_mask, rho=1, theta=np.pi/180, threshold=12, 
                                minLineLength=20, maxLineGap=6)
        
        ch_horizontal_candidates = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                dx = x2 - x1
                dy = y2 - y1
                if dx == 0: continue
                slope = dy / dx
                abs_slope = np.abs(slope)
                
                # ---- 1. 水平線分流（地平線用） ----
                if abs_slope < 0.26:
                    avg_y = (y1 + y2) / 2
                    length = np.sqrt(dx**2 + dy**2)
                    data = {'pts': (x1, y1, x2, y2), 'slope': abs_slope, 'y': avg_y, 'len': length, 'ch': channel_name}
                    ch_horizontal_candidates.append(data)
                    all_horizontal_segments.append(data)
                
                # ---- 2. 縱深線分流（消失點用）：嚴格限定只拿與「地板/水體」相關的核心交界 ----
                elif 0.26 <= abs_slope <= 3.73:
                    if "Floor" in channel_name or "Shoreline" in channel_name:
                        # 依據斜率的正負號，將點強迫分流到「左側引導線」或「右側引導線」的群組中
                        if slope > 0:
                            vp_pts_left_skew.append((x1, y1))
                            vp_pts_left_skew.append((x2, y2))
                        else:
                            vp_pts_right_skew.append((x1, y1))
                            vp_pts_right_skew.append((x2, y2))
        
        if ch_horizontal_candidates:
            ch_horizontal_candidates.sort(key=lambda x: (x['len'] / (x['slope'] + 0.01)), reverse=True)
            best_ch_item = ch_horizontal_candidates[0]
            x1, y1, x2, y2 = best_ch_item['pts']
            k = (y2 - y1) / (x2 - x1) if x2 != x1 else 0
            channel_best_lines[channel_name] = ((0, int(k*(0-x1)+y1)), (w, int(k*(w-x1)+y1)))

    # ==========================================
    # 計算 1：評選出主地平線 (維持原優化邏輯)
    # ==========================================
    master_horizon = None
    if all_horizontal_segments:
        ys = np.array([l['y'] for l in all_horizontal_segments])
        slopes = np.array([l['slope'] for l in all_horizontal_segments])
        max_y, min_y = np.max(ys), np.min(ys)
        max_slope, min_slope = np.max(slopes), np.min(slopes)
        y_denom = (max_y - min_y) if max_y != min_y else 1
        slope_denom = (max_slope - min_slope) if max_slope != min_slope else 1

        min_score = float('inf')
        for l in all_horizontal_segments:
            norm_y_score = (max_y - l['y']) / y_denom
            norm_slope_score = (l['slope'] - min_slope) / slope_denom
            weight = Weighted_table[l['ch']] / 6
            score = 0.8 * weight + 0.5 * norm_slope_score
            print(f"score: {score} | channel name: {l['ch']}")
            if score < min_score:
                min_score = score
                x1, y1, x2, y2 = l['pts']
                k = (y2 - y1) / (x2 - x1) if x2 != x1 else 0
                master_horizon = ((0, int(k*(0-x1)+y1)), (w, int(k*(w-x1)+y1)))

    # ==========================================
    # 計算 2：消失點（透過左、右兩組核心長走勢線擬合）
    # ==========================================
    guiding_lines = []
    vp_coord = None
    
    # 擬合左側走勢長線
    if len(vp_pts_left_skew) >= 4:
        pts_np = np.array(vp_pts_left_skew, dtype=np.int32)
        [vx, vy, x0, y0] = cv2.fitLine(pts_np, cv2.DIST_L2, 0, 0.01, 0.01)
        if vx != 0:
            k = float(vy / vx)
            y_l = int(k * (0 - x0) + y0)
            y_w = int(k * (w - x0) + y0)
            guiding_lines.append((0, y_l, w, y_w, k))
            
    # 擬合右側走勢長線
    if len(vp_pts_right_skew) >= 4:
        pts_np = np.array(vp_pts_right_skew, dtype=np.int32)
        [vx, vy, x0, y0] = cv2.fitLine(pts_np, cv2.DIST_L2, 0, 0.01, 0.01)
        if vx != 0:
            k = float(vy / vx)
            y_l = int(k * (0 - x0) + y0)
            y_w = int(k * (w - x0) + y0)
            guiding_lines.append((0, y_l, w, y_w, k))

    # 如果順利得到至少兩條（一左一右）宏觀引導線，直接計算精準交點
    if len(guiding_lines) >= 2:
        x1, y1, x2, y2, k1 = guiding_lines[0]
        x3, y3, x4, y4, k2 = guiding_lines[1]
        
        if abs(k1 - k2) > 0.05: # 防止平行
            b1 = y1 - k1 * x1
            b2 = y3 - k2 * x3
            px = (b2 - b1) / (k1 - k2)
            py = k1 * px + b1
            
            # 允許消失點落在畫面內或外圍合理延伸區
            if -w*0.3 < px < w*1.3 and -h*0.3 < py < h*1.3:
                vp_coord = (int(px), int(py))

    return master_horizon, channel_best_lines, vp_coord, guiding_lines

def show_mask(seg_map):
    print("\n" + "="*50)
    print(f"{'區域 ID':<8}{'類別名稱 (ID)':<18}{'面積 (像素大小)':<12}{'佔畫面比例':<10}")
    print("="*50)
    
    final_labeled_mask, num_features = label(seg_map, return_num=True, background=-1)

    total_pixels = seg_map.size
    sum = 0

    mask_data = []

    # 遍歷每一個獨立的區域 (Region)
    for i, prop in enumerate(regionprops(final_labeled_mask), start=1):
        area = prop.area
        
        coord = prop.coords[0]
        class_id = seg_map[coord[0], coord[1]]
        
        # 根據 ID 對照出類別名稱
        class_name = LABEL_NAMES[class_id] if class_id < len(LABEL_NAMES) else "Unknown"
        
        # 計算佔整張圖的百分比
        percentage = (area / total_pixels) * 100
        
        cy, cx = prop.centroid
        center = np.array([cx, cy])
        
        # 印出結果
        print(f"{i:<8}{f'{class_name} ({class_id})':<24}{area:<12}{percentage:.2f}%")
        
        # 存入資料結構
        mask_data.append({
            "Region_ID": i,
            "Class_ID": class_id,
            "Class_Name": class_name,
            "Area_Pixels": area,
            "Percentage": percentage,
            "center": center
        })
        sum += percentage

    print("="*50)
    print(f"total pixels: {total_pixels} || percentage: {sum}")
    print("="*50 + "\n")
    return mask_data
  
def vis_segmentation_with_horizon(image, seg_map):
    """
    進階視覺化：在原圖與分割圖上同步畫出擬合的水平線
    """
    h, w = seg_map.shape
    plt.figure(figsize=(15, 5))
    grid_spec = gridspec.GridSpec(1, 4, width_ratios=[6, 6, 6, 1])
    
    # 提取水平線資訊
    master_horizon, ch_lines = extract_multi_interface_and_best_horizon(seg_map)
    
    color_palette = {
        "Sky-Building Interface": "#FF00FF",  # 洋紅 (Magenta)
        "Sky-Mountain Interface": "#00FF00",  # 綠色
        "Building-Floor Interface": "#00FFFF", # 青色 (Cyan)
        "Mountain-Floor Interface": "#000000FF"  # 橘色
    }

    # 1. 輸入原圖 + 水平線
    plt.subplot(grid_spec[0])
    plt.imshow(image)
    
    # 1. 繪製各個指定類別交界的各自最佳解
    for ch_name, line_pts in ch_lines.items():
        (x1, y1), (x2, y2) = line_pts
        plt.plot([x1, x2], [y1, y2], color=color_palette.get(ch_name, 'yellow'), 
                 linestyle='--', linewidth=1.5, label=f"Ref: {ch_name}")
        
    # 2. 繪製最終綜合評選出的黃金天際線
    if master_horizon is not None:
        (x1, y1), (x2, y2) = master_horizon
        plt.plot([x1, x2], [y1, y2], color='red', linewidth=3.5, label='★ Master Horizon')
        y = (y1 + y2) / 2
        y_ratio = y / h
        
    plt.axis('off')
    plt.title('Input Image with Horizon')

    # 2. 分割圖
    plt.subplot(grid_spec[1])
    seg_image = label_to_color_image(seg_map).astype(np.uint8)
    plt.imshow(seg_image)
    plt.axis('off')
    plt.title('Segmentation Map')
    
    # 3. 疊加圖 + 水平線
    plt.subplot(grid_spec[2])
    plt.imshow(image)
    plt.imshow(seg_image, alpha=0.5) # 稍微調高透明度讓線條更明顯

    # 4. 圖例
    unique_labels = np.unique(seg_map)
    ax = plt.subplot(grid_spec[3])
    plt.imshow(FULL_COLOR_MAP[unique_labels].astype(np.uint8), interpolation='nearest')
    ax.yaxis.tick_right()
    plt.yticks(range(len(unique_labels)), LABEL_NAMES[unique_labels])
    plt.xticks([], [])
    plt.grid(False)
    
    plt.show()
    
    # 輸出文字推薦
    if y_ratio is not None:
        print(f"📊 水平線分析結果：")
        print(f"  - 垂直位置比例: {y_ratio*100:.1f}% (0%代表最頂, 100%代表最底)")
        
        if y_ratio < 0.33:
            print("💡 構圖推薦：當前天空比例較少（地平線偏上）。若地面景物較平淡，建議將鏡頭往上抬 (Tilt Up)，讓天際線落在畫面的下 1/3 處（三分法）。")
        elif y_ratio > 0.66:
            print("💡 構圖推薦：當前天空比例過多（地平線偏下）。若天空雲彩不夠豐富，建議將鏡頭往下壓 (Tilt Down)，讓地平線落在畫面的上 1/3 處（三分法）。")
        else:
            print("💡 構圖推薦：地平線位置良好，接近黃金三分法區間，畫面視覺結構非常平衡！")
    
def vis_segmentation_with_all_geometric(image, seg_map):
    """
    配合優化後的數據流進行繪圖：
    線段全部源自指定的大類別 Interface 邊緣，不夾帶物件內部的雜訊。
    """
    h, w = seg_map.shape
    plt.figure(figsize=(18, 6))
    grid_spec = gridspec.GridSpec(1, 3, width_ratios=[8, 8, 2])
    
    # 提取所有純淨的幾何結構數據
    master_horizon, ch_lines, vp_coord, guiding_lines = extract_multi_interface_horizon_and_vp(seg_map)
    
    # ---- 子圖 1：原始影像 + 純淨幾何結構 ----
    plt.subplot(grid_spec[0])
    plt.imshow(image)
    
    # 1. 畫出縱深引導線 (黃細線) -> 這些線只會出現在大物件交界上
    for i, line in enumerate(guiding_lines):
        x1, y1, x2, y2, _ = line
        lbl = "指定交界走勢線 (消失點用)" if i == 0 else ""
        plt.plot([x1, x2], [y1, y2], color='#FFFF00', linewidth=1.2, alpha=0.6, label=lbl)
        
    # 2. 畫出各指定通道的最佳參考水平線 (彩色虛線)
    color_palette = {
        "Sky-Building Interface": "#FF00FF",
        "Sky-Mountain Interface": "#00FF00",
        "Building-Floor Interface": "#00FFFF",
        "Mountain-Floor Interface": "#FFA500",
        "Shoreline Interface": "#1E90FF"
    }
    for ch_name, line_pts in ch_lines.items():
        (x1, y1), (x2, y2) = line_pts
        plt.plot([x1, x2], [y1, y2], color=color_palette.get(ch_name, '#FFFFFF'), 
                 linestyle='--', linewidth=1.8, label=f"Ref: {ch_name}")
        
    # 3. 畫出最終勝出的地平線 (紅粗線)
    y_ratio = None
    if master_horizon is not None:
        (x1, y1), (x2, y2) = master_horizon
        plt.plot([x1, x2], [y1, y2], color='#FF0000', linewidth=3.5, label='★ Master Horizon')
        y_ratio = ((y1 + y2) / 2) / h
        
    # 4. 標記消失點 (藍大星號)
    if vp_coord is not None:
        plt.scatter(vp_coord[0], vp_coord[1], color='#0072C8', marker='*', s=300, 
                    zorder=5, label=f'⚡ 消失點 ({vp_coord[0]},{vp_coord[1]})')
    else:
        print("⚠️ 消失點未能成功擬合。")
        
    plt.xlim(0, w)
    plt.ylim(h, 0)
    plt.legend(loc='upper right', bbox_to_anchor=(1.05, 1.0))
    plt.title('影像指定交界之幾何特徵提取', fontsize=14)
    plt.axis('off')

    # ---- 子圖 2：語義分割圖 ----
    plt.subplot(grid_spec[1])
    seg_image = label_to_color_image(seg_map).astype(np.uint8)
    plt.imshow(seg_image)
    if master_horizon is not None:
        (x1, y1), (x2, y2) = master_horizon
        plt.plot([x1, x2], [y1, y2], color='white', linewidth=1.5, linestyle=':')
    if vp_coord is not None:
        plt.scatter(vp_coord[0], vp_coord[1], color='white', marker='x', s=100, zorder=5)
    plt.title('語義分割參考圖 (Smoothed)', fontsize=14)
    plt.axis('off')
    
    # ---- 子圖 3：ADE20K 圖例 ----
    unique_labels = np.unique(seg_map)
    ax = plt.subplot(grid_spec[2])
    plt.imshow(FULL_COLOR_MAP[unique_labels].astype(np.uint8), interpolation='nearest')
    ax.yaxis.tick_right()
    plt.yticks(range(len(unique_labels)), LABEL_NAMES[unique_labels])
    plt.xticks([], [])
    plt.grid(False)
    
    plt.tight_layout()
    plt.show()
    
    if y_ratio is not None:
        print(f"📊 水平線分析結果：")
        print(f"  - 垂直位置比例: {y_ratio*100:.1f}% (0%代表最頂, 100%代表最底)")
        
        if y_ratio < 0.33:
            print("💡 構圖推薦：當前天空比例較少（地平線偏上）。若地面景物較平淡，建議將鏡頭往上抬 (Tilt Up)，讓天際線落在畫面的下 1/3 處（三分法）。")
        elif y_ratio > 0.66:
            print("💡 構圖推薦：當前天空比例過多（地平線偏下）。若天空雲彩不夠豐富，建議將鏡頭往下壓 (Tilt Down)，讓地平線落在畫面的上 1/3 處（三分法）。")
        else:
            print("💡 構圖推薦：地平線位置良好，接近黃金三分法區間，畫面視覺結構非常平衡！")

# ==========================================
# 階段 1：載入 TFLite 模型並設定輸入輸出張量
# ==========================================
tflite_path = "input\\model\\ADE20k.tflite"
interpreter = tf.lite.Interpreter(model_path=tflite_path)

# 分配記憶體空間
interpreter.allocate_tensors()
# 獲取模型輸入與輸出的詳細資訊
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# 獲取模型要求的影像尺寸
input_size = input_details[0]['shape'][2], input_details[0]['shape'][1]
print(f"模型要求的輸入尺寸 (寬, 高): {input_size}")


# ==========================================
# 階段 2：影像預處理（調整長寬比與縮放）
# ==========================================

# 讀取原始影像
image_bgr = cv2.imread("input\\data\\test_1.jpg")
image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

start_time = time.time()

# resize
old_height, old_width, _ = image_rgb.shape
old_size = (old_width, old_height)
desired_ratio = input_size[0] / input_size[1]
old_ratio = old_size[0] / old_size[1]

if old_ratio < desired_ratio: 
    new_size = (old_size[0], int(old_size[0] / desired_ratio))
else:
    new_size = (int(old_size[1] * desired_ratio), old_size[1])

print(f"新目標尺寸: {new_size}, 原始尺寸: {old_size}")

delta_w = new_size[0] - old_size[0]
delta_h = new_size[1] - old_size[1]
padding = (delta_w // 2, delta_h // 2, delta_w - (delta_w // 2), delta_h - (delta_h // 2))

# 將轉為 RGB 的 NumPy 陣列換成 PIL Image 物件
pil_image = Image.fromarray(image_rgb)
cropped_image = ImageOps.expand(pil_image, padding)

# 縮放到模型指定的標準尺寸
resized_image = cropped_image.convert('RGB').resize(input_size, Image.BILINEAR)

# 轉回 NumPy 陣列，轉換為 float32 型態
image_for_prediction = np.asarray(resized_image).astype(np.float32)
# (H, W, C) -> (1, H, W, C)
image_for_prediction = np.expand_dims(image_for_prediction, 0)
# Normalizationt to [-1, 1] 
image_for_prediction = image_for_prediction / 127.5 - 1


# ==========================================
# 階段 3：執行模型推論 (Inference)
# ==========================================

# 模型預測
interpreter.set_tensor(input_details[0]['index'], image_for_prediction)
interpreter.invoke()

# 獲取模型輸出的原始預測圖
raw_prediction = interpreter.tensor(output_details[0]['index'])()

# ==========================================
# 階段 4：後處理 (Post-processing)
# ==========================================
width, height = cropped_image.size

# 回原圖尺寸，找出tf.argmax 找出每個像素機率最高的類別
seg_map = tf.argmax(tf.image.resize(raw_prediction, (height, width)), axis=3)
seg_map = tf.squeeze(seg_map).numpy().astype(np.int32)

# # ======== 合併標籤 ========
# merged_seg_map = seg_map.copy()
# # 【1】合併「牆壁/柱子/摩天大樓/塔/房子」=> 建築物
# building_ids = [1, 43, 49, 85, 26] 
# for b_id in building_ids:
#     merged_seg_map[merged_seg_map == b_id] = 2

# # 【2】合併所有「道路/人行道/地面」=> 地板
# floor_ids = [7, 12, 14]
# for f_id in floor_ids:
#     merged_seg_map[merged_seg_map == f_id] = 4
    
# # 【3】合併所有「樹木/植物」=> 植物
# plant_ids = [5, 18]
# for p_id in plant_ids:
#     merged_seg_map[merged_seg_map == p_id] = 18
    
# # 【4】合併所有「公車/卡車/廂型車/迷你機車/自行車」=> 汽車
# car_ids = [81, 84, 103, 117, 128]
# for c_id in car_ids:
#     merged_seg_map[merged_seg_map == c_id] = 21

# # ======== 填補孤島 ========
# smoothed_seg_map = fill_small_islands(merged_seg_map, min_size=2500)

# # ======== 天際線 ========
# master_horizon, ch_lines, vp_coord, guiding_lines = extract_multi_interface_horizon_and_vp(seg_map)

# # ======== 推薦 ========


# end_time = time.time()
# print(f"計算結束！耗時: {end_time - start_time:.2f} 秒")
  
# ==========================================
# 階段 5：載入 ADE20K 標籤與顏色對應表
# ==========================================
ade20k_labels_info = pd.read_csv('input\\objectInfo150.csv')
labels_list = list(ade20k_labels_info['Name'])
labels_list.insert(0, 'others')

# ==========================================
# 階段 6：結果視覺化呈現
# ==========================================
LABEL_NAMES = np.asarray(labels_list)
FULL_LABEL_MAP = np.arange(len(LABEL_NAMES)).reshape(len(LABEL_NAMES), 1)
FULL_COLOR_MAP = label_to_color_image(FULL_LABEL_MAP)

# 將 PIL Image 轉換為 NumPy 陣列
image_np = np.array(cropped_image)

mask_uint8 = seg_map.astype(np.uint8)

mask_data = show_mask(seg_map)
vis_segmentation_with_all_geometric(image_np, seg_map)
# vis_segmentation_with_horizon(image_np, smoothed_seg_map)