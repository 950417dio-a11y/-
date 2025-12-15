#!/usr/bin/env python3
import sys
import cv2
import numpy as np
from edge_impulse_linux.runner import ImpulseRunner

def main():
    # 檢查參數
    if len(sys.argv) != 3:
        print("Usage: python3 classify_od.py <model.eim> <image_path>")
        sys.exit(1)

    model_path = sys.argv[1]
    image_path = sys.argv[2]

    print(f"Model: {model_path}")
    print(f"Image: {image_path}")

    # 初始化模型
    runner = ImpulseRunner(model_path)
    try:
        model_info = runner.init()
        print(f"Labels: {model_info['model_parameters']['labels']}")

        width = model_info['model_parameters']['image_input_width']
        height = model_info['model_parameters']['image_input_height']

        # 讀取圖片
        img = cv2.imread(image_path)
        if img is None:
            print(f"無法讀取圖片: {image_path}")
            return

        # 轉成灰階並 resize
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
        img_resized = cv2.resize(img_gray, (width, height))

        # 轉成 float32 並 flatten
        img_float = img_resized.astype('float32')
        img_processed = img_float.flatten()

        # 推論
        result = runner.classify(img_processed)

        # 列印 bounding boxes
        if 'bounding_boxes' in result['result']:
            for i, box in enumerate(result['result']['bounding_boxes']):
                print(f"{i+1}: {box['label']} ({box['value']:.2f})")
        else:
            print("沒有偵測到物件")

    finally:
        runner.stop()

if __name__ == "__main__":
    main()

