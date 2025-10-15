
import pyrealsense2 as rs
import numpy as np
import cv2
import os
import datetime

# -*- coding: utf-8 -*-
"""
D405 相机录制与可视化（左右对称：均用 1280x720 letterbox）

改动要点：
1) 左右两侧（RGB 与深度）都使用相同的 letterbox(1280x720) 等比例缩放与居中填充；
2) 取消任何额外的 70% 缩放，保证左右对称；
3) 使用 align(rs.stream.color) 让深度对齐到彩色；
4) 保留滤波链、录制开关、可拉伸窗口。
"""

# ====== 参数 ======
SRC_W, SRC_H, FPS = 1280, 720, 30  # 采集分辨率
VIEW_W, VIEW_H = 1280, 720         # 面板分辨率（letterbox 目标）
MIN_Z_MM, MAX_Z_MM = 100, 1000
ALPHA_SPATIAL = 0.25
DELTA_SPATIAL = 20
HOLES_FILL = 1
ALPHA_TEMP = 0.20
DELTA_TEMP = 20
COLORMAP_MAX_MM = 1000
# 可配置
ROTATE_CW = False  # 顺时针90°
ROTATE_CCW = True
# ==================


def initialize_pipeline(record_mode=False):
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, SRC_W, SRC_H, rs.format.z16, FPS)
    config.enable_stream(rs.stream.color, SRC_W, SRC_H, rs.format.bgr8, FPS)

    if record_mode:
        os.makedirs("output", exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        bag_filename = os.path.join("output", f"recording_{ts}.bag")
        config.enable_record_to_file(bag_filename)
        print(f"recording: {bag_filename}")

    profile = pipeline.start(config)
    try:
        depth_sensor = profile.get_device().first_depth_sensor()
        color_sensor = profile.get_device().first_color_sensor()
        color_sensor.set_option(rs.option.enable_auto_exposure, 1)
        color_sensor.set_option(rs.option.enable_auto_white_balance, 1)
        if depth_sensor.supports(rs.option.visual_preset):
            depth_sensor.set_option(rs.option.visual_preset, 1)  # Default
    except Exception:
        pass
    return pipeline, profile


def initialize_filters():
    align = rs.align(rs.stream.color)  # 深度对齐到彩色
    dec = rs.decimation_filter()
    dec.set_option(rs.option.filter_magnitude, 1)  # 不降采样

    to_disp = rs.disparity_transform(True)

    spat = rs.spatial_filter()
    spat.set_option(rs.option.filter_smooth_alpha, ALPHA_SPATIAL)
    spat.set_option(rs.option.filter_smooth_delta, DELTA_SPATIAL)
    spat.set_option(rs.option.holes_fill, HOLES_FILL)

    temp = rs.temporal_filter()
    try:
        temp.set_option(rs.option.filter_smooth_alpha, ALPHA_TEMP)
        temp.set_option(rs.option.filter_smooth_delta, DELTA_TEMP)
        temp.set_option(rs.option.holes_fill, 1)
    except Exception:
        pass

    from_disp = rs.disparity_transform(False)
    thres = rs.threshold_filter(MIN_Z_MM / 1000.0, MAX_Z_MM / 1000.0)

    return align, dec, to_disp, spat, temp, from_disp, thres


def letterbox(img, target_w, target_h, rotate_90=True, rotate_90_cw=False):
    h, w = img.shape[:2]

    # 计算缩放比例
    scale = min(target_w / float(w), target_h / float(h))
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 创建画布并居中放置图像
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas


def main():
    pipeline, profile = initialize_pipeline()
    align, dec, to_disp, spat, temp, from_disp, thres = initialize_filters()

    cv2.namedWindow("D405 Color | Depth (filtered)", cv2.WINDOW_NORMAL)
    # 设置窗口大小，保持正确的宽高比，避免图像被拉伸
    cv2.resizeWindow("D405 Color | Depth (filtered)", VIEW_W*2, VIEW_H)
    rec = False
    print("t:开始录制  f:停止  q:退出")
    while True:
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)

        depth = frames.get_depth_frame()
        color = frames.get_color_frame()
        if not depth or not color:
            continue

        # --- 滤波链 ---
        depth_f = dec.process(depth)
        depth_f = to_disp.process(depth_f)
        depth_f = spat.process(depth_f)
        depth_f = temp.process(depth_f)
        depth_f = from_disp.process(depth_f)
        depth_f = thres.process(depth_f)

        # numpy 转换
        depth_np = np.asanyarray(depth_f.as_depth_frame().get_data())
        color_np = np.asanyarray(color.get_data())  # BGR



        # 深度可视化
        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        depth_m = depth_np * depth_scale
        depth_u8 = np.clip(depth_m / (COLORMAP_MAX_MM / 1000.0), 0.0, 1.0)
        depth_u8 = (depth_u8 * 255).astype(np.uint8)
        depth_vis = cv2.applyColorMap(depth_u8, cv2.COLORMAP_JET)



        if ROTATE_CW:
            color_np = cv2.rotate(color_np, cv2.ROTATE_90_CLOCKWISE)
            depth_vis = cv2.rotate(depth_vis, cv2.ROTATE_90_CLOCKWISE)
        elif ROTATE_CCW:
            color_np = cv2.rotate(color_np, cv2.ROTATE_90_COUNTERCLOCKWISE)
            depth_vis = cv2.rotate(depth_vis, cv2.ROTATE_90_COUNTERCLOCKWISE)

        # 左右两侧统一 letterbox(1280x720)
        color_panel = letterbox(color_np, VIEW_W, VIEW_H)
        depth_panel = letterbox(depth_vis, VIEW_W, VIEW_H)



        # 拼接显示
        show = np.hstack((color_panel, depth_panel))
        cv2.imshow("D405 Color | Depth (filtered)", show)
        k = cv2.waitKey(1) & 0xFF

        if k == ord('t') and not rec:
            pipeline.stop()
            pipeline, profile = initialize_pipeline(record_mode=True)
            align, dec, to_disp, spat, temp, from_disp, thres = initialize_filters()
            rec = True
            print("开始录制...")

        elif k == ord('f') and rec:
            pipeline.stop()
            pipeline, profile = initialize_pipeline(record_mode=False)
            align, dec, to_disp, spat, temp, from_disp, thres = initialize_filters()
            rec = False
            print("停止录制。")

        elif k == ord('q'):
            break

    pipeline.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
