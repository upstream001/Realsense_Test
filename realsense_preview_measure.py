#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RealSense D405 equivalent of the Orbbec script:
- Opens Depth + Color (since D405 has RGB) at 1280x720@30
- Enables auto exposure on Stereo Module
- Live preview: RGB (color) + colorized depth side-by-side
- 'p' to pause and click two points to measure 3D distance using depth intrinsics
- Console controls:
    p: pause/unpause, q: quit
"""
"""
5. 距离计算
当选择两个点后，系统会分别获取这两个点的3D坐标
使用欧氏距离公式计算两点之间的距离：distance = ||p1 - p2||
结果以厘米为单位显示在图像上
"""

import threading
import numpy as np
import cv2
import sys
import time
import argparse
from pathlib import Path
import os
import pyrealsense2 as rs

# ====== 相机参数配置 ======
COLOR_W, COLOR_H, FPS = 1280, 720, 30      # 彩色流分辨率与帧率
DEPTH_W, DEPTH_H = 1280, 720               # 深度流分辨率
# ==========================

# ====== 深度处理参数配置 ======
MIN_Z_MM, MAX_Z_MM = 100, 1000
ALPHA_SPATIAL = 0.25
DELTA_SPATIAL = 20
HOLES_FILL = 1
ALPHA_TEMP = 0.20
DELTA_TEMP = 20
COLORMAP_MAX_MM = 1000
# =============================


def list_bag_files():
    """列出output文件夹中的所有bag文件"""
    output_dir = "output"
    if not os.path.exists(output_dir):
        print(f"目录 {output_dir} 不存在")
        return []

    bag_files = list(Path(output_dir).glob("*.bag"))
    if not bag_files:
        print(f"{output_dir} 目录中没有找到 .bag 文件")
        return []

    print("可用的 .bag 文件:")
    for i, file in enumerate(bag_files):
        print(f"{i+1}. {file.name}")
    return bag_files


def select_bag_file(bag_files):
    """选择要播放的bag文件"""
    if len(bag_files) == 1:
        print(f"找到一个文件: {bag_files[0].name}")
        return bag_files[0]

    while True:
        try:
            choice = input("请选择要播放的文件编号 (或输入 'q' 退出): ")
            if choice.lower() == 'q':
                return None
            choice = int(choice) - 1
            if 0 <= choice < len(bag_files):
                return bag_files[choice]
            else:
                print("无效的选择，请重新输入")
        except ValueError:
            print("请输入有效的数字")


class RealSenseD405:
    def __init__(self,
                 fps: int = FPS,
                 color_w: int = COLOR_W,
                 color_h: int = COLOR_H,
                 depth_w: int = DEPTH_W,
                 depth_h: int = DEPTH_H,
                 bag_file: str = None):
        # file & stream config
        self.fps = fps
        self.color_w, self.color_h = color_w, color_h
        self.depth_w, self.depth_h = depth_w, depth_h
        self.bag_file = bag_file

        # rs objects
        self.pipeline = None
        self.config = None
        self.align_to_depth = None  # keep available if you later add color
        self.depth_scale = None
        self.depth_intrinsics = None

        # state
        self.frame_lock = threading.Lock()
        self.latest_frames = None
        self.close_flag = False

        # backgroud thread
        self.thread = None

        self._init_camera()
        self._init_filters()

    # ---------------- Camera Init ----------------
    def _init_camera(self):
        self.pipeline = rs.pipeline()
        self.config = rs.config()

        if self.bag_file:
            # 从bag文件读取
            self.config.enable_device_from_file(str(self.bag_file), repeat_playback=True)
        else:
            # 从相机实时读取
            self.config.enable_stream(rs.stream.color, self.color_w, self.color_h, rs.format.bgr8, self.fps)
            self.config.enable_stream(rs.stream.depth, self.depth_w, self.depth_h, rs.format.z16, self.fps)

        # Resolve pipeline to get active profile and sensors
        profile = self.pipeline.start(self.config)

        # Get depth sensor (for scale)
        try:
            depth_sensor = profile.get_device().first_depth_sensor()
            if depth_sensor is None:
                raise RuntimeError("No depth sensor found on the device.")

            # depth scale (meters per unit)
            self.depth_scale = depth_sensor.get_depth_scale()
        except Exception as e:
            print(f"[ERROR] Failed to get depth sensor: {e}")
            raise

        # Enable auto-exposure for color sensor (only for live camera)
        if not self.bag_file:
            try:
                # Get all sensors and look for one that supports auto exposure
                device = profile.get_device()
                for sensor in device.sensors:
                    if sensor.supports(rs.option.enable_auto_exposure):
                        sensor.set_option(rs.option.enable_auto_exposure, 1)
                        print("[INFO] Enabled auto exposure on sensor.")
                        break
                else:
                    print("[WARN] No sensor found that supports auto exposure.")
            except Exception as e:
                print(f"[WARN] Could not enable auto exposure: {e}")

        # Intrinsics from the active depth stream
        try:
            depth_stream = profile.get_stream(rs.stream.depth).as_video_stream_profile()
            intr = depth_stream.get_intrinsics()
            self.depth_intrinsics = intr  # fields: width, height, ppx, ppy, fx, fy, model, coeffs
            print(f"[INFO] Depth Intrinsics: fx={intr.fx:.2f}, fy={intr.fy:.2f}, cx={intr.ppx:.2f}, cy={intr.ppy:.2f}")
        except Exception as e:
            print(f"[ERROR] Failed to get depth intrinsics: {e}")
            raise

    # ---------------- Filter Init ----------------
    def _init_filters(self):
        """Initialize the filter chain to match record_enhanced_v2.py"""
        self.align = rs.align(rs.stream.color)  # Align depth to color

        self.dec = rs.decimation_filter()
        self.dec.set_option(rs.option.filter_magnitude, 1)  # No subsampling

        self.to_disp = rs.disparity_transform(True)

        self.spat = rs.spatial_filter()
        self.spat.set_option(rs.option.filter_smooth_alpha, ALPHA_SPATIAL)
        self.spat.set_option(rs.option.filter_smooth_delta, DELTA_SPATIAL)
        self.spat.set_option(rs.option.holes_fill, HOLES_FILL)

        self.temp = rs.temporal_filter()
        try:
            self.temp.set_option(rs.option.filter_smooth_alpha, ALPHA_TEMP)
            self.temp.set_option(rs.option.filter_smooth_delta, DELTA_TEMP)
            self.temp.set_option(rs.option.holes_fill, 1)
        except Exception:
            pass

        self.from_disp = rs.disparity_transform(False)
        self.thres = rs.threshold_filter(MIN_Z_MM / 1000.0, MAX_Z_MM / 1000.0)

    # ---------------- Filter Processing ----------------
    def _process_depth_frame(self, depth_frame):
        """Apply the same filter chain as in record_enhanced_v2.py"""
        depth_f = self.dec.process(depth_frame)
        depth_f = self.to_disp.process(depth_f)
        depth_f = self.spat.process(depth_f)
        depth_f = self.temp.process(depth_f)
        depth_f = self.from_disp.process(depth_f)
        depth_f = self.thres.process(depth_f)
        return depth_f

    # ---------------- Threads ----------------
    def _camera_loop(self):
        colorizer = rs.colorizer()  # colorize depth for display
        colorizer.set_option(rs.option.color_scheme, 2)  # 0..9, 2 = Jet-like map

        while not self.close_flag:
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms=500)
            except Exception:
                continue

            if not frames:
                continue

            # Apply alignment to frames
            aligned_frames = self.align.process(frames)
            
            depth = aligned_frames.get_depth_frame()
            color = aligned_frames.get_color_frame()  # Changed from IR to Color

            with self.frame_lock:
                self.latest_frames = (color, depth)  # Changed order to match new naming

        # Cleanup (if loop exits)
        print("[INFO] Camera loop terminated.")

    def start_camera_thread(self):
        self.thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.thread.start()

    # ---------------- Preview & Measuring ----------------
    def _pixel_to_3d(self, x, y, depth_raw_units):
        """Convert pixel (x,y) with depth units to 3D (meters) using depth intrinsics."""
        if self.depth_intrinsics is None:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # Convert raw unit to meters using depth_scale
        z_m = float(depth_raw_units) * float(self.depth_scale)

        fx, fy = self.depth_intrinsics.fx, self.depth_intrinsics.fy
        cx, cy = self.depth_intrinsics.ppx, self.depth_intrinsics.ppy
        X = (x - cx) * z_m / fx
        Y = (y - cy) * z_m / fy
        Z = z_m
        return np.array([X, Y, Z], dtype=np.float32)

    def preview_thread(self):
        paused = False
        clicked_points = []   # [(x, y, depth_units), ...]
        measured_pairs = []   # [([p1, p2], dist_m), ...]

        color_vis = None
        depth_vis = None
        depth_raw = None

        def mouse_cb(event, x, y, flags, param):
            nonlocal color_vis, depth_raw, display, clicked_points, measured_pairs
            if paused and event == cv2.EVENT_LBUTTONDOWN and (depth_raw is not None):
                h_disp, w_disp, _ = display.shape
                half_w = w_disp // 2

                # Map click to original coords depending on left(Color) or right(Depth) panel
                if x < half_w:
                    # Color panel (assume same resolution as depth in this script)
                    x_ori = int(x * self.color_w / half_w)
                    y_ori = int(y * self.color_h / h_disp)
                else:
                    # Depth panel
                    x_ori = int((x - half_w) * self.depth_w / half_w)
                    y_ori = int(y * self.depth_h / h_disp)

                x_ori = np.clip(x_ori, 0, self.depth_w - 1)
                y_ori = np.clip(y_ori, 0, self.depth_h - 1)

                d_units = int(depth_raw[y_ori, x_ori])
                if d_units == 0:
                    print("[INFO] Click at ({}, {}) depth_raw=invalid".format(x_ori, y_ori))
                else:
                    print(f"[INFO] Click at ({x_ori}, {y_ori}) depth_raw={d_units} units, {d_units * self.depth_scale * 100:.1f}cm")

                clicked_points.append((x_ori, y_ori, d_units))

                if len(clicked_points) == 2:
                    (x1, y1, d1), (x2, y2, d2) = clicked_points
                    # 检查点是否有效
                    if d1 == 0 or d2 == 0:
                        print("[INFO] 无效点选取，无法计算距离")
                        clicked_points.clear()
                    else:
                        p1 = self._pixel_to_3d(x1, y1, d1)
                        p2 = self._pixel_to_3d(x2, y2, d2)
                        dist = float(np.linalg.norm(p1 - p2))
                        print(f"[INFO] 3D distance: {dist * 100:.1f}cm")
                        measured_pairs.append((clicked_points.copy(), dist))
                        clicked_points.clear()

        cv2.namedWindow("D405 Color | Depth (filtered)", cv2.WINDOW_NORMAL)
        # 设置窗口大小，保持正确的宽高比，避免图像被拉伸
        cv2.resizeWindow("D405 Color | Depth (filtered)", 1280*2, 720)
        cv2.setMouseCallback("D405 Color | Depth (filtered)", mouse_cb)

        while not self.close_flag:
            if not paused:
                with self.frame_lock:
                    frames = self.latest_frames

                if frames is not None:
                    color, depth = frames  # Changed from ir, depth to color, depth

                    if color is not None:
                        color_img = np.asanyarray(color.get_data())  # (H,W,3), BGR
                        # upscale to 3 channels for display
                        color_vis = color_img

                    if depth is not None:
                        # Apply filters to depth frame
                        filtered_depth = self._process_depth_frame(depth)
                        depth_raw = np.asanyarray(filtered_depth.as_depth_frame().get_data())  # (H,W), uint16
                        # normalize for visualization
                        depth_norm = cv2.normalize(depth_raw, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                        depth_vis = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)

            # Render side-by-side if both available
            if (color_vis is not None) and (depth_vis is not None):
                combined = cv2.hconcat([color_vis, depth_vis])
                display = cv2.resize(combined, (combined.shape[1] // 2, combined.shape[0] // 2))

                # draw measured lines on display
                left_w = display.shape[1] // 2
                scale_x_color = left_w / float(self.color_w)
                scale_y = display.shape[0] / float(self.color_h)  # same H for depth in this script

                for points, dist_m in measured_pairs:
                    (x1, y1, d1), (x2, y2, d2) = points
                    x1_disp = int(x1 * scale_x_color)
                    y1_disp = int(y1 * scale_y)
                    x2_disp = int(x2 * scale_x_color)
                    y2_disp = int(y2 * scale_y)

                    # on Color (left)
                    cv2.circle(display, (x1_disp, y1_disp), 5, (0, 255, 0), -1)
                    cv2.circle(display, (x2_disp, y2_disp), 5, (0, 255, 0), -1)
                    cv2.line(display, (x1_disp, y1_disp), (x2_disp, y2_disp), (0, 255, 255), 2)
                    # 检查点是否有效
                    if d1 == 0 or d2 == 0:
                        cv2.putText(display, "invalid",
                                    (min(x1_disp, x2_disp) + 10, min(y1_disp, y2_disp) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    else:
                        cv2.putText(display, f"{dist_m*100:.1f}cm",
                                    (min(x1_disp, x2_disp) + 10, min(y1_disp, y2_disp) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                    # on Depth (right)
                    cv2.circle(display, (x1_disp + left_w, y1_disp), 5, (0, 255, 0), -1)
                    cv2.circle(display, (x2_disp + left_w, y2_disp), 5, (0, 255, 0), -1)
                    cv2.line(display, (x1_disp + left_w, y1_disp), (x2_disp + left_w, y2_disp), (0, 255, 255), 2)
                    # 检查点是否有效
                    if d1 == 0 or d2 == 0:
                        cv2.putText(display, "invalid",
                                    (min(x1_disp, x2_disp) + left_w + 10, min(y1_disp, y2_disp) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    else:
                        cv2.putText(display, f"{dist_m*100:.1f}cm",
                                    (min(x1_disp, x2_disp) + left_w + 10, min(y1_disp, y2_disp) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                cv2.imshow("D405 Color | Depth (filtered)", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('p'):
                paused = not paused
                print("[INFO] {}".format("暂停：可在两侧图上点两点测距" if paused else "恢复动态显示"))
                if not paused:
                    clicked_points.clear()
                    measured_pairs.clear()
            elif key == ord('q'):
                self.close_flag = True
                break

        cv2.destroyAllWindows()

    # ---------------- Shutdown ----------------
    def close(self):
        self.close_flag = True
        time.sleep(0.1)
        try:
            if self.thread and self.thread.is_alive():
                self.thread.join(timeout=1.0)
        except Exception:
            pass
        try:
            self.pipeline.stop()
        except Exception:
            pass
        print("[INFO] Camera closed.")

    # ---------------- Console input loop ----------------
    def listen_for_input(self):
        while not self.close_flag:
            try:
                user_input = input("请输入命令（p:暂停/恢复, q:退出程序）：").strip().lower()
            except EOFError:
                break
            if user_input == 'p':
                # We can't directly control the preview thread, so we'll just inform the user
                print("[INFO] 暂停/恢复命令已发送到预览窗口，请在预览窗口按'p'键进行暂停/恢复操作")
            elif user_input == 'q':
                self.close()
                break
            else:
                print("[INFO] 无效命令，请重新输入。")


def main():
    parser = argparse.ArgumentParser(description="RealSense D405 测量工具")
    parser.add_argument("--bag", type=str, help="要播放的bag文件路径")
    args = parser.parse_args()
    
    # 如果没有指定bag文件，检查output目录中的文件
    bag_file = args.bag
    if not bag_file:
        bag_files = list_bag_files()
        if bag_files:
            print("检测到以下bag文件:")
            bag_file = select_bag_file(bag_files)
    
    try:
        cam = RealSenseD405(fps=30, color_w=1280, color_h=720, depth_w=1280, depth_h=720, bag_file=bag_file)
        cam.start_camera_thread()

        # preview thread
        t_preview = threading.Thread(target=cam.preview_thread, daemon=True)
        t_preview.start()

        # input thread
        t_input = threading.Thread(target=cam.listen_for_input, daemon=True)
        t_input.start()

        # keep main thread alive until input thread exits
        while t_input.is_alive():
            t_input.join(timeout=0.2)

    except Exception as e:
        print(f"[ERROR] 程序运行时出错: {e}")
    finally:
        try:
            cam.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()