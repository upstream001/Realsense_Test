#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pyrealsense2 as rs
import numpy as np
import cv2
import os
import sys
from pathlib import Path

"""
RealSense录制文件(.bag)播放和分析工具

该脚本提供以下功能：
1. 列出并选择output目录中的.bag录制文件
2. 播放选定的.bag文件，实时显示彩色图像和深度图像
3. 支持在播放过程中保存当前帧的多种格式数据
4. 提供深度数据的多种表示形式（原始深度、米级深度、可视化深度）
5. 支持保存RGB视频流

主要特性：
- 自动扫描并列出所有可用的.bag文件
- 交互式文件选择界面
- 实时播放录制的RGB和深度数据
- 支持帧数据保存功能，包括：
  * 彩色图像（PNG格式）
  * 原始16位深度数据（PNG格式）
  * 米级深度数据（PNG和NPY格式）
  * 可视化深度图（使用JET颜色映射）
- 支持录制RGB视频流（MP4格式）
- 深度数据对齐到彩色图像
- 只在第一次播放时保存内容
- 友好的用户界面和提示信息

使用方法：
1. 运行脚本后，程序会自动列出output目录中的所有.bag文件
2. 根据提示选择要播放的文件编号
3. 选择是否录制RGB视频流
4. 在播放窗口中：
   - 按 't' 键保存当前帧数据
   - 按 'q' 键或ESC键退出播放并返回文件选择界面
5. 保存的数据将存储在output/saved_frames目录中
6. 录制的视频将存储在output/saved_video目录中（MP4格式）

依赖项：
- pyrealsense2
- numpy
- opencv-python
- pathlib
"""

# ====== 参数 ======
VIEW_W, VIEW_H = 1280, 720         # 面板分辨率（letterbox 目标）
COLORMAP_MAX_MM = 1000
# ==================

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

def ask_video_recording():
    """询问用户是否需要录制RGB视频"""
    while True:
        choice = input("是否需要录制RGB视频流？(y/n): ").lower()
        if choice in ['y', 'yes', '是']:
            return True
        elif choice in ['n', 'no', '否']:
            return False
        else:
            print("请输入 y 或 n")

def ask_combined_video_recording():
    """询问用户是否需要录制合并后的视频（彩色和深度图拼接）"""
    while True:
        choice = input("是否需要录制合并后的视频（彩色和深度图拼接）？(y/n): ").lower()
        if choice in ['y', 'yes', '是']:
            return True
        elif choice in ['n', 'no', '否']:
            return False
        else:
            print("请输入 y 或 n")

def save_frames(color_frame, depth_frame, depth_scale, frame_count):
    """保存当前帧的RGB图像、可视化深度图和16位真实深度图"""
    # 创建保存目录
    save_dir = "output/saved_frames"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    # 保存RGB图像
    color_image = np.asanyarray(color_frame.get_data())
    color_filename = os.path.join(save_dir, f"frame_{frame_count:04d}_color.png")
    cv2.imwrite(color_filename, color_image)

    # 保存16位真实深度图
    depth_image = np.asanyarray(depth_frame.get_data())
    depth_filename = os.path.join(save_dir, f"frame_{frame_count:04d}_depth_raw.png")
    cv2.imwrite(depth_filename, depth_image)

    # 保存米级深度图（将深度值转换为米）
    depth_in_meters = depth_image * depth_scale
    # 保存为32位浮点数PNG以保持精度
    depth_meter_filename = os.path.join(save_dir, f"frame_{frame_count:04d}_depth_meters.png")
    # 使用OpenCV保存浮点数图像
    depth_in_meters_32f = depth_in_meters.astype(np.float32)
    cv2.imwrite(depth_meter_filename, depth_in_meters_32f)

    # 也可以保存为numpy文件以保持完整精度
    depth_meter_npy_filename = os.path.join(save_dir, f"frame_{frame_count:04d}_depth_meters.npy")
    np.save(depth_meter_npy_filename, depth_in_meters)

    # 保存可视化深度图
    depth_vis = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
    depth_vis_filename = os.path.join(save_dir, f"frame_{frame_count:04d}_depth_colormap.png")
    cv2.imwrite(depth_vis_filename, depth_vis)

    print(f"已保存第 {frame_count} 帧到 {save_dir} 目录")
    print(f"  - RGB图像: {color_filename}")
    print(f"  - 16位原始深度: {depth_filename}")
    print(f"  - 米级深度图(PNG): {depth_meter_filename}")
    print(f"  - 米级深度图(NPY): {depth_meter_npy_filename}")
    print(f"  - 可视化深度图: {depth_vis_filename}")

def letterbox(img, target_w, target_h):
    """将图像按等比例缩放到不超过 target 尺寸，并居中填充至精确 target 大小。"""
    h, w = img.shape[:2]
    scale = min(target_w / float(w), target_h / float(h))
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = resized
    return canvas

def play_bag_file(bag_file_path):
    """播放指定的bag文件，返回True表示用户选择退出程序，返回False表示用户选择切换文件"""
    # 创建pipeline
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device_from_file(str(bag_file_path), repeat_playback=True)
    
    # 标记pipeline是否已启动
    pipeline_started = False

    try:
        # 启动pipeline
        profile = pipeline.start(config)
        pipeline_started = True

        # 获取深度传感器的深度单位
        depth_sensor = profile.get_device().first_depth_sensor()
        depth_scale = depth_sensor.get_depth_scale()
        print(f"深度单位: {depth_scale}")

        # 创建对齐对象
        align_to = rs.stream.color
        align = rs.align(align_to)

        frame_count = 0
        
        # 标志：是否已完成第一次播放
        first_playback_finished = False

        # 询问是否录制视频
        record_rgb_video = ask_video_recording()
        record_combined_video = ask_combined_video_recording()
        video_writer = None
        combined_video_writer = None
        video_filename = None
        combined_video_filename = None

        # if record_rgb_video or record_combined_video:
        if record_combined_video:
            # 创建视频保存目录
            video_dir = "output/saved_video"
            if not os.path.exists(video_dir):
                os.makedirs(video_dir, exist_ok=True)

            # 设置视频编码器和文件名（使用MP4格式）
            timestamp = bag_file_path.stem
            if record_rgb_video:
                video_filename = os.path.join(video_dir, f"{timestamp}_rgb_video.mp4")
            if record_combined_video:
                combined_video_filename = os.path.join(video_dir, f"{timestamp}_combined_video.mp4")

        print("\n按 't' 键保存当前帧")
        print("按 'q' 键退出并选择其他视频文件")
        print("按 ESC 键退出程序")

        # 创建可调整大小的窗口
        cv2.namedWindow('D405 Color | Depth (filtered)', cv2.WINDOW_NORMAL)
        cv2.resizeWindow("D405 Color | Depth (filtered)", VIEW_W * 2, VIEW_H)
        try:
            while True:
                # 等待下一帧
                frames = pipeline.wait_for_frames()

                # 检查是否是第一次播放结束
                if not first_playback_finished and frames.frame_number < frame_count:
                    first_playback_finished = True
                    print("第一次播放完成，后续播放将不会保存任何内容")
                
                frame_count = frames.frame_number

                # 对齐深度帧到彩色帧
                aligned_frames = align.process(frames)

                # 获取对齐后的帧
                aligned_depth_frame = aligned_frames.get_depth_frame()
                color_frame = aligned_frames.get_color_frame()

                if not aligned_depth_frame or not color_frame:
                    continue

                # 转换为numpy数组
                depth_image = np.asanyarray(aligned_depth_frame.get_data())
                color_image = np.asanyarray(color_frame.get_data())

                # 初始化视频写入器（在获取到第一帧后）
                if (record_rgb_video and video_writer is None) or (record_combined_video and combined_video_writer is None):
                    height, width = color_image.shape[:2]
                    # 使用MP4编码器创建视频写入器
                    if record_rgb_video:
                        video_writer = cv2.VideoWriter(video_filename, cv2.VideoWriter_fourcc(*'mp4v'), 30, (width, height))
                        if not video_writer.isOpened():
                            print(f"无法创建视频文件: {video_filename}")
                            record_rgb_video = False
                            video_writer = None
                        else:
                            print(f"开始录制RGB视频到: {video_filename}")

                    # 初始化合并视频写入器
                    if record_combined_video:
                        combined_height, combined_width = VIEW_H, VIEW_W * 2  # 因为是横向拼接
                        combined_video_writer = cv2.VideoWriter(combined_video_filename, cv2.VideoWriter_fourcc(*'mp4v'), 30, (combined_width, combined_height))
                        if not combined_video_writer.isOpened():
                            print(f"无法创建合并视频文件: {combined_video_filename}")
                            record_combined_video = False
                            combined_video_writer = None
                        else:
                            print(f"开始录制合并视频到: {combined_video_filename}")

                # 写入视频帧（仅在第一次播放时）
                if not first_playback_finished and record_rgb_video and video_writer is not None:
                    video_writer.write(color_image)

                # 应用深度过滤（可选）
                # 这里可以根据需要添加深度过滤逻辑

                # 创建可视化深度图
                depth_m = depth_image * depth_scale
                depth_u8 = np.clip(depth_m / (COLORMAP_MAX_MM / 1000.0), 0.0, 1.0)
                depth_u8 = (depth_u8 * 255).astype(np.uint8)
                depth_colormap = cv2.applyColorMap(depth_u8, cv2.COLORMAP_JET)

                # 左右两侧统一 letterbox(1280x720)
                color_panel = letterbox(color_image, VIEW_W, VIEW_H)
                depth_panel = letterbox(depth_colormap, VIEW_W, VIEW_H)

                # 水平拼接图像
                images = np.hstack((color_panel, depth_panel))

                # 写入合并视频帧（仅在第一次播放时）
                if not first_playback_finished and record_combined_video and combined_video_writer is not None:
                    combined_video_writer.write(images)

                # 显示图像
                cv2.imshow('D405 Color | Depth (filtered)', images)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('t') and not first_playback_finished:
                    save_frames(color_frame, aligned_depth_frame, depth_scale, frame_count)
                elif key == ord('q'):  # 'q' 键退出并选择其他文件
                    cv2.destroyAllWindows()
                    if pipeline_started:
                        try:
                            pipeline.stop()
                            pipeline_started = False
                        except Exception as e:
                            print(f"停止pipeline时出错: {e}")
                    # 释放视频写入器
                    if video_writer is not None:
                        video_writer.release()
                        print(f"RGB视频已保存到: {video_filename}")
                    if combined_video_writer is not None:
                        combined_video_writer.release()
                        print(f"合并视频已保存到: {combined_video_filename}")
                    return False  # 返回False表示用户想要选择其他文件
                elif key == 27:  # ESC 键退出程序
                    break

        finally:
            # 释放视频写入器
            if video_writer is not None:
                video_writer.release()
                print(f"RGB视频已保存到: {video_filename}")
            if combined_video_writer is not None:
                combined_video_writer.release()
                print(f"合并视频已保存到: {combined_video_filename}")
            if pipeline_started:
                try:
                    pipeline.stop()
                    pipeline_started = False
                except Exception as e:
                    print(f"停止pipeline时出错: {e}")
            cv2.destroyAllWindows()

    except Exception as e:
        print(f"播放文件时出错: {e}")
        if pipeline_started:
            try:
                pipeline.stop()
                pipeline_started = False
            except Exception as e:
                print(f"停止pipeline时出错: {e}")
        cv2.destroyAllWindows()
        return True

def main():
    """主函数"""
    print("RealSense Bag 文件播放器")
    print("=" * 30)

    while True:
        # 列出所有bag文件
        bag_files = list_bag_files()
        if not bag_files:
            print("没有找到可播放的文件")
            return

        # 选择要播放的文件
        selected_file = select_bag_file(bag_files)
        if selected_file is None:
            print("退出程序")
            break

        print(f"正在播放: {selected_file}")
        should_exit = play_bag_file(selected_file)
        
        # 如果用户选择退出程序，则跳出循环
        if should_exit:
            break

    print("程序已退出")

if __name__ == "__main__":
    main()