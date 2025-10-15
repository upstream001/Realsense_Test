#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pyrealsense2 as rs
import numpy as np
import cv2
import os
import sys
from pathlib import Path

"""
RealSense录制文件(.bag)批量处理工具

该脚本提供以下功能：
1. 自动查找output目录中的所有.bag录制文件
2. 用户可以选择要处理的文件（支持多选）
3. 批量处理选定的.bag文件，生成合并视频（彩色图像和深度图像拼接）
4. 不再单独录制RGB视频流
5. 输出视频为MP4格式，使用mp4v编码器

主要特性：
- 可选择要处理的.bag文件
- 生成合并视频（彩色图像和深度图像水平拼接）
- 不再询问是否录制RGB视频流
- 保留深度数据对齐到彩色图像的功能
- 视频保存在output/saved_video目录下

使用方法：
1. 确保output目录中有需要处理的.bag文件
2. 运行脚本，程序会列出所有.bag文件
3. 输入要处理的文件编号（支持多个，用空格分隔）或者'all'处理所有文件
4. 生成的合并视频将保存在output/saved_video目录中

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

    print("找到以下 .bag 文件:")
    for i, file in enumerate(bag_files):
        print(f"{i+1}. {file.name}")
    return bag_files

def select_bag_files(bag_files):
    """选择要处理的bag文件"""
    if not bag_files:
        return []
    
    print("\n请选择要处理的文件:")
    print("- 输入文件编号（如: 1 3 5），多个文件用空格分隔")
    print("- 或输入 'all' 处理所有文件")
    print("- 或输入 'q' 退出程序")
    
    while True:
        try:
            choice = input("请输入选择: ").strip()
            if choice.lower() == 'q':
                return None
            elif choice.lower() == 'all':
                return bag_files
            else:
                indices = [int(x.strip()) - 1 for x in choice.split()]
                if all(0 <= i < len(bag_files) for i in indices):
                    # 去重并保持顺序
                    seen = set()
                    selected = []
                    for i in indices:
                        if i not in seen:
                            selected.append(bag_files[i])
                            seen.add(i)
                    return selected
                else:
                    print("输入包含无效的文件编号，请重新输入")
        except ValueError:
            print("输入格式不正确，请重新输入")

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

def process_bag_file(bag_file_path):
    """处理单个bag文件，生成合并视频"""
    print(f"正在处理文件: {bag_file_path.name}")
    
    # 创建pipeline
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device_from_file(str(bag_file_path), repeat_playback=False)
    
    # 标记pipeline是否已启动
    pipeline_started = False
    
    # 视频写入器
    combined_video_writer = None
    combined_video_filename = None
    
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
        
        # 创建视频保存目录
        video_dir = "output/batch_saved_video"
        if not os.path.exists(video_dir):
            os.makedirs(video_dir, exist_ok=True)
            
        # 设置合并视频文件名
        timestamp = bag_file_path.stem
        combined_video_filename = os.path.join(video_dir, f"{timestamp}_combined_video.mp4")
        
        # 标记是否已经初始化了视频写入器
        writer_initialized = False
        
        print(f"开始生成合并视频: {combined_video_filename}")

        try:
            while True:
                # 等待下一帧
                frames = pipeline.wait_for_frames()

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
                if not writer_initialized:
                    combined_height, combined_width = VIEW_H, VIEW_W * 2  # 因为是横向拼接
                    combined_video_writer = cv2.VideoWriter(combined_video_filename, cv2.VideoWriter_fourcc(*'mp4v'), 30, (combined_width, combined_height))
                    if not combined_video_writer.isOpened():
                        print(f"无法创建合并视频文件: {combined_video_filename}")
                        return False
                    writer_initialized = True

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

                # 写入合并视频帧
                combined_video_writer.write(images)

        except RuntimeError as e:
            # 这通常意味着文件播放完毕
            if "frame didn't arrive within 5000" in str(e):
                print(f"文件 {bag_file_path.name} 处理完成")
            else:
                raise e
                
    except Exception as e:
        print(f"处理文件 {bag_file_path.name} 时出错: {e}")
        return False
    finally:
        # 释放资源
        if combined_video_writer is not None:
            combined_video_writer.release()
            print(f"合并视频已保存到: {combined_video_filename}")
        if pipeline_started:
            try:
                pipeline.stop()
            except Exception as e:
                print(f"停止pipeline时出错: {e}")

    return True

def main():
    """主函数"""
    print("RealSense Bag 文件批量处理器")
    print("=" * 30)

    # 列出所有bag文件
    bag_files = list_bag_files()
    if not bag_files:
        print("没有找到可处理的文件")
        return

    # 选择要处理的文件
    selected_files = select_bag_files(bag_files)
    if selected_files is None:
        print("退出程序")
        return
    elif not selected_files:
        print("未选择任何文件")
        return

    print(f"\n将处理以下 {len(selected_files)} 个文件:")
    for i, file in enumerate(selected_files, 1):
        print(f"{i}. {file.name}")

    # 确认处理
    confirm = input("\n确认处理以上文件吗? (y/n): ").strip().lower()
    if confirm not in ['y', 'yes', '是']:
        print("取消处理")
        return

    # 统计成功和失败的文件数量
    success_count = 0
    failure_count = 0
    
    # 依次处理每个文件
    for bag_file in selected_files:
        try:
            if process_bag_file(bag_file):
                success_count += 1
            else:
                failure_count += 1
        except Exception as e:
            print(f"处理文件 {bag_file.name} 时发生未预期的错误: {e}")
            failure_count += 1
            
        print("-" * 50)
    
    # 输出处理结果
    print(f"批量处理完成!")
    print(f"成功处理: {success_count} 个文件")
    print(f"处理失败: {failure_count} 个文件")
    print(f"总计处理: {len(selected_files)} 个文件")

if __name__ == "__main__":
    main()