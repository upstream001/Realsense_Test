# RealSense D405 相机工具套件

这个项目包含了一系列用于 Intel RealSense D405 深度相机的工具，可以录制、播放、分析和处理深度和彩色图像数据。

## 功能概述

该工具套件提供了以下主要功能：

1. **实时预览和录制**：实时显示彩色图像和深度图像，并支持录制为 .bag 格式文件
2. **数据播放和分析**：播放录制的 .bag 文件并进行深度数据分析
3. **点深度测量**：测量图像中特定点的深度值
4. **区域深度分析**：分析图像中选定区域的深度统计信息
5. **线深度追踪**：追踪图像中特定横线上的深度值变化
6. **物体深度追踪**：追踪视频中移动物体的深度变化
7. **两点间距离测量**：计算图像中两点之间的实际距离
8. **批量处理**：批量处理多个 .bag 文件并生成视频

## 文件说明

### 1. 实时录制工具
- [record_enhanced_v2.py](file:///E:/Recent%20Works/D405/record_enhanced_v2.py) - 实时预览和录制工具，支持深度数据滤波和对齐

### 2. 数据播放和分析工具
- [rosbag_play.py](file:///E:/Recent%20Works/D405/rosbag_play.py) - 播放 .bag 文件，支持保存帧数据和录制视频
- [rosbag_batch_process.py](file:///E:/Recent%20Works/D405/rosbag_batch_process.py) - 批量处理多个 .bag 文件并生成视频

### 3. 深度测量工具
- [depth_visual_point.py](file:///E:/Recent%20Works/D405/depth_visual_point.py) - 实时测量图像中点的深度值
- [depth_visual_point_from_pic.py](file:///E:/Recent%20Works/D405/depth_visual_point_from_pic.py) - 从已保存的图像中测量点的深度值
- [depth_visual_roi.py](file:///E:/Recent%20Works/D405/depth_visual_roi.py) - 分析图像中选定区域的深度统计信息
- [realsense_preview_measure.py](file:///E:/Recent%20Works/D405/realsense_preview_measure.py) - 实时预览并测量两点间距离

### 4. 深度追踪工具
- [depth_line_tracking.py](file:///E:/Recent%20Works/D405/depth_line_tracking.py) - 追踪图像中特定横线上的深度值变化
- [object_depth_tracker.py](file:///E:/Recent%20Works/D405/object_depth_tracker.py) - 追踪视频中移动物体的深度变化

## 安装依赖

```bash
pip install pyrealsense2 numpy opencv-python
```

## 使用方法

### 1. 实时录制
```bash
python record_enhanced_v2.py
```
- 按 `t` 开始录制
- 按 `f` 停止录制
- 按 `q` 退出程序

### 2. 播放和分析录制文件
```bash
python rosbag_play.py
```
- 选择要播放的 .bag 文件
- 按 `t` 保存当前帧数据
- 按 `q` 退出并选择其他文件
- 按 `ESC` 退出程序

### 3. 批量处理录制文件
```bash
python rosbag_batch_process.py
```
- 选择要处理的一个或多个 .bag 文件
- 程序将自动生成合并视频（彩色图像和深度图像拼接）

### 4. 点深度测量
```bash
# 实时测量
python depth_visual_point.py

# 从图片测量
python depth_visual_point_from_pic.py
```
- 按 `s` 进入选择模式
- 在图像上点击选择要测量的点
- 按 `q` 退出程序

### 5. 区域深度分析
```bash
python depth_visual_roi.py
```
- 按 `s` 进入选择模式
- 拖拽选择要分析的区域
- 按 `q` 退出程序

### 6. 线深度追踪
```bash
python depth_line_tracking.py
```
- 选择要播放的 .bag 文件
- 按 `s` 进入选择模式
- 点击选择要追踪的横线位置
- 程序将显示该横线上所有点的深度变化图表

### 7. 物体深度追踪
```bash
python object_depth_tracker.py
```
- 选择要播放的 .bag 文件
- 按 `s` 进入选择模式
- 拖拽框选要追踪的物体
- 程序将追踪物体并显示深度变化

### 8. 两点间距离测量
```bash
python realsense_preview_measure.py
```
- 播放 .bag 文件或实时预览
- 按 `p` 暂停播放
- 点击选择两点
- 程序将显示两点间的实际距离

## 输出文件

所有工具生成的文件都保存在以下目录中：
- `output/` - 录制的 .bag 文件
- `output/saved_frames/` - 保存的图像帧数据
- `output/saved_video/` - 录制的视频文件
- `output/line_tracking_data/` - 线深度追踪数据
- `output/object_tracking_data/` - 物体深度追踪数据
- `output/batch_saved_video/` - 批量处理生成的视频

## 注意事项

1. 确保已正确安装 Intel RealSense SDK 和相关依赖
2. 运行前请连接 RealSense D405 相机
3. 部分功能需要支持相应功能的 OpenCV 版本（如物体追踪需要 OpenCV 3.4+）
4. 处理大量数据时请注意磁盘空间

## 许可证

本项目仅供学习和研究使用。