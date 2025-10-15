import pyrealsense2 as rs
import numpy as np
import cv2
import os
from pathlib import Path
import time

"""
RealSense录制文件(.bag)移动物体深度追踪工具

该脚本提供以下功能：
1. 列出并选择output目录中的.bag录制文件
2. 播放选定的.bag文件，实时显示彩色图像和深度图像
3. 允许用户选择一个移动物体进行追踪
4. 在整个视频播放过程中追踪该物体的实时深度
5. 显示物体位置和深度信息

主要特性：
- 自动扫描并列出所有可用的.bag文件
- 交互式文件选择界面，先选择文件再播放
- 实时播放录制的RGB和深度数据
- 基于颜色的物体检测和跟踪
- 物体深度计算和显示
- 数据记录功能

使用方法：
1. 运行脚本后，程序会自动列出output目录中的所有.bag文件
2. 根据提示选择要播放的文件编号
3. 程序开始播放选中的视频文件
4. 视频开始播放时有3秒钟时间选择物体
5. 在播放窗口中，按 's' 键进入选择模式
6. 在左侧彩色图像上拖拽框选要追踪的物体
7. 程序将开始追踪该物体并显示实时深度
8. 按 'q' 键退出播放

依赖项：
- pyrealsense2
- numpy
- opencv-python
- pathlib
"""

class ObjectDepthTracker:
    def __init__(self):
        self.tracking = False
        self.tracker = None
        self.depth_scale = 0.001
        self.bbox = None
        self.depth_values = []
        self.frame_numbers = []

    def init_tracking(self, color_image, bbox):
        """初始化物体跟踪"""
        # 尝试不同的跟踪器类型
        try:
            self.tracker = cv2.TrackerCSRT_create()
        except AttributeError:
            try:
                self.tracker = cv2.TrackerKCF_create()
            except AttributeError:
                try:
                    self.tracker = cv2.TrackerMIL_create()
                except AttributeError:
                    # 如果都没有，使用默认的跟踪器
                    trackers = [
                        attr for attr in dir(cv2) 
                        if attr.startswith('Tracker') and attr.endswith('_create')
                    ]
                    if trackers:
                        tracker_func = getattr(cv2, trackers[0])
                        self.tracker = tracker_func()
                    else:
                        raise Exception("没有可用的跟踪器")
        
        self.tracker.init(color_image, bbox)
        self.tracking = True
        self.bbox = bbox
        self.depth_values = []
        self.frame_numbers = []
        print(f"开始追踪物体，边界框: {bbox}")

    def update_tracking(self, color_image, depth_frame, frame_number):
        """更新物体跟踪和深度信息"""
        if not self.tracking or self.tracker is None:
            return None, None
            
        # 更新跟踪器
        success, bbox = self.tracker.update(color_image)
        
        if success:
            self.bbox = bbox
            
            # 计算物体中心点
            x, y, w, h = bbox
            center_x = int(x + w/2)
            center_y = int(y + h/2)
            
            # 获取中心点的深度值
            depth_data = np.asanyarray(depth_frame.get_data())
            
            # 检查中心点是否在有效范围内
            if 0 <= center_y < depth_data.shape[0] and 0 <= center_x < depth_data.shape[1]:
                depth_value = depth_data[center_y, center_x]
                # 将原始深度值转换为厘米
                depth_centimeters = depth_value * self.depth_scale * 100
                
                # 保存深度值
                self.depth_values.append(depth_centimeters)
                self.frame_numbers.append(frame_number)
                
                return (center_x, center_y), depth_centimeters
            
        return None, None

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

class BBoxSelector:
    def __init__(self):
        self.bbox = None
        self.drawing = False
        self.start_point = None
        self.end_point = None
        
    def mouse_callback(self, event, x, y, flags, param):
        """鼠标回调函数，用于选择物体边界框"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.end_point = None
            
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.end_point = (x, y)
                
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            if self.start_point is not None:
                self.end_point = (x, y)
                # 创建边界框 (x, y, w, h)
                x1, y1 = self.start_point
                x2, y2 = self.end_point
                x_min, x_max = min(x1, x2), max(x1, x2)
                y_min, y_max = min(y1, y2), max(y1, y2)
                self.bbox = (x_min, y_min, x_max - x_min, y_max - y_min)

def play_and_track_object_bag_file(bag_file_path):
    """播放指定的bag文件并追踪物体深度"""
    try:
        # 创建pipeline
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device_from_file(str(bag_file_path), repeat_playback=False)
        
        # 启动pipeline
        profile = pipeline.start(config)
        
        # 获取深度传感器的深度单位
        depth_sensor = profile.get_device().first_depth_sensor()
        depth_scale = depth_sensor.get_depth_scale()
        
        # 创建对齐对象
        align_to = rs.stream.color
        align = rs.align(align_to)
        
        # 初始化追踪器
        tracker = ObjectDepthTracker()
        tracker.depth_scale = depth_scale
        
        # 创建窗口
        window_name = "Object Depth Tracking (s=选择物体, q=退出)"
        cv2.namedWindow(window_name)
        
        # 边界框选择器
        bbox_selector = BBoxSelector()
        cv2.setMouseCallback(window_name, bbox_selector.mouse_callback)
        
        frame_count = 0
        selecting = True  # 一开始进入选择模式
        selection_start_time = time.time()  # 记录选择开始时间
        selection_timeout = 3  # 3秒选择时间
        
        print(f"深度单位: {depth_scale}")
        print("播放控制:")
        print("  s - 进入选择模式")
        print("  q - 退出")
        print("视频开始播放，您有3秒钟时间选择物体:")
        print("  在左侧彩色图像上拖拽框选要追踪的物体")
        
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
                
                # 创建可视化深度图
                depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
                
                # 复制图像用于显示
                display_color = color_image.copy()
                display_depth = depth_colormap.copy()
                
                # 如果正在选择边界框
                if selecting:
                    if bbox_selector.start_point is not None and bbox_selector.end_point is not None:
                        # 绘制正在选择的边界框
                        cv2.rectangle(display_color, bbox_selector.start_point, bbox_selector.end_point, (0, 255, 0), 2)
                        cv2.rectangle(display_depth, bbox_selector.start_point, bbox_selector.end_point, (0, 255, 0), 2)
                
                # 如果正在追踪，更新追踪数据
                if tracker.tracking:
                    center_point, depth_value = tracker.update_tracking(color_image, aligned_depth_frame, frame_count)
                    
                    # 在图像上绘制边界框和深度信息
                    if tracker.bbox is not None:
                        x, y, w, h = tracker.bbox
                        # 在彩色图像上绘制边界框
                        cv2.rectangle(display_color, (int(x), int(y)), (int(x+w), int(y+h)), (0, 255, 0), 2)
                        # 在深度图像上绘制边界框
                        cv2.rectangle(display_depth, (int(x), int(y)), (int(x+w), int(y+h)), (0, 255, 0), 2)
                        
                        # 如果有中心点和深度值，显示信息
                        if center_point is not None and depth_value is not None:
                            center_x, center_y = center_point
                            # 在彩色图像上绘制中心点
                            cv2.circle(display_color, (center_x, center_y), 5, (0, 0, 255), -1)
                            # 在深度图像上绘制中心点
                            cv2.circle(display_depth, (center_x, center_y), 5, (0, 0, 255), -1)
                            
                            # 显示深度值
                            text = f"Depth: {depth_value:.1f}cm"
                            cv2.putText(display_color, text, (int(x), int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            cv2.putText(display_depth, text, (int(x), int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                            
                            # 打印到控制台
                            print(f"帧 {frame_count}: 物体中心 ({center_x}, {center_y}), 深度: {depth_value:.1f}cm")
                
                # 如果有选择好的边界框且在选择模式下
                if bbox_selector.bbox is not None and selecting:
                    tracker.init_tracking(color_image, bbox_selector.bbox)
                    selecting = False
                    bbox_selector.bbox = None
                
                # 检查选择时间是否超时
                if selecting and (time.time() - selection_start_time) > selection_timeout:
                    if bbox_selector.bbox is None:  # 如果超时且没有选择物体
                        print("选择时间已超时，请按 's' 键重新进入选择模式")
                        selecting = False
                
                # 水平拼接图像
                images = np.hstack((display_color, display_depth))
                
                # 显示图像
                cv2.imshow(window_name, images)
                
                key = cv2.waitKey(1)
                if key & 0xFF == ord('q') or key == 27:  # 'q' 或 ESC 键退出
                    break
                elif key & 0xFF == ord('s'):
                    selecting = True
                    selection_start_time = time.time()  # 重置选择时间
                    bbox_selector = BBoxSelector()  # 重置选择器
                    cv2.setMouseCallback(window_name, bbox_selector.mouse_callback)
                    print("进入选择模式，请在左侧彩色图像上拖拽框选要追踪的物体")
                
                frame_count += 1
                    
        finally:
            pipeline.stop()
            
            # 显示追踪结果
            if tracker.tracking and len(tracker.depth_values) > 0:
                print(f"\n追踪完成，共处理 {len(tracker.depth_values)} 帧数据")
                print(f"深度值范围: {min(tracker.depth_values):.1f}cm - {max(tracker.depth_values):.1f}cm")
                print(f"平均深度: {np.mean(tracker.depth_values):.1f}cm")
                
                # 保存数据到文件
                save_data_to_file(tracker, bag_file_path.stem)
            
    except Exception as e:
        print(f"播放文件时出错: {e}")

def save_data_to_file(tracker, filename):
    """保存追踪数据到文件"""
    try:
        # 创建保存目录
        save_dir = "output/object_tracking_data"
        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
        
        # 保存数据
        csv_filename = os.path.join(save_dir, f"{filename}_object_tracking_data.csv")
        with open(csv_filename, 'w') as f:
            f.write("frame_number,center_x,center_y,depth_cm\n")
            for i, (frame_num, depth_value) in enumerate(zip(tracker.frame_numbers, tracker.depth_values)):
                if i < len(tracker.bbox):  # 确保有边界框数据
                    x, y, w, h = tracker.bbox
                    center_x, center_y = int(x + w/2), int(y + h/2)
                    f.write(f"{frame_num},{center_x},{center_y},{depth_value:.1f}\n")
                else:
                    # 如果没有边界框数据，使用默认值
                    f.write(f"{frame_num},0,0,{depth_value:.1f}\n")
        
        print(f"追踪数据已保存到: {csv_filename}")
        
    except Exception as e:
        print(f"保存数据时出错: {e}")

def main():
    """主函数"""
    print("RealSense Bag 文件物体深度追踪器")
    print("=" * 30)
    
    # 列出所有bag文件
    bag_files = list_bag_files()
    if not bag_files:
        print("没有找到可播放的文件")
        return
    
    # 选择要播放的文件
    selected_file = select_bag_file(bag_files)
    if selected_file is None:
        print("退出程序")
        return
    
    print(f"正在播放: {selected_file}")
    play_and_track_object_bag_file(selected_file)

if __name__ == "__main__":
    main()