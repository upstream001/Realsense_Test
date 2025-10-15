import pyrealsense2 as rs
import numpy as np
import cv2
import os
import sys
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

"""
RealSense录制文件(.bag)深度线追踪工具

该脚本提供以下功能：
1. 列出并选择output目录中的.bag录制文件
2. 播放选定的.bag文件，实时显示彩色图像和深度图像
3. 允许用户选择一条横线进行深度追踪
4. 在整个视频播放过程中追踪该横线上所有点的深度值变化
5. 实时显示深度值变化图表
6. 保存追踪数据

主要特性：
- 自动扫描并列出所有可用的.bag文件
- 交互式文件选择界面
- 实时播放录制的RGB和深度数据
- 线选择和深度追踪功能
- 实时深度值变化图表显示
- 数据导出功能

使用方法：
1. 运行脚本后，程序会自动列出output目录中的所有.bag文件
2. 根据提示选择要播放的文件编号
3. 在播放窗口中，按 's' 键进入选择模式
4. 在左侧彩色图像上点击选择要追踪的横线位置（只选择Y坐标）
5. 程序将开始追踪该横线上所有点的深度值并在图表中显示
6. 按 'q' 键退出播放

依赖项：
- pyrealsense2
- numpy
- opencv-python
- pathlib
- matplotlib
"""

class DepthLineTracker:
    def __init__(self):
        self.selected_row = None
        self.depth_values = []
        self.frame_numbers = []
        self.tracking = False
        self.depth_scale = 0.001

    def set_row(self, y):
        """设置要追踪的横线"""
        self.selected_row = y
        self.tracking = True
        self.depth_values = []
        self.frame_numbers = []
        print(f"开始追踪第 {y} 行上所有点的深度值")

    def get_depth_row(self, depth_frame, y):
        """获取指定行上所有点的深度值"""
        if self.selected_row is None:
            return None
            
        # 获取深度数据
        depth_data = np.asanyarray(depth_frame.get_data())
        
        # 检查行号是否在有效范围内
        if y >= depth_data.shape[0] or y < 0:
            return None
        
        # 获取该行所有点的深度值
        depth_row = depth_data[y, :]
        
        # 将原始深度值转换为厘米
        depth_centimeters = depth_row * self.depth_scale * 100
        
        return depth_centimeters

    def update_tracking(self, depth_frame, frame_number):
        """更新追踪数据"""
        if not self.tracking or self.selected_row is None:
            return
            
        depth_row = self.get_depth_row(depth_frame, self.selected_row)
        
        if depth_row is not None:
            self.depth_values.append(depth_row)
            self.frame_numbers.append(frame_number)
            
        return depth_row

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

def mouse_callback(event, x, y, flags, param):
    """鼠标回调函数，用于获取点击点的深度值"""
    if event == cv2.EVENT_LBUTTONDOWN:
        param['clicked_point'] = (x, y)

def play_and_track_line_bag_file(bag_file_path):
    """播放指定的bag文件并追踪深度线"""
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
        tracker = DepthLineTracker()
        tracker.depth_scale = depth_scale
        
        # 创建窗口和鼠标回调
        window_name = "Depth Line Tracking (s=选择线, q=退出)"
        cv2.namedWindow(window_name)
        
        # 用于存储鼠标事件数据
        mouse_data = {}
        cv2.setMouseCallback(window_name, mouse_callback, mouse_data)
        
        frame_count = 0
        selecting = False
        
        print(f"深度单位: {depth_scale}")
        print("播放控制:")
        print("  s - 进入选择模式")
        print("  q - 退出")
        print("在选择模式下，在左侧彩色图像上点击选择要追踪的横线位置（只Y坐标有效）")
        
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
                
                # 如果正在追踪，更新追踪数据
                if tracker.tracking:
                    depth_row = tracker.update_tracking(aligned_depth_frame, frame_count)
                    
                    # 在图像上标记追踪线
                    y = tracker.selected_row
                    if 0 <= y < color_image.shape[0]:
                        cv2.line(color_image, (0, y), (color_image.shape[1]-1, y), (0, 255, 0), 2)
                        cv2.line(depth_colormap, (0, y), (depth_colormap.shape[1]-1, y), (0, 255, 0), 2)
                        
                        # 显示平均深度值
                        if depth_row is not None:
                            valid_depths = depth_row[depth_row > 0]
                            if len(valid_depths) > 0:
                                avg_depth = np.mean(valid_depths)
                                text = f"Avg Depth: {avg_depth:.1f}cm"
                                cv2.putText(color_image, text, (10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                                cv2.putText(depth_colormap, text, (10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # 如果有点击点且在选择模式下
                if 'clicked_point' in mouse_data and selecting:
                    x, y = mouse_data['clicked_point']
                    
                    # 检查点击是否在左侧图像（彩色图像）范围内
                    img_width = color_image.shape[1]
                    if x < img_width:  # 只处理在左侧图像上的点击
                        tracker.set_row(y)
                        selecting = False
                    
                    # 清除已处理的点击点
                    del mouse_data['clicked_point']
                
                # 水平拼接图像
                images = np.hstack((color_image, depth_colormap))
                
                # 显示图像
                cv2.imshow(window_name, images)
                
                key = cv2.waitKey(1)
                if key & 0xFF == ord('q') or key == 27:  # 'q' 或 ESC 键退出
                    break
                elif key & 0xFF == ord('s'):
                    selecting = True
                    print("进入选择模式，请在左侧彩色图像上点击选择要追踪的横线位置")
                
                frame_count += 1
                    
        finally:
            pipeline.stop()
            
            # 显示追踪结果
            if tracker.tracking and len(tracker.depth_values) > 0:
                print(f"\n追踪完成，共处理 {len(tracker.depth_values)} 帧数据")
                
                # 计算深度统计信息
                all_depths = np.array(tracker.depth_values)
                valid_depths = all_depths[all_depths > 0]
                if len(valid_depths) > 0:
                    print(f"总深度值范围: {np.min(valid_depths):.1f}cm - {np.max(valid_depths):.1f}cm")
                    print(f"平均深度: {np.mean(valid_depths):.1f}cm")
                    print(f"深度标准差: {np.std(valid_depths):.1f}cm")
                
                # 绘制深度值变化图（显示几个示例点）
                plt.figure(figsize=(12, 8))
                
                # 绘制选定行上几个点的深度变化
                example_points = [0, depth_image.shape[1]//4, depth_image.shape[1]//2, 3*depth_image.shape[1]//4, -1]
                for i, point_x in enumerate(example_points):
                    if point_x < len(tracker.depth_values[0]):
                        point_depths = [frame[point_x] for frame in tracker.depth_values]
                        plt.subplot(2, 3, i+1)
                        plt.plot(tracker.frame_numbers, point_depths, '-')
                        plt.xlabel('帧编号')
                        plt.ylabel('深度值 (cm)')
                        plt.title(f'位置 {point_x} 的深度变化')
                        plt.grid(True)
                
                # 绘制整行的平均深度变化
                avg_depths = []
                for frame in tracker.depth_values:
                    valid_frame_depths = frame[frame > 0]
                    if len(valid_frame_depths) > 0:
                        avg_depths.append(np.mean(valid_frame_depths))
                    else:
                        avg_depths.append(0)
                
                plt.subplot(2, 3, 6)
                plt.plot(tracker.frame_numbers, avg_depths, 'r-', linewidth=2)
                plt.xlabel('帧编号')
                plt.ylabel('平均深度值 (cm)')
                plt.title('整行平均深度变化')
                plt.grid(True)
                
                plt.tight_layout()
                plt.show()
                
                # 保存数据到文件
                save_data_to_file(tracker, bag_file_path.stem)
            
    except Exception as e:
        print(f"播放文件时出错: {e}")

def save_data_to_file(tracker, filename):
    """保存追踪数据到文件"""
    try:
        # 创建保存目录
        save_dir = "output/line_tracking_data"
        if not os.path.exists(save_dir):
            os.makedirs(save_dir, exist_ok=True)
        
        # 保存数据
        csv_filename = os.path.join(save_dir, f"{filename}_line_tracking_data.csv")
        with open(csv_filename, 'w') as f:
            f.write("frame_number,row_index")
            for i in range(len(tracker.depth_values[0])):
                f.write(f",point_{i}")
            f.write("\n")
            
            for frame_num, depth_row in zip(tracker.frame_numbers, tracker.depth_values):
                f.write(f"{frame_num},{tracker.selected_row}")
                for depth_value in depth_row:
                    f.write(f",{depth_value:.1f}")
                f.write("\n")
        
        print(f"追踪数据已保存到: {csv_filename}")
        
        # 也保存为numpy数组格式
        npz_filename = os.path.join(save_dir, f"{filename}_line_tracking_data.npz")
        np.savez_compressed(npz_filename, 
                           frame_numbers=np.array(tracker.frame_numbers),
                           selected_row=tracker.selected_row,
                           depth_values=np.array(tracker.depth_values))
        print(f"追踪数据已保存到: {npz_filename}")
        
    except Exception as e:
        print(f"保存数据时出错: {e}")

def main():
    """主函数"""
    print("RealSense Bag 文件深度线追踪器")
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
    play_and_track_line_bag_file(selected_file)

if __name__ == "__main__":
    main()