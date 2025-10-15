import pyrealsense2 as rs
import numpy as np
import cv2
import os

"""
RealSense深度相机点深度值分析工具

该脚本提供以下功能：
1. 实时显示RealSense相机的彩色图像和深度图像
2. 支持通过鼠标点击获取图像中特定点的深度值
3. 显示点击点的精确深度信息，并在图像上标记该点

使用方法：
1. 运行脚本后，将显示实时的彩色和深度图像
2. 按 's' 键进入点深度值选择模式
3. 在拼接图像的左侧（彩色图像）点击任意位置获取该点深度值
4. 程序将在左右两侧图像上标记位置并显示深度值
5. 按 'q' 键退出交互模式或程序

依赖项：
- pyrealsense2
- numpy
- opencv-python
"""

def get_depth_value_at_point(depth_frame, depth_scale, x, y):
    """
    获取指定点的深度值
    
    Args:
        depth_frame: 深度帧
        depth_scale: 深度比例因子
        x, y: 点的坐标
    
    Returns:
        float: 深度值（厘米），如果点无效则返回0
    """
    # 获取深度数据
    depth_data = np.asanyarray(depth_frame.get_data())

    # 检查坐标是否在有效围内
    if y >= depth_data.shape[0] or x >= depth_data.shape[1] or x < 0 or y < 0:
        return 0.0
    
    # 获取该点的深度值
    depth_value = depth_data[y, x]
    
    # 将原始深度值转换为厘米
    depth_centimeters = depth_value * depth_scale * 100
    
    return depth_centimeters

def visualize_point_on_image(color_image, depth_image, x, y, depth_value):
    """
    在图像上可视化选定点位置
    
    Args:
        color_image: 彩色图像
        depth_image: 深度图像
        x, y: 点的坐标
        depth_value: 深度值（厘米）
    
    Returns:
        tuple: 带标记点的彩色图像和深度图像
    """
    # 复制图像以避免修改原始图像
    color_vis = color_image.copy()
    depth_vis = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
    
    # 在图像上绘制点位置
    if depth_value > 0:
        cv2.circle(color_vis, (x, y), 5, (0, 255, 0), -1)
        cv2.circle(depth_vis, (x, y), 5, (0, 255, 0), -1)
        
        # 添加深度值文本
        text = f"{depth_value:.1f}cm"
        cv2.putText(color_vis, text, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(depth_vis, text, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        cv2.circle(color_vis, (x, y), 5, (0, 0, 255), -1)
        cv2.circle(depth_vis, (x, y), 5, (0, 0, 255), -1)
        
        # 添加无效深度文本
        text = "Invalid Depth"
        cv2.putText(color_vis, text, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(depth_vis, text, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    return color_vis, depth_vis

def mouse_callback(event, x, y, flags, param):
    """鼠标回调函数，用于获取点击点的深度值"""
    if event == cv2.EVENT_LBUTTONDOWN:
        param['clicked_point'] = (x, y)

def interactive_select_point_inline(color_image, depth_frame, depth_scale, depth_image):
    """
    在拼接图像中交互式选择点并显示深度信息
    
    Args:
        color_image: 彩色图像
        depth_frame: 深度帧
        depth_scale: 深度比例因子
        depth_image: 深度图像数据
    """
    # 获取深度图像数据
    depth_data = np.asanyarray(depth_frame.get_data())
    
    # 存储已点击的点和它们的深度值
    clicked_points = []
    
    print("交互式点深度值获取:")
    print("- 在图像左侧（彩色图像）点击任意位置获取该点深度值")
    print("- 按 'q' 键退出")
    print("- 按 'c' 键清除所有标记点")
    
    # 创建深度可视化图像
    depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
    
    # 水平拼接原始图像用于显示
    original_images = np.hstack((color_image, depth_colormap))
    
    # 创建窗口和鼠标回调
    window_name = "RealSense (Click on left image to get depth, Press 'q' to quit, 'c' to clear)"
    cv2.namedWindow(window_name)
    
    # 用于存储鼠标事件数据
    mouse_data = {}
    cv2.setMouseCallback(window_name, mouse_callback, mouse_data)
    
    while True:
        # 复制图像用于显示
        color_display = color_image.copy()
        depth_display = depth_colormap.copy()
        
        # 绘制所有已点击的点
        for point in clicked_points:
            x, y, depth_value = point
            if depth_value > 0:
                # 在彩色图像上绘制
                cv2.circle(color_display, (x, y), 5, (0, 255, 0), -1)
                text = f"{depth_value:.1f}cm"
                cv2.putText(color_display, text, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # 在深度图像上绘制（需要考虑偏移量）
                cv2.circle(depth_display, (x, y), 5, (0, 255, 0), -1)
                cv2.putText(depth_display, text, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                # 在彩色图像上绘制
                cv2.circle(color_display, (x, y), 5, (0, 0, 255), -1)
                text = "Invalid Depth"
                cv2.putText(color_display, text, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                
                # 在深度图像上绘制（需要考虑偏移量）
                cv2.circle(depth_display, (x, y), 5, (0, 0, 255), -1)
                cv2.putText(depth_display, text, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # 水平拼接图像用于显示
        display_images = np.hstack((color_display, depth_display))
        
        # 如果有新的点击点，处理并添加到列表中
        if 'clicked_point' in mouse_data:
            x, y = mouse_data['clicked_point']
            
            # 检查点击是否在左侧图像（彩色图像）范围内
            img_width = color_image.shape[1]
            if x < img_width:  # 只处理在左侧图像上的点击
                # 获取该点的深度值
                depth_value = get_depth_value_at_point(depth_frame, depth_scale, x, y)
                
                # 添加到已点击点列表
                clicked_points.append((x, y, depth_value))
                
                # 输出到控制台
                if depth_value > 0:
                    print(f"点({x}, {y})的深度值: {depth_value:.1f} 厘米")
                else:
                    print(f"点({x}, {y})的深度值: 无效")
            
            # 清除已处理的点击点
            del mouse_data['clicked_point']
        
        cv2.imshow(window_name, display_images)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            # 清除所有标记点
            clicked_points.clear()
            print("已清除所有标记点")
    
    cv2.destroyAllWindows()

def main():
    """主函数 - 演示点深度值获取"""
    try:
        # 创建pipeline
        pipeline = rs.pipeline()
        config = rs.config()
        
        # 配置流
        config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        
        # 启动pipeline
        profile = pipeline.start(config)
        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        print(f"深度比例因子: {depth_scale} (结果将以厘米显示)")
        
        # 创建对齐对象（将深度对齐到彩色帧）
        align_to_color = rs.align(rs.stream.color)
        
        print("按 's' 键进入点深度值选择模式")
        print("按 'q' 键退出")
        
        while True:
            # 等待新的一帧
            frames = pipeline.wait_for_frames()
            
            # 对齐深度帧到彩色帧
            aligned_frames = align_to_color.process(frames)
            
            # 获取对齐后的帧
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue
            
            # 转换为numpy数组
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            # 创建深度可视化图像
            depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
            
            # 水平拼接彩色图像和深度图像
            images = np.hstack((color_image, depth_colormap))
            
            cv2.imshow('RealSense', images)
            
            key = cv2.waitKey(1)
            if key & 0xFF == ord('q'):
                break
            elif key & 0xFF == ord('s'):
                # 进入交互式点选择模式（在原窗口中）
                interactive_select_point_inline(color_image, depth_frame, depth_scale, depth_image)
        
        # 停止pipeline
        pipeline.stop()
        
    except Exception as e:
        print(f"发生错误: {e}")
    finally:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()