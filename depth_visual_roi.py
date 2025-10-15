import pyrealsense2 as rs
import numpy as np
import cv2
import os

"""
RealSense深度相机局部区域深度值分析工具

该脚本提供以下功能：
1. 实时显示RealSense相机的彩色图像和深度图像
2. 支持交互式选择图像中的感兴趣区域(ROI)
3. 计算并显示选定区域的深度统计信息，包括：
   - 平均深度
   - 中位数深度
   - 最小/最大深度
   - 深度标准差
   - 有效像素比例

使用方法：
1. 运行脚本后，将显示实时的彩色和深度图像
2. 按 's' 键进入交互式ROI选择模式
3. 在新窗口中按住鼠标左键拖拽选择区域
4. 程序将实时计算并显示该区域的深度统计信息
5. 按 'q' 键退出交互模式或程序

依赖项：
- pyrealsense2
- numpy
- opencv-python
"""

def get_depth_value_in_roi(depth_frame, depth_scale, x, y, width, height):
    """
    获取指定区域的深度值
    
    Args:
        depth_frame: 深度帧
        depth_scale: 深度比例因子
        x, y: ROI左上角坐标
        width, height: ROI的宽高
    
    Returns:
        dict: 包含各种统计信息的字典
    """
    # 获取深度数据
    depth_data = np.asanyarray(depth_frame.get_data())
    
    # 提取ROI区域
    roi = depth_data[y:y+height, x:x+width]
    
    # 将原始深度值转换为米
    roi_meters = roi * depth_scale
    
    # 计算统计信息
    valid_pixels = roi > 0  # 有效像素（非零）
    valid_count = np.sum(valid_pixels)
    total_pixels = roi.size
    
    if valid_count > 0:
        valid_depths = roi_meters[valid_pixels]
        mean_depth = np.mean(valid_depths)
        median_depth = np.median(valid_depths)
        min_depth = np.min(valid_depths)
        max_depth = np.max(valid_depths)
        std_depth = np.std(valid_depths)
    else:
        mean_depth = median_depth = min_depth = max_depth = std_depth = 0.0
    
    # 计算有效像素比例
    valid_ratio = valid_count / total_pixels if total_pixels > 0 else 0.0
    
    return {
        'mean_depth': mean_depth,
        'median_depth': median_depth,
        'min_depth': min_depth,
        'max_depth': max_depth,
        'std_depth': std_depth,
        'valid_ratio': valid_ratio,
        'valid_count': valid_count,
        'total_pixels': total_pixels
    }

def visualize_roi_on_depth(depth_frame, x, y, width, height):
    """
    在深度图像上可视化ROI区域
    
    Args:
        depth_frame: 深度帧
        x, y: ROI左上角坐标
        width, height: ROI的宽高
    
    Returns:
        numpy.ndarray: 带ROI标记的可视化图像
    """
    # 获取深度数据
    depth_data = np.asanyarray(depth_frame.get_data())
    
    # 创建可视化图像
    depth_vis = cv2.applyColorMap(cv2.convertScaleAbs(depth_data, alpha=0.03), cv2.COLORMAP_JET)
    
    # 在图像上绘制ROI区域
    cv2.rectangle(depth_vis, (x, y), (x + width, y + height), (0, 255, 0), 2)
    
    return depth_vis

def mouse_callback(event, x, y, flags, param):
    """鼠标回调函数，用于交互式选择ROI"""
    if event == cv2.EVENT_LBUTTONDOWN:
        param['clicked_point'] = (x, y)
    elif event == cv2.EVENT_LBUTTONUP:
        param['released_point'] = (x, y)
    elif event == cv2.EVENT_MOUSEMOVE:
        # 记录当前鼠标位置
        param['current_mouse_pos'] = (x, y)

def interactive_select_roi(color_image, depth_frame, depth_scale):
    """
    交互式选择ROI区域并显示深度信息
    
    Args:
        color_image: 彩色图像
        depth_frame: 深度帧
        depth_scale: 深度比例因子
    """
    # 创建窗口和鼠标回调
    window_name = "Select ROI (Drag to select, Press 'q' to quit)"
    cv2.namedWindow(window_name)
    
    # 用于存储鼠标事件数据
    mouse_data = {}
    cv2.setMouseCallback(window_name, mouse_callback, mouse_data)
    
    # 复制图像用于绘制
    display_image = color_image.copy()
    
    print("交互式ROI选择:")
    print("- 按住鼠标左键拖拽选择区域")
    print("- 按 'q' 键退出")
    
    while True:
        temp_image = display_image.copy()
        
        # 如果正在拖拽，显示临时矩形
        if 'clicked_point' in mouse_data and 'released_point' not in mouse_data:
            if 'current_mouse_pos' in mouse_data:
                cv2.rectangle(temp_image, mouse_data['clicked_point'], 
                            mouse_data['current_mouse_pos'], (0, 255, 0), 2)
        
        # 如果已经选择了一个区域，显示它
        if 'selected_roi' in mouse_data:
            x, y, w, h = mouse_data['selected_roi']
            cv2.rectangle(temp_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # 计算并显示该区域的深度信息
            depth_info = get_depth_value_in_roi(depth_frame, depth_scale, x, y, w, h)
            text = f"Mean: {depth_info['mean_depth']:.3f}m, Median: {depth_info['median_depth']:.3f}m"
            cv2.putText(temp_image, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # 显示其他统计信息
            stats_text = [
                f"Min: {depth_info['min_depth']:.3f}m, Max: {depth_info['max_depth']:.3f}m",
                f"Std: {depth_info['std_depth']:.3f}m, Valid: {depth_info['valid_ratio']:.1%}"
            ]
            
            for i, text in enumerate(stats_text):
                cv2.putText(temp_image, text, (10, 60 + i*30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow(window_name, temp_image)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        
        # 更新鼠标位置（如果鼠标位置信息存在）
        if 'current_mouse_pos' not in mouse_data:
            # 获取当前鼠标位置，但在当前实现中我们没有直接的方法
            # 这里我们不更新鼠标位置，因为没有简单的方法获取
            pass
        
        # 处理鼠标事件
        if 'clicked_point' in mouse_data and 'released_point' in mouse_data:
            # 计算ROI
            x1, y1 = mouse_data['clicked_point']
            x2, y2 = mouse_data['released_point']
            
            # 确保坐标正确（左上到右下）
            x = min(x1, x2)
            y = min(y1, y2)
            w = abs(x2 - x1)
            h = abs(y2 - y1)
            
            # 只有当区域足够大时才处理
            if w > 5 and h > 5:
                mouse_data['selected_roi'] = (x, y, w, h)
            
            # 清除临时点
            del mouse_data['clicked_point']
            del mouse_data['released_point']
    
    cv2.destroyAllWindows()

def main():
    """主函数 - 演示局部深度值获取"""
    try:
        # 创建pipeline
        pipeline = rs.pipeline()
        config = rs.config()
        
        # 配置流
        config.enable_stream(rs.stream.depth, 848, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 848, 480, rs.format.bgr8, 30)
        
        # 启动pipeline
        profile = pipeline.start(config)
        depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
        print(f"深度比例因子: {depth_scale}")
        
        print("按 's' 键进入交互式ROI选择模式")
        print("按 'q' 键退出")
        
        while True:
            # 等待新的一帧
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            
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
                # 进入交互式ROI选择模式
                interactive_select_roi(color_image, depth_frame, depth_scale)
        
        # 停止pipeline
        pipeline.stop()
        
    except Exception as e:
        print(f"发生错误: {e}")
    finally:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()