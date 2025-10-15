import numpy as np
import cv2
import os

"""
从已有深度图片中获取点深度值的工具脚本

该脚本提供以下功能：
1. 读取已保存的彩色图像和深度图像文件
2. 水平拼接显示彩色图像和深度图像
3. 支持通过鼠标点击获取图像中特定点的深度值
4. 显示点击点的精确深度信息，并在图像上标记该点
5. 支持多种深度图像格式（PNG、NPY等）

使用方法：
1. 运行脚本并选择要分析的图像文件对（彩色和深度）
2. 在拼接图像窗口中，直接在左侧彩色图像区域点击获取该点的深度值
3. 程序将在左右两侧图像上标记位置并显示深度值
4. 按 'q' 键退出程序

支持的图像格式：
- PNG格式的彩色图像和深度图像（16位或8位）
- NPY格式的numpy数组文件（深度图）

依赖项：
- numpy
- opencv-python
"""

def load_depth_image(file_path):
    """
    加载深度图像文件
    
    Args:
        file_path: 深度图像文件路径
    
    Returns:
        numpy.ndarray: 深度图像数据
    """
    # 检查文件是否存在
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    # 根据文件扩展名加载图像
    if file_path.endswith('.npy'):
        # NPY格式文件
        depth_image = np.load(file_path)
    elif file_path.endswith('.png'):
        # PNG格式文件
        depth_image = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
    else:
        raise ValueError("不支持的文件格式，仅支持PNG和NPY格式")
    
    return depth_image

def load_color_image(file_path):
    """
    加载彩色图像文件
    
    Args:
        file_path: 彩色图像文件路径
    
    Returns:
        numpy.ndarray: 彩色图像数据
    """
    # 检查文件是否存在
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"文件不存在: {file_path}")
    
    # 加载彩色图像
    color_image = cv2.imread(file_path, cv2.IMREAD_COLOR)
    return color_image

def get_depth_value_at_point(depth_image, x, y, depth_scale=0.001):
    """
    获取指定点的深度值
    
    Args:
        depth_image: 深度图像数据
        x, y: 点的坐标
        depth_scale: 深度比例因子（将像素值转换为米）
    
    Returns:
        float: 深度值（厘米）
    """
    # 检查坐标是否在有效范围内
    if y >= depth_image.shape[0] or x >= depth_image.shape[1] or x < 0 or y < 0:
        return 0.0
    
    # 获取该点的深度值
    depth_value = depth_image[y, x]
    
    # 将原始深度值转换为厘米
    # 如果是整数类型，需要转换为浮点数进行计算
    if isinstance(depth_value, (int, np.integer)):
        depth_value = float(depth_value)
    
    # 应用深度比例因子并转换为厘米
    depth_centimeters = depth_value * depth_scale * 100
    
    return depth_centimeters

def mouse_callback(event, x, y, flags, param):
    """鼠标回调函数，用于获取点击点的深度值"""
    if event == cv2.EVENT_LBUTTONDOWN:
        param['clicked_point'] = (x, y)

def interactive_select_point_inline(color_image, depth_image, depth_scale):
    """
    在拼接图像中交互式选择点并显示深度信息
    
    Args:
        color_image: 彩色图像
        depth_image: 深度图像
        depth_scale: 深度比例因子
    """
    # 创建深度可视化图像
    if depth_image.dtype == np.uint16:
        # 对于16位深度图像，使用alpha=0.03进行可视化
        depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
    elif depth_image.dtype == np.float32 or depth_image.dtype == np.float64:
        # 对于浮点型深度图像，需要先归一化
        normalized = cv2.normalize(depth_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        depth_colormap = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
    else:
        # 其他情况，直接使用图像数据
        depth_colormap = cv2.applyColorMap(depth_image, cv2.COLORMAP_JET)
    
    # 存储已点击的点和它们的深度值
    clicked_points = []
    
    print("交互式点深度值获取:")
    print("- 在图像左侧（彩色图像）点击任意位置获取该点深度值")
    print("- 按 'q' 键退出")
    print("- 按 'c' 键清除所有标记点")
    
    # 创建窗口和鼠标回调
    window_name = "Select Point (Click on left image to get depth, Press 'q' to quit, 'c' to clear)"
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
                text = f"Depth: {depth_value:.1f}cm"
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
        
        # 如果有点击点，显示其位置和深度值
        if 'clicked_point' in mouse_data:
            x, y = mouse_data['clicked_point']
            
            # 检查点击是否在左侧图像（彩色图像）范围内
            img_width = color_image.shape[1]
            if x < img_width:  # 只处理在左侧图像上的点击
                # 获取该点的深度值
                depth_value = get_depth_value_at_point(depth_image, x, y, depth_scale)
                
                # 添加到已点击点列表
                clicked_points.append((x, y, depth_value))
                
                # 在图像上标记点和深度值
                if depth_value > 0:
                    cv2.circle(color_display, (x, y), 5, (0, 255, 0), -1)
                    text = f"Depth: {depth_value:.1f}cm"
                    cv2.putText(color_display, text, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    # 在深度图像上绘制（相同位置）
                    cv2.circle(depth_display, (x, y), 5, (0, 255, 0), -1)
                    cv2.putText(depth_display, text, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    print(f"点({x}, {y})的深度值: {depth_value:.1f} 厘米")
                else:
                    cv2.circle(color_display, (x, y), 5, (0, 0, 255), -1)
                    text = "Invalid Depth"
                    cv2.putText(color_display, text, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    # 在深度图像上绘制（相同位置）
                    cv2.circle(depth_display, (x, y), 5, (0, 0, 255), -1)
                    cv2.putText(depth_display, text, (x + 10, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                    
                    print(f"点({x}, {y})的深度值: 无效")
            
            # 清除已处理的点击点
            del mouse_data['clicked_point']
        
        # 水平拼接图像用于显示
        display_images = np.hstack((color_display, depth_display))
        cv2.imshow(window_name, display_images)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            # 清除所有标记点
            clicked_points.clear()
            print("已清除所有标记点")
    
    cv2.destroyAllWindows()

def select_file_pair():
    """
    选择彩色图像和深度图像文件对
    
    Returns:
        tuple: (color_image_path, depth_image_path) 或 (None, None) 如果用户选择退出
    """
    # 查找output/saved_frames目录下的图像文件
    saved_frames_dir = "output/saved_frames"
    if os.path.exists(saved_frames_dir):
        # 查找PNG文件
        color_files = []
        depth_files = []
        
        for f in os.listdir(saved_frames_dir):
            if f.endswith("_color.png"):
                color_files.append(os.path.join(saved_frames_dir, f))
            elif f.endswith("_depth_raw.png") or f.endswith("_depth_meters.png") or f.endswith("_depth_meters.npy"):
                depth_files.append(os.path.join(saved_frames_dir, f))
        
        if color_files and depth_files:
            print("找到以下图像文件:")
            print("彩色图像:")
            for i, file in enumerate(color_files):
                print(f"  {i+1}. {os.path.basename(file)}")
            
            print("深度图像:")
            for i, file in enumerate(depth_files):
                print(f"  {i+1}. {os.path.basename(file)}")
            
            # 尝试自动匹配文件对
            matched_pairs = []
            for color_file in color_files:
                base_name = os.path.basename(color_file).replace("_color.png", "")
                for depth_file in depth_files:
                    if base_name in depth_file:
                        matched_pairs.append((color_file, depth_file))
                        break
            
            if matched_pairs:
                print("\n自动匹配的文件对:")
                for i, (color_file, depth_file) in enumerate(matched_pairs):
                    print(f"  {i+1}. {os.path.basename(color_file)} + {os.path.basename(depth_file)}")
                
                while True:
                    try:
                        choice = input("请选择文件对编号 (或输入 'q' 退出): ")
                        if choice.lower() == 'q':
                            return None, None
                        choice = int(choice) - 1
                        if 0 <= choice < len(matched_pairs):
                            return matched_pairs[choice]
                        else:
                            print("无效的选择，请重新输入")
                    except ValueError:
                        print("请输入有效的数字")
            else:
                print("未找到自动匹配的文件对，请手动选择:")
                # 手动选择彩色图像
                print("请选择彩色图像:")
                while True:
                    try:
                        choice = input("请输入彩色图像编号 (或输入 'q' 退出): ")
                        if choice.lower() == 'q':
                            return None, None
                        choice = int(choice) - 1
                        if 0 <= choice < len(color_files):
                            selected_color = color_files[choice]
                            break
                        else:
                            print("无效的选择，请重新输入")
                    except ValueError:
                        print("请输入有效的数字")
                
                # 手动选择深度图像
                print("请选择深度图像:")
                while True:
                    try:
                        choice = input("请输入深度图像编号 (或输入 'q' 退出): ")
                        if choice.lower() == 'q':
                            return None, None
                        choice = int(choice) - 1
                        if 0 <= choice < len(depth_files):
                            selected_depth = depth_files[choice]
                            return selected_color, selected_depth
                        else:
                            print("无效的选择，请重新输入")
                    except ValueError:
                        print("请输入有效的数字")
    
    # 如果没有找到文件或用户想手动输入路径
    print("请手动输入图像文件路径:")
    while True:
        color_path = input("请输入彩色图像文件路径 (或输入 'q' 退出): ")
        if color_path.lower() == 'q':
            return None, None
        if os.path.exists(color_path):
            break
        else:
            print("文件不存在，请重新输入")
    
    while True:
        depth_path = input("请输入深度图像文件路径 (或输入 'q' 退出): ")
        if depth_path.lower() == 'q':
            return None, None
        if os.path.exists(depth_path):
            return color_path, depth_path
        else:
            print("文件不存在，请重新输入")

def main():
    """主函数 - 演示从已有图像中获取点深度值"""
    try:
        # 选择要分析的图像文件对
        color_path, depth_path = select_file_pair()
        if color_path is None or depth_path is None:
            print("退出程序")
            return
        
        # 加载彩色图像和深度图像
        color_image = load_color_image(color_path)
        depth_image = load_depth_image(depth_path)
        
        print(f"成功加载彩色图像: {color_path}")
        print(f"彩色图像尺寸: {color_image.shape}")
        
        print(f"成功加载深度图像: {depth_path}")
        print(f"深度图像尺寸: {depth_image.shape}")
        print(f"深度图像数据类型: {depth_image.dtype}")
        
        # 设置深度比例因子
        depth_scale = 0.001  # 默认比例因子，可根据实际情况调整
        if "meters" in depth_path:
            depth_scale = 1.0  # 如果是米级深度图，比例因子为1
        
        print(f"使用的深度比例因子: {depth_scale} (结果将以厘米显示)")
        print("进入点深度值选择模式...")
        print("请在弹出的窗口中操作")
        
        # 进入交互式点选择模式（在拼接图像中）
        interactive_select_point_inline(color_image, depth_image, depth_scale)
        
    except Exception as e:
        print(f"发生错误: {e}")

if __name__ == "__main__":
    main()