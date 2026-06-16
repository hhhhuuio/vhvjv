import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from sklearn.cluster import KMeans
from scipy.spatial import cKDTree
import threading

class ToneMappingApp:
    def __init__(self, root):
        self.root = root
        root.title("仿色色调映射工具 - 优化版")
        root.geometry("600x700")
        
        # 数据变量
        self.ref_path = tk.StringVar()
        self.target_path = tk.StringVar()
        self.out_path = tk.StringVar(value="output_map.png")
        self.bins_num = tk.IntVar(value=9)
        self.colors_per_layer = tk.IntVar(value=5)
        self.dither = tk.BooleanVar(value=True)
        self.sample_limit = tk.IntVar(value=5000)  # KMeans采样上限
        
        # 存储提取的颜色用于预览
        self.ref_colors_preview = None
        self.l_bins_preview = None
        
        # 构建UI
        self._build_ui()
        
    def _build_ui(self):
        # 文件选择区域
        frame_files = tk.LabelFrame(self.root, text="文件选择", padx=10, pady=5)
        frame_files.pack(fill="x", padx=10, pady=5)
        
        tk.Label(frame_files, text="参考图:").grid(row=0, column=0, sticky="e", padx=5, pady=5)
        tk.Entry(frame_files, textvariable=self.ref_path, width=45).grid(row=0, column=1, padx=5, pady=5)
        tk.Button(frame_files, text="浏览", command=self.select_ref).grid(row=0, column=2, padx=5)
        
        tk.Label(frame_files, text="目标图:").grid(row=1, column=0, sticky="e", padx=5, pady=5)
        tk.Entry(frame_files, textvariable=self.target_path, width=45).grid(row=1, column=1, padx=5, pady=5)
        tk.Button(frame_files, text="浏览", command=self.select_target).grid(row=1, column=2, padx=5)
        
        tk.Label(frame_files, text="输出路径:").grid(row=2, column=0, sticky="e", padx=5, pady=5)
        tk.Entry(frame_files, textvariable=self.out_path, width=45).grid(row=2, column=1, padx=5, pady=5)
        tk.Button(frame_files, text="保存为", command=self.select_out).grid(row=2, column=2, padx=5)
        
        # 参数设置区域
        frame_params = tk.LabelFrame(self.root, text="参数设置", padx=10, pady=5)
        frame_params.pack(fill="x", padx=10, pady=5)
        
        tk.Label(frame_params, text="明度阶数:").grid(row=0, column=0, sticky="e", padx=5, pady=5)
        tk.Scale(frame_params, from_=2, to=16, orient="horizontal", variable=self.bins_num).grid(row=0, column=1, sticky="we")
        
        tk.Label(frame_params, text="每阶颜色数:").grid(row=1, column=0, sticky="e", padx=5, pady=5)
        tk.Scale(frame_params, from_=1, to=20, orient="horizontal", variable=self.colors_per_layer).grid(row=1, column=1, sticky="we")
        
        tk.Label(frame_params, text="聚类采样上限:").grid(row=2, column=0, sticky="e", padx=5, pady=5)
        tk.Scale(frame_params, from_=1000, to=20000, orient="horizontal", variable=self.sample_limit).grid(row=2, column=1, sticky="we")
        
        tk.Checkbutton(frame_params, text="启用仿色抖动 (Floyd-Steinberg)", variable=self.dither).grid(row=3, column=1, sticky="w", pady=5)
        
        # 颜色预览区域
        frame_preview = tk.LabelFrame(self.root, text="参考色预览 (先提取后显示)", padx=10, pady=5)
        frame_preview.pack(fill="x", padx=10, pady=5)
        
        self.preview_canvas = tk.Canvas(frame_preview, height=80, bg="gray90")
        self.preview_canvas.pack(fill="x", expand=True)
        
        tk.Button(frame_preview, text="提取并预览参考色", command=self.preview_colors, bg="lightgreen").pack(pady=5)
        
        # 操作按钮
        frame_action = tk.Frame(self.root)
        frame_action.pack(fill="x", padx=10, pady=10)
        
        tk.Button(frame_action, text="生成映射图", command=self.run_mapping_thread, bg="lightblue", height=2, width=20).pack(pady=5)
        
        # 进度条
        self.progress = ttk.Progressbar(self.root, orient="horizontal", mode="determinate", maximum=100)
        self.progress.pack(fill="x", padx=10, pady=5)
        
        # 状态栏
        self.status = tk.Label(self.root, text="就绪", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status.pack(fill="x", padx=5, pady=5)
        
    def select_ref(self):
        path = filedialog.askopenfilename(filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp *.tiff")])
        if path:
            self.ref_path.set(path)
            
    def select_target(self):
        path = filedialog.askopenfilename(filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp *.tiff")])
        if path:
            self.target_path.set(path)
            
    def select_out(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")]
        )
        if path:
            self.out_path.set(path)
            
    def set_status(self, text):
        self.status.config(text=text)
        self.root.update_idletasks()
        
    def set_progress(self, value):
        self.progress.config(value=value)
        self.root.update_idletasks()
        
    def read_image_safe(self, path, name="图像"):
        """安全读取图像，返回RGB数组"""
        img = cv2.imread(path)
        if img is None:
            raise Exception(f"无法读取{name}: {path}")
        return img[:,:,::-1]  # BGR to RGB
        
    def rgb_to_lab(self, rgb):
        """RGB转LAB，返回float32数组"""
        # OpenCV的LAB转换: L[0,100], a/b映射到[0,255]存储
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        return lab
        
    def lab_to_rgb(self, lab):
        """LAB转RGB，安全处理数值范围"""
        # 确保LAB值在OpenCV有效范围内
        lab_clipped = np.clip(lab, [0, 0, 0], [255, 255, 255])
        return cv2.cvtColor(lab_clipped.astype(np.uint8), cv2.COLOR_LAB2RGB)
        
    def get_global_l_range(self, ref_lab, target_lab):
        """获取全局L值范围"""
        ref_L = ref_lab[:,:,0]
        tar_L = target_lab[:,:,0]
        L_min = min(np.min(ref_L), np.min(tar_L))
        L_max = max(np.max(ref_L), np.max(tar_L))
        # 留出边界余量
        L_min = max(0, L_min - 5)
        L_max = min(255, L_max + 5)  # OpenCV LAB中L存储为0-255
        return L_min, L_max
        
    def build_l_bins(self, L_min, L_max, n_bins):
        """构建明度分层边界"""
        edges = np.linspace(L_min, L_max, n_bins + 1)
        return [(edges[i], edges[i+1]) for i in range(n_bins)]
        
    def extract_layer_colors(self, lab_img, l_bins, n_colors, sample_limit):
        """提取每层的主色，使用采样优化性能"""
        L = lab_img[:,:,0]
        colors_per_layer = []
        
        for i, (low, high) in enumerate(l_bins):
            mask = (L >= low) & (L < high)
            pixels = lab_img[mask, 1:3]  # 只取ab通道
            
            if len(pixels) == 0:
                colors_per_layer.append(np.array([]))
                continue
                
            # 采样优化：如果像素太多，随机采样
            if len(pixels) > sample_limit:
                indices = np.random.choice(len(pixels), sample_limit, replace=False)
                pixels = pixels[indices]
                
            k = min(n_colors, len(pixels))
            if k <= 1:
                centers = np.mean(pixels, axis=0, keepdims=True)
            else:
                km = KMeans(n_clusters=k, random_state=0, n_init=10, max_iter=300)
                km.fit(pixels)
                centers = km.cluster_centers_
            colors_per_layer.append(centers)
            
        return colors_per_layer
        
    def fill_missing_layers(self, ref_colors, n_bins):
        """填充空层，使用线性插值"""
        filled = []
        for i, colors in enumerate(ref_colors):
            if len(colors) > 0:
                filled.append(colors)
                continue
                
            # 查找左右最近的有效层
            left_idx = i - 1
            right_idx = i + 1
            left_colors = None
            right_colors = None
            
            while left_idx >= 0 and len(ref_colors[left_idx]) == 0:
                left_idx -= 1
            if left_idx >= 0:
                left_colors = ref_colors[left_idx]
                
            while right_idx < n_bins and len(ref_colors[right_idx]) == 0:
                right_idx += 1
            if right_idx < n_bins:
                right_colors = ref_colors[right_idx]
                
            # 填充策略
            if left_colors is not None and right_colors is not None:
                # 两边都有，取左侧（或可以插值，但颜色插值复杂，这里取平均）
                n = min(len(left_colors), len(right_colors))
                merged = (left_colors[:n] + right_colors[:n]) / 2
                filled.append(merged)
            elif left_colors is not None:
                filled.append(left_colors.copy())
            elif right_colors is not None:
                filled.append(right_colors.copy())
            else:
                # 全部为空，使用中性灰
                filled.append(np.array([[128, 128]]))
                
        return filled
        
    def build_kdtrees(self, ref_colors, l_bins):
        """为每层构建KD-Tree加速最近邻搜索"""
        trees = []
        for colors in ref_colors:
            if len(colors) > 0:
                tree = cKDTree(colors)
            else:
                tree = None
            trees.append(tree)
        return trees
        
    def get_layer_indices(self, L_values, l_bins):
        """向量化获取每个像素所属的层索引"""
        indices = np.digitize(L_values, [b[0] for b in l_bins]) - 1
        indices = np.clip(indices, 0, len(l_bins) - 1)
        return indices
        
    def nearest_neighbor_map_fast(self, target_lab, ref_colors, l_bins):
        """向量化最近邻映射（使用KD-Tree）"""
        h, w = target_lab.shape[:2]
        result = target_lab.copy()
        L = target_lab[:,:,0]
        
        # 为每层构建KD-Tree
        trees = self.build_kdtrees(ref_colors, l_bins)
        
        # 获取每个像素的层索引
        layer_indices = self.get_layer_indices(L.flatten(), l_bins)
        
        # 按层批量处理
        for layer_idx in range(len(l_bins)):
            mask = layer_indices == layer_idx
            if not np.any(mask) or trees[layer_idx] is None:
                continue
                
            pixels_ab = target_lab.reshape(-1, 3)[mask, 1:3]
            _, nearest_idx = trees[layer_idx].query(pixels_ab)
            new_ab = ref_colors[layer_idx][nearest_idx]
            
            result.reshape(-1, 3)[mask, 1:3] = new_ab
            
        return result
        
    def floyd_steinberg_map_fast(self, target_lab, ref_colors, l_bins):
        """优化的Floyd-Steinberg抖动，限制误差在同层内扩散"""
        h, w = target_lab.shape[:2]
        result = target_lab.astype(np.float64).copy()
        
        # 预计算层索引矩阵
        L = result[:,:,0]
        layer_map = np.zeros((h, w), dtype=np.int32)
        for i, (low, high) in enumerate(l_bins):
            layer_map[(L >= low) & (L < high)] = i
            
        # 为每层构建KD-Tree
        trees = self.build_kdtrees(ref_colors, l_bins)
        
        # 误差扩散系数
        diffusion = [
            (0, 1, 7/16),
            (1, -1, 3/16),
            (1, 0, 5/16),
            (1, 1, 1/16)
        ]
        
        for y in range(h):
            for x in range(w):
                current_layer = layer_map[y, x]
                colors = ref_colors[current_layer]
                
                if len(colors) == 0 or trees[current_layer] is None:
                    continue
                    
                ab_orig = result[y, x, 1:3].copy()
                _, best = trees[current_layer].query(ab_orig)
                new_ab = colors[best]
                
                error = ab_orig - new_ab
                result[y, x, 1:3] = new_ab
                
                # 扩散误差，但只扩散到同层像素
                for dy, dx, coeff in diffusion:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w:
                        # 只扩散到同一明度层的像素
                        if layer_map[ny, nx] == current_layer:
                            result[ny, nx, 1:3] += error * coeff
                            
        # 裁剪到有效范围
        result[:,:,1:3] = np.clip(result[:,:,1:3], 0, 255)
        return result.astype(np.uint8)
        
    def preview_colors(self):
        """提取参考色并在画布上预览"""
        if not self.ref_path.get():
            messagebox.showerror("错误", "请先选择参考图")
            return
            
        try:
            self.set_status("正在提取参考色...")
            ref = self.read_image_safe(self.ref_path.get(), "参考图")
            ref_lab = self.rgb_to_lab(ref)
            
            L_min, L_max = self.get_global_l_range(ref_lab, ref_lab)
            l_bins = self.build_l_bins(L_min, L_max, self.bins_num.get())
            ref_colors_raw = self.extract_layer_colors(
                ref_lab, l_bins, self.colors_per_layer.get(), self.sample_limit.get()
            )
            ref_colors = self.fill_missing_layers(ref_colors_raw, self.bins_num.get())
            
            # 存储用于后续处理
            self.ref_colors_preview = ref_colors
            self.l_bins_preview = l_bins
            
            # 绘制预览
            self._draw_color_preview(ref_colors, l_bins)
            self.set_status("参考色提取完成")
            
        except Exception as e:
            self.set_status("提取失败")
            messagebox.showerror("错误", str(e))
            
    def _draw_color_preview(self, ref_colors, l_bins):
        """在画布上绘制颜色条"""
        self.preview_canvas.delete("all")
        canvas_width = self.preview_canvas.winfo_width()
        canvas_height = self.preview_canvas.winfo_height()
        
        if canvas_width < 10:
            canvas_width = 580
            
        n_layers = len(ref_colors)
        layer_width = canvas_width / n_layers
        
        for i, (colors, (low, high)) in enumerate(zip(ref_colors, l_bins)):
            x = i * layer_width
            n_colors = len(colors)
            
            if n_colors == 0:
                continue
                
            color_height = canvas_height / n_colors
            
            for j, ab in enumerate(colors):
                # 将LAB转回RGB用于显示
                lab_patch = np.array([[[(low + high) / 2, ab[0], ab[1]]]], dtype=np.float32)
                rgb_patch = self.lab_to_rgb(lab_patch)
                r, g, b = rgb_patch[0, 0]
                
                hex_color = f"#{int(r):02x}{int(g):02x}{int(b):02x}"
                y = j * color_height
                self.preview_canvas.create_rectangle(
                    x, y, x + layer_width - 2, y + color_height - 2,
                    fill=hex_color, outline="white"
                )
                
    def run_mapping_thread(self):
        """在后台线程运行映射，避免GUI卡死"""
        thread = threading.Thread(target=self.run_mapping)
        thread.daemon = True
        thread.start()
        
    def run_mapping(self):
        """主处理流程"""
        if not self.ref_path.get() or not self.target_path.get():
            messagebox.showerror("错误", "请选择参考图和目标图")
            return
            
        self.set_status("处理中...")
        self.set_progress(0)
        
        try:
            # 读取图像
            self.set_progress(5)
            ref = self.read_image_safe(self.ref_path.get(), "参考图")
            target = self.read_image_safe(self.target_path.get(), "目标图")
            
            self.set_progress(15)
            self.set_status("转换色彩空间...")
            ref_lab = self.rgb_to_lab(ref)
            target_lab = self.rgb_to_lab(target)
            
            # 获取范围并分阶
            self.set_progress(25)
            self.set_status("分析明度分布...")
            L_min, L_max = self.get_global_l_range(ref_lab, target_lab)
            l_bins = self.build_l_bins(L_min, L_max, self.bins_num.get())
            
            # 提取颜色（如果已有预览则复用，否则重新提取）
            self.set_progress(35)
            self.set_status("提取参考色...")
            if self.ref_colors_preview is not None and self.l_bins_preview is not None:
                # 检查参数是否变化
                ref_colors = self.ref_colors_preview
            else:
                ref_colors_raw = self.extract_layer_colors(
                    ref_lab, l_bins, self.colors_per_layer.get(), self.sample_limit.get()
                )
                ref_colors = self.fill_missing_layers(ref_colors_raw, self.bins_num.get())
                
            # 映射
            self.set_progress(60)
            if self.dither.get():
                self.set_status("应用仿色抖动映射...")
                result_lab = self.floyd_steinberg_map_fast(target_lab, ref_colors, l_bins)
            else:
                self.set_status("应用最近邻映射...")
                result_lab = self.nearest_neighbor_map_fast(target_lab, ref_colors, l_bins)
                
            # 转回RGB并保存
            self.set_progress(85)
            self.set_status("保存结果...")
            result_rgb = self.lab_to_rgb(result_lab)
            
            # 根据扩展名选择保存格式
            out_path = self.out_path.get()
            if out_path.lower().endswith('.png'):
                cv2.imwrite(out_path, result_rgb[:,:,::-1])
            else:
                # JPEG默认质量95
                cv2.imwrite(out_path, result_rgb[:,:,::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
                
            self.set_progress(100)
            self.set_status(f"完成！保存至 {out_path}")
            self.root.after(0, lambda: messagebox.showinfo("成功", f"映射图已生成:\n{out_path}"))
            
        except Exception as e:
            self.set_progress(0)
            self.set_status("出错")
            self.root.after(0, lambda: messagebox.showerror("错误", str(e)))
            
if __name__ == "__main__":
    root = tk.Tk()
    app = ToneMappingApp(root)
    root.mainloop()
