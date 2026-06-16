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
        root.title("仿色色调映射工具 - v3 亮度匹配版")
        root.geometry("650x800")
        
        self.ref_path = tk.StringVar()
        self.target_path = tk.StringVar()
        self.out_path = tk.StringVar(value="output_map.png")
        self.bins_num = tk.IntVar(value=9)
        self.colors_per_layer = tk.IntVar(value=5)
        self.dither = tk.BooleanVar(value=True)
        self.sample_limit = tk.IntVar(value=5000)
        # 新增：亮度匹配强度（0=只换色，1=完全匹配参考亮度）
        self.l_match = tk.DoubleVar(value=0.5)
        
        self.ref_colors_preview = None
        self.l_bins_preview = None
        
        self._build_ui()
        
    def _build_ui(self):
        # 文件选择
        frame_files = tk.LabelFrame(self.root, text="文件选择", padx=10, pady=5)
        frame_files.pack(fill="x", padx=10, pady=5)
        
        for i, (label, var, cmd) in enumerate([
            ("参考图:", self.ref_path, self.select_ref),
            ("目标图:", self.target_path, self.select_target),
            ("输出路径:", self.out_path, self.select_out)
        ]):
            tk.Label(frame_files, text=label).grid(row=i, column=0, sticky="e", padx=5, pady=5)
            tk.Entry(frame_files, textvariable=var, width=45).grid(row=i, column=1, padx=5, pady=5)
            tk.Button(frame_files, text="浏览", command=cmd).grid(row=i, column=2, padx=5)
        
        # 参数设置
        frame_params = tk.LabelFrame(self.root, text="参数设置", padx=10, pady=5)
        frame_params.pack(fill="x", padx=10, pady=5)
        
        params = [
            ("明度阶数:", self.bins_num, 2, 16),
            ("每阶颜色数:", self.colors_per_layer, 1, 20),
            ("聚类采样上限:", self.sample_limit, 1000, 20000),
            ("亮度匹配强度:", self.l_match, 0.0, 1.0),
        ]
        for i, (label, var, from_, to) in enumerate(params):
            tk.Label(frame_params, text=label).grid(row=i, column=0, sticky="e", padx=5, pady=5)
            res = 1 if isinstance(from_, int) else 0.1
            tk.Scale(frame_params, from_=from_, to=to, orient="horizontal", 
                    variable=var, resolution=res).grid(row=i, column=1, sticky="we", padx=5)
        
        tk.Checkbutton(frame_params, text="启用仿色抖动 (Floyd-Steinberg)", 
                      variable=self.dither).grid(row=4, column=1, sticky="w", pady=5)
        
        # 颜色预览
        frame_preview = tk.LabelFrame(self.root, text="参考色预览", padx=10, pady=5)
        frame_preview.pack(fill="x", padx=10, pady=5)
        self.preview_canvas = tk.Canvas(frame_preview, height=100, bg="gray90")
        self.preview_canvas.pack(fill="x", expand=True)
        tk.Button(frame_preview, text="提取并预览参考色", command=self.preview_colors, 
                 bg="lightgreen").pack(pady=5)
        
        # 操作
        frame_action = tk.Frame(self.root)
        frame_action.pack(fill="x", padx=10, pady=10)
        tk.Button(frame_action, text="生成映射图", command=self.run_mapping_thread, 
                 bg="lightblue", height=2, width=20).pack(pady=5)
        
        self.progress = ttk.Progressbar(self.root, orient="horizontal", mode="determinate", maximum=100)
        self.progress.pack(fill="x", padx=10, pady=5)
        
        self.status = tk.Label(self.root, text="就绪", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status.pack(fill="x", padx=5, pady=5)
        
    def select_ref(self):
        path = filedialog.askopenfilename(filetypes=[("图像", "*.jpg *.jpeg *.png *.bmp *.tiff")])
        if path: self.ref_path.set(path)
        
    def select_target(self):
        path = filedialog.askopenfilename(filetypes=[("图像", "*.jpg *.jpeg *.png *.bmp *.tiff")])
        if path: self.target_path.set(path)
        
    def select_out(self):
        path = filedialog.asksaveasfilename(defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")])
        if path: self.out_path.set(path)
        
    def set_status(self, text):
        self.status.config(text=text)
        self.root.update_idletasks()
        
    def set_progress(self, value):
        self.progress.config(value=value)
        self.root.update_idletasks()
        
    def read_image_safe(self, path, name="图像"):
        img = cv2.imread(path)
        if img is None:
            raise Exception(f"无法读取{name}: {path}")
        return img[:,:,::-1]
    
    def rgb_to_lab(self, rgb):
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    
    def lab_to_rgb(self, lab):
        # 修复：先 clip 再转 uint8，避免负数环绕
        lab_clip = np.clip(lab, 0, 255)
        return cv2.cvtColor(lab_clip.astype(np.uint8), cv2.COLOR_LAB2RGB)
    
    def histogram_match_l(self, target_l, ref_l, strength=0.3):
        """亮度直方图匹配：让目标图亮度分布向参考图靠拢"""
        if strength <= 0:
            return target_l
            
        target_flat = target_l.flatten()
        ref_flat = ref_l.flatten()
        target_sorted = np.sort(target_flat)
        ref_sorted = np.sort(ref_flat)
        
        # 创建查找表
        lut = np.interp(np.arange(256), 
                       np.linspace(0, 255, len(target_sorted)), 
                       ref_sorted)
        
        matched = lut[target_l.astype(np.uint8)].astype(np.float32)
        result = target_l * (1 - strength) + matched * strength
        return np.clip(result, 0, 255)
    
    def build_l_bins(self, L_min, L_max, n_bins):
        edges = np.linspace(L_min, L_max, n_bins + 1)
        return [(edges[i], edges[i+1]) for i in range(n_bins)]
    
    def extract_layer_colors(self, lab_img, l_bins, n_colors, sample_limit):
        L = lab_img[:,:,0]
        colors_per_layer = []
        for low, high in l_bins:
            mask = (L >= low) & (L < high)
            pixels = lab_img[mask, 1:3]
            if len(pixels) == 0:
                colors_per_layer.append(np.array([]))
                continue
            if len(pixels) > sample_limit:
                pixels = pixels[np.random.choice(len(pixels), sample_limit, replace=False)]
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
        filled = []
        for i, colors in enumerate(ref_colors):
            if len(colors) > 0:
                filled.append(colors)
                continue
            left = i - 1
            while left >= 0 and len(ref_colors[left]) == 0:
                left -= 1
            right = i + 1
            while right < n_bins and len(ref_colors[right]) == 0:
                right += 1
            if left >= 0 and right < n_bins:
                n = min(len(ref_colors[left]), len(ref_colors[right]))
                merged = (ref_colors[left][:n] + ref_colors[right][:n]) / 2
                filled.append(merged)
            elif left >= 0:
                filled.append(ref_colors[left].copy())
            elif right < n_bins:
                filled.append(ref_colors[right].copy())
            else:
                filled.append(np.array([[128, 128]]))
        return filled
    
    def build_kdtrees(self, ref_colors):
        return [cKDTree(c) if len(c) > 0 else None for c in ref_colors]
    
    def nearest_neighbor_map_fast(self, target_lab, ref_colors, l_bins_ref):
        """向量化最近邻映射"""
        h, w = target_lab.shape[:2]
        result = target_lab.copy()
        L = target_lab[:,:,0]
        trees = self.build_kdtrees(ref_colors)
        
        for layer_idx, (low, high) in enumerate(l_bins_ref):
            if trees[layer_idx] is None:
                continue
            mask = (L >= low) & (L < high)
            if not np.any(mask):
                continue
            pixels_ab = target_lab[mask, 1:3]
            _, nearest_idx = trees[layer_idx].query(pixels_ab)
            new_ab = ref_colors[layer_idx][nearest_idx]
            result[mask, 1:3] = new_ab
        return result
    
    def floyd_steinberg_map_fast(self, target_lab, ref_colors, l_bins_ref):
        """优化的Floyd-Steinberg抖动，限制误差在同层内扩散"""
        h, w = target_lab.shape[:2]
        result = target_lab.astype(np.float64).copy()
        trees = self.build_kdtrees(ref_colors)
        
        # 预计算层索引
        L = result[:,:,0]
        layer_map = np.zeros((h, w), dtype=np.int32)
        for i, (low, high) in enumerate(l_bins_ref):
            layer_map[(L >= low) & (L < high)] = i
            
        diffusion = [(0, 1, 7/16), (1, -1, 3/16), (1, 0, 5/16), (1, 1, 1/16)]
        
        for y in range(h):
            for x in range(w):
                layer_idx = layer_map[y, x]
                colors = ref_colors[layer_idx]
                if len(colors) == 0 or trees[layer_idx] is None:
                    continue
                ab_orig = result[y, x, 1:3].copy()
                _, best = trees[layer_idx].query(ab_orig)
                new_ab = colors[best]
                error = ab_orig - new_ab
                result[y, x, 1:3] = new_ab
                for dy, dx, coeff in diffusion:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and layer_map[ny, nx] == layer_idx:
                        result[ny, nx, 1:3] += error * coeff
                        
        result[:,:,1:3] = np.clip(result[:,:,1:3], 0, 255)
        return result.astype(np.uint8)
    
    def preview_colors(self):
        if not self.ref_path.get():
            messagebox.showerror("错误", "请先选择参考图")
            return
        try:
            self.set_status("提取参考色...")
            ref = self.read_image_safe(self.ref_path.get(), "参考图")
            ref_lab = self.rgb_to_lab(ref)
            L_min, L_max = np.min(ref_lab[:,:,0]), np.max(ref_lab[:,:,0])
            l_bins = self.build_l_bins(L_min, L_max, self.bins_num.get())
            ref_colors_raw = self.extract_layer_colors(ref_lab, l_bins, 
                self.colors_per_layer.get(), self.sample_limit.get())
            ref_colors = self.fill_missing_layers(ref_colors_raw, self.bins_num.get())
            self.ref_colors_preview = ref_colors
            self.l_bins_preview = l_bins
            self._draw_color_preview(ref_colors, l_bins)
            self.set_status("参考色提取完成")
        except Exception as e:
            self.set_status("提取失败")
            messagebox.showerror("错误", str(e))
    
    def _draw_color_preview(self, ref_colors, l_bins):
        self.preview_canvas.delete("all")
        cw = max(self.preview_canvas.winfo_width(), 600)
        ch = 100
        n = len(ref_colors)
        lw = cw / n
        for i, (colors, (low, high)) in enumerate(zip(ref_colors, l_bins)):
            x = i * lw
            nc = len(colors)
            if nc == 0: continue
            ch_each = ch / nc
            for j, ab in enumerate(colors):
                lab = np.array([[[(low+high)/2, ab[0], ab[1]]]], dtype=np.float32)
                rgb = self.lab_to_rgb(lab)[0,0]
                hex_c = f"#{int(rgb[0]):02x}{int(rgb[1]):02x}{int(rgb[2]):02x}"
                self.preview_canvas.create_rectangle(
                    x, j*ch_each, x+lw-2, (j+1)*ch_each-2,
                    fill=hex_c, outline="white"
                )
    
    def run_mapping_thread(self):
        threading.Thread(target=self.run_mapping, daemon=True).start()
    
    def run_mapping(self):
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
            
            # 亮度直方图匹配（关键修复！）
            self.set_progress(25)
            l_strength = self.l_match.get()
            if l_strength > 0:
                self.set_status(f"亮度匹配 (强度{l_strength})...")
                target_lab[:,:,0] = self.histogram_match_l(
                    target_lab[:,:,0], ref_lab[:,:,0], l_strength
                )
            
            # 使用参考图的亮度范围建立分层
            self.set_progress(35)
            self.set_status("分析明度分布...")
            ref_L_min, ref_L_max = np.min(ref_lab[:,:,0]), np.max(ref_lab[:,:,0])
            l_bins_ref = self.build_l_bins(ref_L_min, ref_L_max, self.bins_num.get())
            
            # 提取颜色
            self.set_progress(45)
            self.set_status("提取参考色...")
            if self.ref_colors_preview is not None and self.l_bins_preview is not None:
                ref_colors = self.ref_colors_preview
                l_bins_ref = self.l_bins_preview
            else:
                ref_colors_raw = self.extract_layer_colors(ref_lab, l_bins_ref,
                    self.colors_per_layer.get(), self.sample_limit.get())
                ref_colors = self.fill_missing_layers(ref_colors_raw, self.bins_num.get())
            
            # 映射
            self.set_progress(60)
            if self.dither.get():
                self.set_status("仿色抖动映射...")
                result_lab = self.floyd_steinberg_map_fast(target_lab, ref_colors, l_bins_ref)
            else:
                self.set_status("最近邻映射...")
                result_lab = self.nearest_neighbor_map_fast(target_lab, ref_colors, l_bins_ref)
            
            # 保存
            self.set_progress(85)
            self.set_status("保存结果...")
            result_rgb = self.lab_to_rgb(result_lab)
            
            out_path = self.out_path.get()
            if out_path.lower().endswith('.png'):
                cv2.imwrite(out_path, result_rgb[:,:,::-1])
            else:
                cv2.imwrite(out_path, result_rgb[:,:,::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])
            
            self.set_progress(100)
            self.set_status(f"完成！保存至 {out_path}")
            out_path_final = out_path
            self.root.after(0, lambda p=out_path_final: messagebox.showinfo("成功", f"映射图已生成:\n{p}"))
        except Exception as e:
            self.set_progress(0)
            error_msg = str(e)
            self.root.after(0, lambda msg=error_msg: messagebox.showerror("错误", msg))
            self.root.after(0, lambda: messagebox.showerror("错误", str(e)))

if __name__ == "__main__":
    root = tk.Tk()
    app = ToneMappingApp(root)
    root.mainloop()
