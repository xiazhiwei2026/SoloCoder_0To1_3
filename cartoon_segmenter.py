import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk

class CartoonImageSegmenter:
    def __init__(self, root):
        self.root = root
        self.root.title("卡通图像分割工具")
        self.root.geometry("1000x700")
        self.root.resizable(True, True)

        self.image_path = None
        self.original_image = None
        self.display_image = None
        self.segmented_image = None
        self.k_value = 3
        self.selected_points = []
        self.is_selecting_points = False

        self.colors = [
            (255, 0, 0),    # 红色
            (0, 255, 0),    # 绿色
            (0, 0, 255),    # 蓝色
            (255, 255, 0),  # 黄色
            (255, 0, 255),  # 洋红
            (0, 255, 255),  # 青色
            (255, 165, 0),  # 橙色
            (128, 0, 128),  # 紫色
            (0, 128, 0),    # 深绿
            (255, 192, 203) # 粉色
        ]

        self.setup_ui()

    def setup_ui(self):
        control_frame = tk.Frame(self.root, padx=10, pady=10)
        control_frame.pack(side=tk.TOP, fill=tk.X)

        self.load_button = tk.Button(
            control_frame, text="加载图像", command=self.load_image,
            width=12, font=('Arial', 10)
        )
        self.load_button.pack(side=tk.LEFT, padx=5)

        tk.Label(control_frame, text="K值:", font=('Arial', 10)).pack(side=tk.LEFT, padx=(20, 5))

        self.k_slider = tk.Scale(
            control_frame, from_=2, to=10, orient=tk.HORIZONTAL,
            command=self.update_k_value, length=150, font=('Arial', 10)
        )
        self.k_slider.set(3)
        self.k_slider.pack(side=tk.LEFT, padx=5)

        self.select_points_button = tk.Button(
            control_frame, text="选点", command=self.start_selecting_points,
            width=12, font=('Arial', 10), state=tk.DISABLED
        )
        self.select_points_button.pack(side=tk.LEFT, padx=5)

        self.segment_button = tk.Button(
            control_frame, text="分割图像", command=self.segment_image,
            width=12, font=('Arial', 10), state=tk.DISABLED
        )
        self.segment_button.pack(side=tk.LEFT, padx=5)

        self.reset_button = tk.Button(
            control_frame, text="重置", command=self.reset,
            width=12, font=('Arial', 10), state=tk.DISABLED
        )
        self.reset_button.pack(side=tk.LEFT, padx=5)

        info_frame = tk.Frame(self.root, padx=10, pady=5)
        info_frame.pack(side=tk.TOP, fill=tk.X)

        self.info_label = tk.Label(
            info_frame, text="请先加载图像",
            font=('Arial', 10), fg='blue'
        )
        self.info_label.pack(side=tk.LEFT)

        self.status_label = tk.Label(
            info_frame, text="",
            font=('Arial', 10), fg='green'
        )
        self.status_label.pack(side=tk.RIGHT)

        self.image_canvas = tk.Canvas(self.root, bg='gray')
        self.image_canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.image_canvas.bind('<Button-1>', self.on_canvas_click)

    def load_image(self):
        file_path = filedialog.askopenfilename(
            title="选择图像",
            filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp *.gif"), ("所有文件", "*.*")]
        )

        if file_path:
            try:
                self.image_path = file_path
                self.original_image = cv2.imread(file_path)
                self.original_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
                self.display_image = self.original_image.copy()
                self.segmented_image = None
                self.selected_points = []

                self.show_image_on_canvas(self.display_image)

                self.select_points_button.config(state=tk.NORMAL)
                self.reset_button.config(state=tk.NORMAL)
                self.info_label.config(text=f"已加载图像，当前K值: {self.k_value}")
                self.status_label.config(text="")

            except Exception as e:
                messagebox.showerror("错误", f"无法加载图像: {str(e)}")

    def show_image_on_canvas(self, image):
        canvas_width = self.image_canvas.winfo_width()
        canvas_height = self.image_canvas.winfo_height()

        if canvas_width < 10 or canvas_height < 10:
            canvas_width = 800
            canvas_height = 500

        img_height, img_width = image.shape[:2]

        scale = min(canvas_width / img_width, canvas_height / img_height)
        new_width = int(img_width * scale)
        new_height = int(img_height * scale)

        resized_image = cv2.resize(image, (new_width, new_height))
        pil_image = Image.fromarray(resized_image)
        self.tk_image = ImageTk.PhotoImage(pil_image)

        self.image_canvas.delete("all")
        x_offset = (canvas_width - new_width) // 2
        y_offset = (canvas_height - new_height) // 2
        self.image_canvas.create_image(x_offset, y_offset, anchor=tk.NW, image=self.tk_image)

        self.image_canvas.x_offset = x_offset
        self.image_canvas.y_offset = y_offset
        self.image_canvas.scale = scale

    def update_k_value(self, value):
        self.k_value = int(value)
        if self.original_image is not None:
            self.info_label.config(text=f"已加载图像，当前K值: {self.k_value}")

    def start_selecting_points(self):
        if self.original_image is None:
            messagebox.showwarning("警告", "请先加载图像")
            return

        self.is_selecting_points = True
        self.selected_points = []
        self.display_image = self.original_image.copy()
        self.show_image_on_canvas(self.display_image)
        self.info_label.config(text=f"请在图像上选择 {self.k_value} 个点 (已选: 0/{self.k_value})")
        self.segment_button.config(state=tk.DISABLED)

    def on_canvas_click(self, event):
        if not self.is_selecting_points or self.original_image is None:
            return

        if len(self.selected_points) >= self.k_value:
            return

        x_canvas = event.x
        y_canvas = event.y

        x_offset = self.image_canvas.x_offset
        y_offset = self.image_canvas.y_offset
        scale = self.image_canvas.scale

        img_x = int((x_canvas - x_offset) / scale)
        img_y = int((y_canvas - y_offset) / scale)

        img_height, img_width = self.original_image.shape[:2]
        if 0 <= img_x < img_width and 0 <= img_y < img_height:
            self.selected_points.append((img_x, img_y))

            color = self.colors[len(self.selected_points) - 1]
            cv2.circle(self.display_image, (img_x, img_y), 10, color, -1)
            cv2.putText(
                self.display_image, str(len(self.selected_points)),
                (img_x + 15, img_y + 5), cv2.FONT_HERSHEY_SIMPLEX,
                1, color, 2
            )

            self.show_image_on_canvas(self.display_image)
            self.info_label.config(
                text=f"请在图像上选择 {self.k_value} 个点 (已选: {len(self.selected_points)}/{self.k_value})"
            )

            if len(self.selected_points) == self.k_value:
                self.is_selecting_points = False
                self.segment_button.config(state=tk.NORMAL)
                self.info_label.config(
                    text=f"已选择 {self.k_value} 个点，点击'分割图像'开始分割"
                )
                self.status_label.config(text="准备就绪")

    def segment_image(self):
        if self.original_image is None:
            messagebox.showwarning("警告", "请先加载图像")
            return

        if len(self.selected_points) != self.k_value:
            messagebox.showwarning("警告", f"请先选择 {self.k_value} 个点")
            return

        try:
            self.status_label.config(text="正在分割...")
            self.root.update()

            segmented = self.perform_kmeans_segmentation()

            self.segmented_image = segmented
            self.show_image_on_canvas(self.segmented_image)
            self.info_label.config(text=f"图像分割完成，K值: {self.k_value}")
            self.status_label.config(text="分割成功")

        except Exception as e:
            messagebox.showerror("错误", f"分割过程中出错: {str(e)}")
            self.status_label.config(text="")

    def perform_kmeans_segmentation(self):
        img = self.original_image.astype(np.float32)
        pixels = img.reshape((-1, 3))

        initial_centers = []
        for point in self.selected_points:
            x, y = point
            initial_centers.append(img[y, x])
        initial_centers = np.array(initial_centers, dtype=np.float32)

        labels, centers = self.kmeans_manual(pixels, self.k_value, initial_centers)

        labels = labels.flatten()
        colored_image = np.zeros_like(pixels)

        for i in range(self.k_value):
            mask = (labels == i)
            color = np.array(self.colors[i % len(self.colors)], dtype=np.float32)
            colored_image[mask] = color

        colored_image = colored_image.reshape(img.shape).astype(np.uint8)

        return colored_image

    def kmeans_manual(self, data, k, initial_centers, max_iterations=100, tolerance=1e-4):
        centers = initial_centers.copy()
        n_samples = data.shape[0]
        labels = np.zeros(n_samples, dtype=np.int32)

        for iteration in range(max_iterations):
            old_centers = centers.copy()

            for i in range(n_samples):
                distances = np.linalg.norm(data[i] - centers, axis=1)
                labels[i] = np.argmin(distances)

            for j in range(k):
                cluster_points = data[labels == j]
                if len(cluster_points) > 0:
                    centers[j] = np.mean(cluster_points, axis=0)

            if np.linalg.norm(centers - old_centers) < tolerance:
                break

        return labels, centers

    def reset(self):
        self.original_image = None
        self.display_image = None
        self.segmented_image = None
        self.image_path = None
        self.selected_points = []
        self.is_selecting_points = False

        self.image_canvas.delete("all")
        self.select_points_button.config(state=tk.DISABLED)
        self.segment_button.config(state=tk.DISABLED)
        self.reset_button.config(state=tk.DISABLED)
        self.info_label.config(text="请先加载图像")
        self.status_label.config(text="")

def main():
    root = tk.Tk()
    app = CartoonImageSegmenter(root)
    root.mainloop()

if __name__ == "__main__":
    main()