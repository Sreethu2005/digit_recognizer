# gui_digit_recognizer.py - Fixed in-memory canvas + continuous drawing (No DPI scaling bugs)
import tkinter as tk
from PIL import Image, ImageDraw, ImageOps, ImageFilter
import numpy as np
import os
from tensorflow.keras.models import load_model

MODEL_PATH = "models/mnist_cnn.h5"

# ==============================
# Preprocessing function
# ==============================
def preprocess_image_for_mnist(pil_img):
    """
    Takes a PIL Image (from canvas) and returns a (1,28,28,1) numpy array normalized [0,1].
    """
    img = pil_img.convert('L')         # grayscale
    img = ImageOps.invert(img)         # make digit white, background black
    img = img.filter(ImageFilter.MaxFilter(3)) # thicken lines slightly for MNIST scale

    arr = np.array(img)
    thresh = 50
    mask = arr > thresh
    if mask.sum() == 0:
        return None

    # Crop bounding box of drawn digit
    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    cropped = img.crop((x0, y0, x1, y1))

    # Resize proportionally into 20x20 box (standard MNIST format)
    max_side = max(cropped.size)
    scale = 20.0 / max_side
    new_w = max(1, int(round(cropped.size[0] * scale)))
    new_h = max(1, int(round(cropped.size[1] * scale)))

    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    # Center into 28x28 image
    new_img = Image.new('L', (28, 28), color=0)
    left = (28 - new_w) // 2
    top = (28 - new_h) // 2
    new_img.paste(resized, (left, top))

    arr_final = np.array(new_img).astype('float32') / 255.0
    arr_final = arr_final.reshape(1, 28, 28, 1)
    return arr_final

# ==============================
# Tkinter App
# ==============================
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Digit Recognizer")
        self.geometry("350x420")
        self.resizable(False, False)

        # In-memory PIL image to avoid screen-grab / DPI scaling issues
        self.image = Image.new("L", (280, 280), color=255)
        self.draw_img = ImageDraw.Draw(self.image)
        self.last_x = None
        self.last_y = None

        self.canvas = tk.Canvas(self, width=280, height=280, bg="white", cursor="cross")
        self.canvas.grid(row=0, column=0, columnspan=3, padx=10, pady=10)
        
        # Smooth drawing bindings
        self.canvas.bind("<Button-1>", self.start_draw)
        self.canvas.bind("<B1-Motion>", self.draw)
        self.canvas.bind("<ButtonRelease-1>", self.stop_draw)

        self.label = tk.Label(self, text="Draw a digit and click Predict", font=("Helvetica", 13, "bold"))
        self.label.grid(row=1, column=0, columnspan=3, pady=5)

        self.predict_btn = tk.Button(self, text="Predict", font=("Helvetica", 10, "bold"), width=8, command=self.classify_handwriting)
        self.predict_btn.grid(row=2, column=0, pady=10)

        self.clear_btn = tk.Button(self, text="Clear", font=("Helvetica", 10), width=8, command=self.clear)
        self.clear_btn.grid(row=2, column=1, pady=10)

        self.quit_btn = tk.Button(self, text="Quit", font=("Helvetica", 10), width=8, command=self.destroy)
        self.quit_btn.grid(row=2, column=2, pady=10)

        if os.path.exists(MODEL_PATH):
            self.model = load_model(MODEL_PATH)
        else:
            self.label.configure(text="Model not found. Train first!")

    def start_draw(self, event):
        self.last_x = event.x
        self.last_y = event.y
        r = 8
        self.canvas.create_oval(event.x - r, event.y - r, event.x + r, event.y + r, fill="black", outline="black")
        self.draw_img.ellipse([event.x - r, event.y - r, event.x + r, event.y + r], fill=0)

    def draw(self, event):
        r = 8
        if self.last_x is not None and self.last_y is not None:
            self.canvas.create_line(
                self.last_x, self.last_y, event.x, event.y,
                width=16, fill="black", capstyle=tk.ROUND, smooth=True
            )
            self.draw_img.line(
                [self.last_x, self.last_y, event.x, event.y],
                fill=0, width=16
            )
        self.canvas.create_oval(event.x - r, event.y - r, event.x + r, event.y + r, fill="black", outline="black")
        self.draw_img.ellipse([event.x - r, event.y - r, event.x + r, event.y + r], fill=0)
        self.last_x = event.x
        self.last_y = event.y

    def stop_draw(self, event):
        self.last_x = None
        self.last_y = None

    def clear(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (280, 280), color=255)
        self.draw_img = ImageDraw.Draw(self.image)
        self.last_x = None
        self.last_y = None
        self.label.configure(text="Draw a digit and click Predict")

    def classify_handwriting(self):
        processed = preprocess_image_for_mnist(self.image)
        if processed is None:
            self.label.configure(text="Draw a digit first")
            return

        pred = self.model.predict(processed)
        digit = np.argmax(pred)
        prob = np.max(pred)
        self.label.configure(text=f"Prediction: {digit} ({prob*100:.2f}%)")

if __name__ == "__main__":
    app = App()
    app.mainloop()

