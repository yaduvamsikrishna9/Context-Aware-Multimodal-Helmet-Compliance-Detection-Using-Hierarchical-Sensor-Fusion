import cv2
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from ultralytics import YOLO


class AdvancedVideoGUI:
    def __init__(self, window, window_title, model_path='best.pt'):
        """
        Initializes the optimized GUI application with segmented frames and constrained rendering.
        """
        self.window = window
        self.window.title(window_title)
        self.window.geometry("900x750")  # Set minimum window dimensions
        self.window.minsize(800, 600)

        # 1. Model Initialization
        try:
            self.model = YOLO(model_path)
            self.status_text = "System Ready. Model loaded successfully."
        except Exception as e:
            messagebox.showerror("Model Error", f"Failed to load weights: {e}")
            self.window.destroy()
            return

        self.cap = None
        self.delay = 15
        self.max_display_height = 600

        # 2. UI Segmentation: Video Frame (Top)
        self.video_frame = tk.Frame(window, bg="black", width=800, height=600)
        self.video_frame.pack(pady=10, padx=10, expand=True)
        self.video_frame.pack_propagate(False)  # Prevent frame from shrinking to label size

        self.video_label = tk.Label(self.video_frame, bg="black")
        self.video_label.place(relx=0.5, rely=0.5, anchor="center")

        # 3. UI Segmentation: Control Panel (Middle)
        self.control_frame = tk.Frame(window)
        self.control_frame.pack(pady=10)

        self.btn_upload = tk.Button(self.control_frame, text="Load Video", command=self.open_file, width=15)
        self.btn_upload.pack(side=tk.LEFT, padx=10)

        self.btn_stop = tk.Button(self.control_frame, text="Stop Stream", command=self.stop_video, width=15,
                                  state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=10)

        self.btn_quit = tk.Button(self.control_frame, text="Exit", command=self.close_app, width=15, bg="#ff4c4c",
                                  fg="white")
        self.btn_quit.pack(side=tk.LEFT, padx=10)

        # 4. UI Segmentation: Status Bar (Bottom)
        self.status_label = tk.Label(window, text=self.status_text, bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)

    def open_file(self):
        """
        Invokes file dialog and initializes the stream processing sequence.
        """
        file_path = filedialog.askopenfilename(
            title="Select Video",
            filetypes=[("Video Files", "*.mp4 *.avi *.mkv *.mov")]
        )

        if file_path:
            self.stop_video()  # Clear existing streams
            self.cap = cv2.VideoCapture(file_path)

            if not self.cap.isOpened():
                self.update_status("Error: Cannot initialize video stream.")
                return

            self.btn_stop.config(state=tk.NORMAL)
            self.update_status(f"Processing: {file_path.split('/')[-1]}")
            self.update_frame()

    def update_frame(self):
        """
        Captures, resizes, infers, and renders frames while preserving memory constraints.
        """
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()

            if ret:
                # Execute YOLOv8 inference
                results = self.model.predict(source=frame, conf=0.5, verbose=False)
                annotated_frame = results[0].plot()

                # Dimensional Constraint Enforcement
                h, w, _ = annotated_frame.shape
                if h > self.max_display_height:
                    scaling_factor = self.max_display_height / h
                    new_w = int(w * scaling_factor)
                    annotated_frame = cv2.resize(annotated_frame, (new_w, self.max_display_height))

                # Color Space Translation (BGR to RGB)
                rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)

                # Render to GUI
                pil_image = Image.fromarray(rgb_frame)
                imgtk = ImageTk.PhotoImage(image=pil_image)

                self.video_label.imgtk = imgtk
                self.video_label.configure(image=imgtk)

                self.window.after(self.delay, self.update_frame)
            else:
                self.stop_video()
                self.update_status("Video playback complete.")

    def stop_video(self):
        """
        Safely halts video processing and clears the display buffer.
        """
        if self.cap and self.cap.isOpened():
            self.cap.release()
        self.video_label.configure(image='')
        self.btn_stop.config(state=tk.DISABLED)
        self.update_status("Stream stopped. Awaiting input.")

    def update_status(self, text):
        """Updates the lower status bar text."""
        self.status_label.config(text=text)

    def close_app(self):
        """Releases hardware resources and destroys the application instance."""
        self.stop_video()
        self.window.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    app = AdvancedVideoGUI(root, "Detection Application Engine v2.0")
    root.mainloop()