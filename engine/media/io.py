"""
Provides tools for reading video frames via OpenCV and safely loading or manipulating media images.
"""

import skia
from engine.core.surface import Surface

try:
    import cv2
except ImportError:
    cv2 = None

__all__ = ["MediaTools", "VideoReader"]


class VideoReader:
    """
    A utility class for seamlessly reading frames from video files (mp4, mov, etc) 
    and converting them into Skia surfaces. Uses OpenCV under the hood for 
    maximum performance.
    """
    def __init__(self, path):
        """Initializes video capture and reads stream metadata (fps, dimensions, frame count)."""
        if cv2 is None:
            raise ImportError("OpenCV is required to read video files. Run 'pip install opencv-python'")
            
        self.path = path
        self.cap = cv2.VideoCapture(path)
        
        if not self.cap.isOpened():
            print(f"Warning: Could not open video file at '{path}'")
            self.fps = 30
            self.total_frames = 0
            self.width = 1920
            self.height = 1080
        else:
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            if self.fps == 0:
                self.fps = 30
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
    def get_frame(self, frame_idx):
        """
        Retrieves a specific frame by index as a Surface.
        Returns a black surface if the frame cannot be read.
        """
        if not self.cap.isOpened() or frame_idx >= self.total_frames:
            surf = Surface(self.width, self.height, transparent=True)
            surf.fill((0, 0, 0))
            return surf
            
        # Optimization: Only set position if we're not already at the next frame
        current_pos = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        if current_pos != frame_idx:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            
        ret, frame = self.cap.read()
        if not ret:
            surf = Surface(self.width, self.height, transparent=True)
            surf.fill((0, 0, 0))
            return surf
            
        # OpenCV reads in BGR. Convert to RGBA for Skia
        frame_rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
        return Surface.from_numpy(frame_rgba)
        
    def get_frame_at_time(self, time_sec):
        """
        Retrieves a Surface frame for the exact given time in seconds.
        """
        idx = int(time_sec * self.fps)
        return self.get_frame(idx)
        
    def close(self):
        """Releases the video capture resource."""
        if self.cap.isOpened():
            self.cap.release()

class MediaTools:
    """Static utility helpers for safe image loading, resizing, and circular masking."""

    @staticmethod
    def get_circular_image(img: Surface, size, scale: float = 1.0) -> Surface:
        """
        Scales the given surface to size x size and masks it into a perfect circle.
        """
        target_size = max(1, int(round(size * scale)))
        circ_surf = Surface(target_size, target_size, transparent=True)
        r = target_size * 0.5
        circ_surf.canvas.save()
        path = skia.Path()
        path.addCircle(r, r, r)
        circ_surf.canvas.clipPath(path, doAntiAlias=True)
        img_snap = img.surface.makeImageSnapshot()
        dst_rect = skia.Rect.MakeWH(target_size, target_size)
        circ_surf.canvas.drawImageRect(img_snap, dst_rect, skia.SamplingOptions(skia.CubicResampler.Mitchell()))
        circ_surf.canvas.restore()
        return circ_surf

    @staticmethod
    def load_image_safe(path, fallback_size=(1920, 1080), fallback_color=(255, 0, 0)) -> Surface:
        """
        Safely loads an image from the given path.
        Returns a fallback colored rect if the file is not found or fails to load.
        """
        try:
            return Surface.from_file(path)
        except (OSError, ValueError, TypeError, RuntimeError, AttributeError) as e:
            print(f"Warning: Failed to load image at '{path}'. Error: {e}")
            surface = Surface(fallback_size[0], fallback_size[1], transparent=True)
            surface.fill(fallback_color)
            return surface

