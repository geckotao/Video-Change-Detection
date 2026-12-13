#VidChange(Video Change Detection Tool)纯python版
#updata 2026.12.07
import sys
import os
import re
import cv2
import time
import numpy as np
import threading
import queue
import ctypes
from multiprocessing import Process, Queue, Event
from datetime import datetime
from collections import OrderedDict
from functools import partial
#================= PySide6 导入 =================
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
QPushButton, QLabel, QLineEdit, QListWidget, QFileDialog, QMessageBox, QSpinBox,
QDoubleSpinBox, QSizePolicy, QCheckBox, QListView, QStyledItemDelegate, QStyle,
QTabWidget, QComboBox, QGroupBox, QGridLayout, QTextEdit, QSplitter,
QDialog, QFormLayout, QProgressBar, QScrollArea, QTextBrowser)
from PySide6.QtCore import (QTimer, Qt, QRect, QSize, QAbstractListModel, QModelIndex, Signal)
from PySide6.QtGui import (QImage, QPixmap, QPainter, QPen, QColor, QFont, QKeyEvent, QWheelEvent,
QMouseEvent, QIcon)
#================= 常量与工具 =================
MIN_AREA = 100
DEFAULT_MOG2_VAR = 25
DEFAULT_FD_VAR = 30
DEFAULT_KNN_DIST2 = 400
DEFAULT_CHANGE_THRESH = 0.05
DEFAULT_MIN_INTERVAL = 1.0
PREVIEW_UPDATE_INTERVAL = 0.3
MOG2_PREHEAT_FRAMES = 10
DEFAULT_VIBE_RADIUS = 20
DEFAULT_VIBE_SAMPLES = 20
DEFAULT_VIBE_MIN_MATCHES = 2
MAX_THREAD_COUNT = 16
DEFAULT_FPS = 30.0
PLAYBACK_SPEEDS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]
IMG_EXTS = (".jpg", ".jpeg", ".png")
VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv", ".webm", ".mpeg", ".mpg", ".m1v", ".m2v", ".vob", ".ts", ".m2ts", ".mts", ".ps")
video_filter = " ".join(f"*{ext}" for ext in VIDEO_EXTS)

def get_pictures_dir() -> str:
    if os.name == 'nt':
        try:
            buf = ctypes.create_unicode_buffer(260)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 0x0027, None, 0, buf) == 0: return buf.value
        except: pass
    return os.path.join(os.path.expanduser('~'), 'Pictures')

def get_app_data_dir() -> str:
    if os.name == 'nt': return os.path.join(os.environ.get('APPDATA') or os.path.expanduser('~'), 'VCD')
    return os.path.join(os.path.expanduser('~'), '.vcd_detector')

#================= PyAV 检测 =================
try:
    import av
    PYAV_AVAILABLE = True
except ImportError:
    PYAV_AVAILABLE = False

#================= 统一工具函数 =================
def safe_to_bgr_preview(frame):
    """预览/ROI取首帧专用，原版完整is_valid_frame校验，过滤hevc预热灰色伪帧"""
    if frame is None:
        return None
    def is_valid_frame(arr):
        if arr is None or arr.size == 0: return False
        if float(arr.std()) <= 5.0: return False
        if arr.ndim == 3 and arr.shape[2] == 3:
            r_mean, g_mean, b_mean = arr[:,:,0].mean(), arr[:,:,1].mean(), arr[:,:,2].mean()
            if abs(r_mean - g_mean) < 2.0 and abs(g_mean - b_mean) < 2.0:
                if 80 < r_mean < 180: 
                    return False 
        return True

    try:
        arr = frame.to_ndarray(format="bgr24")
        if is_valid_frame(arr):
            return arr
    except Exception:
        pass
    try:
        arr = frame.to_ndarray(format="yuv420p")
        if arr is not None and arr.size > 0:
            bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_I420)
            if is_valid_frame(bgr):
                return bgr
    except Exception:
        pass
    try:
        arr = frame.to_ndarray(format="rgb24")
        if arr is not None and arr.size > 0:
            bgr = arr[:, :, ::-1].copy()
            if is_valid_frame(bgr):
                return bgr
    except Exception:
        pass
    return None

def safe_to_bgr(frame):
    """原始转换，不做画面有效性过滤，用于批量检测、播放器PreciseVideoReader、VideoSource"""
    if frame is None:
        return None
    try:
        arr = frame.to_ndarray(format="bgr24")
        if arr is not None and arr.size > 0:
            return arr
    except Exception:
        pass
    try:
        arr = frame.to_ndarray(format="yuv420p")
        if arr is not None and arr.size > 0:
            bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_I420)
            return bgr
    except Exception:
        pass
    try:
        arr = frame.to_ndarray(format="rgb24")
        if arr is not None and arr.size > 0:
            bgr = arr[:, :, ::-1].copy()
            return bgr
    except Exception:
        pass
    return None


def safe_imwrite(filepath, img):
    try:
        ext = os.path.splitext(filepath)[1]
        if not ext: ext = '.jpg'
        result, enc = cv2.imencode(ext, img)
        if result:
            with open(filepath, 'wb') as f:
                f.write(enc.tobytes())
            return True
    except Exception as e:
        print(f"[Error] safe_imwrite failed: {filepath}, {e}")
    return False

def pyav_frames(container, stream):
    it = container.demux(stream)
    while True:
        try:
            packet = next(it)
        except StopIteration:
            break
        except Exception:
            break
        try:
            frames = packet.decode()
        except Exception:
            continue
        for f in frames:
            yield f

def get_thread_type(stream):
    try:
        codec_name = stream.codec_context.codec.name.lower()
        if 'hevc' in codec_name or 'h265' in codec_name:
            return "NONE"
    except Exception:
        pass
    return "AUTO"

def read_first_frame(path, max_try=200):
    if PYAV_AVAILABLE:
        c = None
        try:
            c = av.open(path)
            st = c.streams.video[0]
            st.thread_type = get_thread_type(st)
            is_hevc = False
            try:
                codec_name = st.codec_context.codec.name.lower()
                if 'hevc' in codec_name or 'h265' in codec_name:
                    is_hevc = True
            except: pass
            preheat_frames = 15 if is_hevc else 0
            n = 0
            for f in pyav_frames(c, st):
                n += 1
                if n <= preheat_frames:
                    continue
                arr = safe_to_bgr_preview(f)
                if arr is not None:
                    return arr, 'PyAV'
                if n >= max_try + preheat_frames:
                    break
        except Exception as e:
            print(f"[PyAV] 打开失败: {e}")
        finally:
            try:
                if c is not None: c.close()
            except Exception: pass
            
    cap = cv2.VideoCapture(path)
    try:
        if cap.isOpened():
            for _ in range(max_try):
                ret, frame = cap.read()
                if ret and frame is not None:
                    return frame, 'OpenCV'
                if not cap.grab():
                    break
    finally:
        cap.release()
    return None, None


class VideoSource:
    def __init__(self, path):
        self.path = path
        self.backend = None
        self.fps = 25.0
        self.total_frames = 0
        self._idx = -1
        self._container = None
        self._stream = None
        self._gen = None
        self._cap = None

        if PYAV_AVAILABLE:
            try:
                self._container = av.open(path)
                self._stream = self._container.streams.video[0]
                self._stream.thread_type = get_thread_type(self._stream)
                self.fps = float(self._stream.average_rate or self._stream.guessed_rate or 25.0)
                tb = float(self._stream.time_base or 0)
                self.total_frames = int(self._stream.frames or 0)
                if self.total_frames <= 0:
                    dur = None
                    if self._stream.duration and tb:
                        dur = float(self._stream.duration) * tb
                    elif self._container.duration:
                        dur = self._container.duration / 1_000_000.0
                    if dur:
                        self.total_frames = int(dur * self.fps)
                self._gen = pyav_frames(self._container, self._stream)
                self.backend = 'PyAV'
            except Exception:
                self._close_pyav()
                
        if self.backend is None:
            self._cap = cv2.VideoCapture(path)
            if not self._cap.isOpened():
                raise RuntimeError("PyAV 与 OpenCV 均无法打开该视频")
            self.backend = 'OpenCV'
            self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 25.0)
            self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            
        if self.fps <= 0: self.fps = 25.0
        if self.total_frames <= 0: self.total_frames = 0

    def _close_pyav(self):
        try:
            if self._gen is not None: self._gen.close()
        except Exception: pass
        try:
            if self._container is not None: self._container.close()
        except Exception: pass
        self._gen = None
        self._container = None
        self._stream = None

    def read(self, step=1):
        step = max(1, int(step))
        if self.backend == 'PyAV':
            got = 0
            while got < step:
                try:
                    f = next(self._gen)
                except StopIteration:
                    return False, None, self._idx
                except Exception:
                    return False, None, self._idx
                got += 1
                self._idx += 1
                if got == step:
                    arr = safe_to_bgr(f)
                    if arr is not None:
                        return True, arr, self._idx
                    else:
                        got -= 1
                        continue
            return False, None, self._idx
            
        fail = 0
        while fail <= 200:
            ret, frame = self._cap.read()
            if ret and frame is not None:
                fail = 0
                self._idx += 1
                if self._idx % step == 0:
                    return True, frame, self._idx
            else:
                fail += 1
                if not self._cap.grab():
                    break
        return False, None, self._idx

    def release(self):
        self._close_pyav()
        if self._cap is not None:
            try: self._cap.release()
            except Exception: pass
            self._cap = None

class PreciseVideoReader:
    def __init__(self, path):
        if not PYAV_AVAILABLE:
            raise RuntimeError("PyAV 未安装，请运行: pip install av")
        self.path = path
        self.container = av.open(path)
        self.stream = self.container.streams.video[0]
        self.stream.thread_type = get_thread_type(self.stream)
        self.fps = float(self.stream.average_rate or self.stream.guessed_rate or 25.0)
        self.time_base = float(self.stream.time_base)
        self.total_frames = self.stream.frames
        if self.total_frames <= 0 and self.container.duration:
            self.total_frames = int((self.container.duration / 1_000_000) * self.fps)
        if self.total_frames <= 0: self.total_frames = 0

        self.base_pts = 0
        demux_gen = self.container.demux(self.stream)
        for packet in demux_gen:
            if packet.pts is not None:
                self.base_pts = packet.pts
                break
            elif packet.dts is not None:
                self.base_pts = packet.dts
                break
        demux_gen.close() 
        
        self.container.seek(self.base_pts, backward=True, any_frame=False, stream=self.stream)
        try: self.stream.codec_context.flush()
        except: pass
        
        self._last_no = -1
        self._gen = None

    def read(self, frame_no):
        frame_no = max(0, min(frame_no, self.total_frames - 1))

        if frame_no == self._last_no + 1 and self._gen is not None:
            while True: 
                try:
                    f = next(self._gen)
                    arr = safe_to_bgr(f)
                    if arr is not None:
                        self._last_no = frame_no
                        return arr
                except StopIteration:
                    self._gen = None
                    break
                except Exception:
                    self._gen = None
                    break

        if self._gen is not None:
            try: self._gen.close()
            except Exception: pass
            self._gen = None
            
        target_sec = frame_no / self.fps
        
        if frame_no == 0:
            preheat_sec = 0.0
            target_warmup = 0
        else:
            preheat_sec = max(0.0, target_sec - 10.0)
            codec_name = self.stream.codec_context.codec.name.lower()
            if 'hevc' in codec_name or 'h265' in codec_name:
                target_warmup = 10
            else:
                target_warmup = 3
                
        preheat_pts = self.base_pts + int(preheat_sec / self.time_base)
        self.container.seek(preheat_pts, backward=True, any_frame=False, stream=self.stream)
        try: self.stream.codec_context.flush()
        except: pass
        
        self._gen = pyav_frames(self.container, self.stream)
        max_decode = max(2000, int(self.fps * 15))
        count = 0
        warmup_count = 0
        for f in self._gen:
            count += 1
            if count > max_decode: break

            warmup_count += 1
            if warmup_count < target_warmup:
                continue

            raw_pts = getattr(f, 'pts', None)
            if raw_pts is None: raw_pts = getattr(f, 'dts', None)
            if raw_pts is None: continue

            current_pts_sec = (raw_pts - self.base_pts) * self.time_base
            if current_pts_sec < target_sec - 0.05: continue

            arr = safe_to_bgr(f)
            if arr is None:
                continue

            self._last_no = frame_no
            return arr
        return None

    def release(self):
        if self._gen is not None:
            try: self._gen.close()
            except Exception: pass
        if self.container:
            self.container.close()
            self.container = None
        self._gen = None

#================= Python 核心逻辑 (ViBe+ & VideoProcessor) =================
class ViBePlus:
    def __init__(self, num_samples=20, min_matches=2, radius=20, update_rate=16):
        self.N, self.min_matches, self.R, self.phi = num_samples, min_matches, radius, update_rate
        self.samples = self.fg_counter = None
        self.initialized = False

    def _init_model(self, gray):
        h, w = gray.shape
        self.samples = np.empty((self.N, h, w), dtype=np.uint8)
        gray_i16 = gray.astype(np.int16)
        for i in range(self.N):
            noise = np.random.randint(-10, 11, (h, w), dtype=np.int16)
            self.samples[i] = np.clip(gray_i16 + noise, 0, 255).astype(np.uint8)
        self.fg_counter = np.zeros((h, w), dtype=np.int32)
        self.initialized = True

    def apply(self, gray):
        if not self.initialized: 
            self._init_model(gray)
            return np.zeros_like(gray)
        h, w = gray.shape
        f16 = gray.astype(np.int16)
        
        diff = np.abs(self.samples.astype(np.int16) - f16)
        match_count = np.sum(diff < self.R, axis=0)
        is_bg = match_count >= self.min_matches
        
        self.fg_counter[~is_bg] += 1
        self.fg_counter[is_bg] = np.maximum(0, self.fg_counter[is_bg] - 1)
        
        raw_fg = ~is_bg
        raw_fg[self.fg_counter < 3] = False
        fg_mask = raw_fg.astype(np.uint8) * 255
        
        is_bg = ~raw_fg
        update_mask = is_bg & (np.random.random((h, w)) < 1.0 / self.phi)
        ys, xs = np.where(update_mask)
        if len(ys) > 0: 
            self.samples[np.random.randint(0, self.N, len(ys)), ys, xs] = gray[ys, xs]
        return fg_mask

    def reset(self): 
        self.samples = None
        self.fg_counter = None
        self.initialized = False

class VideoProcessor:
    def __init__(self, mog2_var, fd_var, roi_mask=None, algorithm="MOG2", vibe_radius=20, vibe_samples=20, knn_dist2=400):
        self.mog2_var, self.fd_var, self.roi_mask, self.algorithm = mog2_var, fd_var, roi_mask, algorithm
        self.mog2 = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=mog2_var, detectShadows=False)
        self.knn = cv2.createBackgroundSubtractorKNN(history=500, dist2Threshold=knn_dist2, detectShadows=False)
        self.vibe = ViBePlus(num_samples=vibe_samples, radius=vibe_radius)
        self.prev_gray = None
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.roi_pixel_count = -1

    def preprocess(self, frame, target_h):
        if target_h > 0 and frame.shape[0] > target_h:
            scale = target_h / frame.shape[0]
            frame = cv2.resize(frame, (int(frame.shape[1]*scale), target_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.roi_mask is not None and self.roi_mask.shape[:2] != gray.shape[:2]:
            self.roi_mask = cv2.resize(self.roi_mask, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST)
            self.roi_pixel_count = -1
        return frame, cv2.bitwise_and(gray, gray, mask=self.roi_mask) if self.roi_mask is not None else gray

    def detect(self, gray):
        if self.prev_gray is None:
            self.prev_gray = gray.copy()
            for _ in range(MOG2_PREHEAT_FRAMES): 
                if self.algorithm == "vibe+": self.vibe.apply(gray)
                elif self.algorithm == "KNN": self.knn.apply(gray)
                else: self.mog2.apply(gray)
            return False, np.zeros_like(gray), 0.0
            
        gb = cv2.GaussianBlur(gray, (3,3), 0)
        pgb = cv2.GaussianBlur(self.prev_gray, (3,3), 0)
        
        if self.algorithm == "vibe+":
            bg = self.vibe.apply(gb)
        elif self.algorithm == "KNN":
            bg = self.knn.apply(gb)
        else:
            bg = self.mog2.apply(gb)
            
        _, bg = cv2.threshold(bg, 127, 255, cv2.THRESH_BINARY)
        _, diff = cv2.threshold(cv2.absdiff(gb, pgb), self.fd_var, 255, cv2.THRESH_BINARY)
        fg = cv2.morphologyEx(cv2.bitwise_or(bg, diff), cv2.MORPH_CLOSE, self.kernel)
        
        valid = any(s[cv2.CC_STAT_AREA] >= MIN_AREA for i, s in enumerate(cv2.connectedComponentsWithStats(fg, 8)[2]) if i > 0)
        self.prev_gray = gray.copy()
        
        if self.roi_mask is not None and self.roi_mask.shape[:2] == gray.shape[:2]:
            if self.roi_pixel_count == -1:
                self.roi_pixel_count = cv2.countNonZero(self.roi_mask)
            total = self.roi_pixel_count
        else:
            total = gray.size
            
        return valid, fg, cv2.countNonZero(fg) / total if total > 0 else 0.0

#================= 多进程 Worker =================
def worker_process_video(video_path, task_index, params, stop_event, pause_event, msg_queue):
    video_name = os.path.basename(video_path)
    try:
        src = VideoSource(video_path)
    except Exception as e:
        msg_queue.put({'type': 'log', 'msg': f"[{task_index}] 打开失败: {video_name} ({e})"})
        msg_queue.put({'type': 'progress', 'task_index': task_index, 'status': '失败', 'progress': 0})
        return
        
    msg_queue.put({'type': 'log', 'msg': f"[{task_index}] 开始: {video_name} (后端: {src.backend})"})

    total_frames = src.total_frames if src.total_frames > 0 else 0
    processor = VideoProcessor(
        mog2_var=params['mog2_var'], fd_var=params['fd_var'], roi_mask=None,
        algorithm=params['algorithm'],
        vibe_radius=params['vibe_radius'], vibe_samples=params['vibe_samples'],
        knn_dist2=params.get('knn_dist2', DEFAULT_KNN_DIST2)
    )
    
    roi_points = params.get('roi_points')
    roi_built = False
    last_save = 0.0
    step = max(1, int(params['current_speed']))
    target_h = params['target_height']
    saved = 0
    
    while not stop_event.is_set():
        if not pause_event.is_set():
            pause_event.wait(timeout=0.1)
            continue
            
        ret, frame, idx = src.read(step)
        if not ret or frame is None:
            break
            
        if roi_points and not roi_built:
            h, w = frame.shape[:2]
            roi_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(roi_mask, [np.array(roi_points, dtype=np.int32)], 255)
            processor.roi_mask = roi_mask
            processor.roi_pixel_count = -1
            roi_built = True

        proc_frame, gray = processor.preprocess(frame, target_h)
        valid, fg_mask, ratio = processor.detect(gray)
        
        if valid and (time.time() - last_save) > params['min_interval']:
            fname = f"{os.path.splitext(video_name)[0]}_frame_{idx}.jpg"
            if safe_imwrite(os.path.join(params['save_path'], fname), frame):
                last_save = time.time()
                saved += 1
                msg_queue.put({'type': 'screenshot', 'filename': fname})
                
        prog = min(99.9, idx / total_frames * 100) if total_frames > 0 else 0.0
        msg_queue.put({'type': 'progress', 'task_index': task_index, 'status': '处理中', 
                       'progress': prog, 'frame': idx, 'total': total_frames, 'ratio': ratio})
                       
    src.release()
    msg_queue.put({'type': 'log', 'msg': f"[{task_index}] 结束: {video_name}，共保存 {saved} 张"})
    msg_queue.put({'type': 'progress', 'task_index': task_index, 'status': '完成', 'progress': 100})

#================= ROI 选择弹窗 =================
class ROICanvas(QWidget):
    def __init__(self, frame, parent=None):
        super().__init__(parent)
        self.orig_frame = frame
        self.h, self.w = frame.shape[:2]
        self.points = []
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(400, 300)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        pw, ph = self.width(), self.height()
        if pw <= 0 or ph <= 0: return
        self.scale = min(pw / self.w, ph / self.h)
        self.offset_x = (pw - self.w * self.scale) / 2
        self.offset_y = (ph - self.h * self.scale) / 2
        self.update()

    def mousePressEvent(self, e: QMouseEvent):
        if e.button() == Qt.LeftButton:
            x = (e.position().x() - self.offset_x) / self.scale
            y = (e.position().y() - self.offset_y) / self.scale
            if 0 <= x < self.w and 0 <= y < self.h: 
                self.points.append((x, y))
                self.update()
        elif e.button() == Qt.RightButton:
            if self.points: 
                self.points.pop()
                self.update()

    def wheelEvent(self, e: QWheelEvent):
        factor = 1.2 if e.angleDelta().y() > 0 else 0.8
        self.scale = max(0.1, min(self.scale * factor, 5.0))
        self.update()

    def keyPressEvent(self, e: QKeyEvent):
        if e.key() == Qt.Key_R: 
            self.points.clear()
            self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(30, 30, 30))
        
        rgb = cv2.cvtColor(self.orig_frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, self.w, self.h, self.w * 3, QImage.Format_RGB888)
        pm = QPixmap.fromImage(qimg).scaled(int(self.w * self.scale), int(self.h * self.scale), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        p.drawPixmap(int(self.offset_x), int(self.offset_y), pm)
        
        p.setPen(QPen(QColor(255, 255, 255, 50), 1, Qt.DashLine))
        for i in range(1, 10):
            x = int(self.offset_x + self.w * self.scale * i / 10)
            p.drawLine(x, int(self.offset_y), x, int(self.offset_y + self.h * self.scale))
            y = int(self.offset_y + self.h * self.scale * i / 10)
            p.drawLine(int(self.offset_x), y, int(self.offset_x + self.w * self.scale), y)
            
        if len(self.points) > 1:
            p.setPen(QPen(QColor(82, 196, 26), 3))
            for i in range(len(self.points) - 1):
                p1 = self.points[i]
                p2 = self.points[i+1]
                p.drawLine(int(p1[0]*self.scale+self.offset_x), int(p1[1]*self.scale+self.offset_y),
                           int(p2[0]*self.scale+self.offset_x), int(p2[1]*self.scale+self.offset_y))
            if len(self.points) > 2:
                p1 = self.points[-1]
                p2 = self.points[0]
                p.drawLine(int(p1[0]*self.scale+self.offset_x), int(p1[1]*self.scale+self.offset_y),
                           int(p2[0]*self.scale+self.offset_x), int(p2[1]*self.scale+self.offset_y))
                               
        for pt in self.points:
            p.setBrush(QColor(255, 77, 79))
            p.setPen(Qt.NoPen)
            p.drawEllipse(int(pt[0]*self.scale+self.offset_x-4), int(pt[1]*self.scale+self.offset_y-4), 8, 8)

class ROISelectorDialog(QDialog):
    def __init__(self, frame, parent=None):
        super().__init__(parent)
        self.setWindowTitle("选择关注区域 (ROI) - 左键加点/右键撤销/R键清空/滚轮缩放")
        self.resize(1000, 700)
        layout = QVBoxLayout(self)
        self.canvas = ROICanvas(frame, self)
        layout.addWidget(self.canvas)
        
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(self.reject)
        btn_confirm = QPushButton("确认选择")
        btn_confirm.setStyleSheet("background-color: #1890ff; color: white; font-weight: bold; padding: 8px 20px;")
        btn_confirm.clicked.connect(self.accept)
        btn_layout.addWidget(btn_cancel)
        btn_layout.addWidget(btn_confirm)
        layout.addLayout(btn_layout)

#================= 查看器组件 =================
class AdaptiveListView(QListView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setResizeMode(QListView.Adjust)
        self.setWrapping(True)
        self.setWordWrap(False)
        self.setUniformItemSizes(True)
        self.setSpacing(10)
        self.setSelectionMode(QListView.NoSelection)
        self.setViewMode(QListView.IconMode)
        self.setStyleSheet("QListView { background: #282828; border: none; }")
        self.setContentsMargins(0, 0, 0, 0)
        self._delegate = None

    def setItemDelegate(self, delegate):
        super().setItemDelegate(delegate)
        self._delegate = delegate

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_grid_size()

    def _update_grid_size(self):
        viewport_width = self.viewport().width()
        spacing = self.spacing()
        if viewport_width <= 0 or not self._delegate: return
        num_columns = max(1, (viewport_width + spacing) // (320 + spacing))
        item_width = (viewport_width - (num_columns - 1) * spacing) // num_columns
        img_height = int(item_width * 0.75)
        item_height = img_height + 18 + 6
        self.setGridSize(QSize(item_width, item_height))
        if hasattr(self._delegate, '_set_item_size'):
            self._delegate._set_item_size(QSize(item_width, item_height))

class ImageListModel(QAbstractListModel):
    def __init__(self):
        super().__init__()
        self._items = []

    def set_items(self, items): 
        self.beginResetModel()
        self._items = items
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()): 
        return len(self._items)

    def data(self, index, role=Qt.DisplayRole):
        if role == Qt.UserRole and index.isValid(): return self._items[index.row()]
        return None

class ImageItemDelegate(QStyledItemDelegate):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap_cache = OrderedDict()
        self._current_item_size = QSize(200, 260)
        self._pen_text = QPen(QColor(220, 220, 220))
        self._pen_error = QPen(QColor(220, 50, 50))
        self._font_text = QFont("Microsoft YaHei", 14)

    def _set_item_size(self, size):
        self._current_item_size = size

    def sizeHint(self, option, index):
        return self._current_item_size 

    def paint(self, painter, option, index):
        item = index.data(Qt.UserRole)
        if not item: return
        img_path, video_name, frame_num = item
        bg = QColor(60, 60, 60) if (option.state & QStyle.State_Selected) else QColor(40, 40, 40)
        painter.fillRect(option.rect, bg)
        max_img_width = self._current_item_size.width() - 10
        pixmap = self._load_pixmap(img_path, max_img_width)
        painter.setFont(self._font_text)
        if pixmap:
            x = option.rect.left() + (option.rect.width() - pixmap.width()) // 2
            y = option.rect.top() + 4
            painter.drawPixmap(x, y, pixmap)
            text_y = y + pixmap.height() + 2
            text_rect = QRect(option.rect.left(), text_y, option.rect.width(), 18)
            painter.setPen(self._pen_text)
            painter.drawText(text_rect, Qt.AlignCenter, f"{video_name}_f{frame_num}")
        else:
            painter.setPen(self._pen_error)
            painter.drawText(option.rect, Qt.AlignCenter, "加载失败")

    def _load_pixmap(self, img_path, max_width):
        cache_key = (img_path, max_width)
        if cache_key in self._pixmap_cache:
            self._pixmap_cache.move_to_end(cache_key)
            return self._pixmap_cache[cache_key]
        try:
            with open(img_path, 'rb') as f: img_data = np.frombuffer(f.read(), np.uint8)
            img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
            if img is None: raise ValueError("decode failed")
            h, w = img.shape[:2]
            scale = max_width / w
            new_w, new_h = int(w * scale), int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            qt_img = QImage(rgb.data, new_w, new_h, new_w * 3, QImage.Format_RGB888).copy()
            pixmap = QPixmap.fromImage(qt_img)
            if len(self._pixmap_cache) >= 100: self._pixmap_cache.popitem(last=False)
            self._pixmap_cache[cache_key] = pixmap
            return pixmap
        except Exception:
            if len(self._pixmap_cache) >= 100: self._pixmap_cache.popitem(last=False)
            self._pixmap_cache[cache_key] = None
            return None

class TimelineWidget(QWidget):
    frame_changed = Signal(int)
    drag_started = Signal()
    drag_finished = Signal(int) 
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(60)
        self._total = 1
        self._cur = 0
        self._dragging = False
        self._drag_target = 0

    def set_total(self, t): self._total = max(1, t); self.update()
    def set_current(self, f):
        if not self._dragging:
            self._cur = max(0, min(f, self._total - 1))
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._dragging = True
            self.drag_started.emit()
            self._update_pos(e)
            self.frame_changed.emit(self._cur)

    def mouseMoveEvent(self, e):
        if self._dragging:
            self._update_pos(e)
            self.frame_changed.emit(self._cur)

    def mouseReleaseEvent(self, e):
        if self._dragging:
            self._dragging = False
            self._drag_target = self._cur
            self.drag_finished.emit(self._drag_target)

    def _update_pos(self, e):
        if self._total <= 1: return
        x = e.position().x()
        w = self.width() - 40
        self._cur = int(max(0, min((x - 20) / w, 1.0)) * (self._total - 1))

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        rect = QRect(20, self.height()//2 - 2, self.width() - 40, 4)
        p.fillRect(rect, QColor(80, 80, 80))
        p.fillRect(QRect(rect.left(), rect.top(), int(rect.width() * self._cur / self._total), rect.height()), QColor(70, 130, 180))
        tx = 20 + int((self.width() - 40) * self._cur / self._total)
        p.setBrush(QColor(220, 220, 220))
        p.drawEllipse(tx - 6, self.height()//2 - 6, 12, 12)


class VideoLabel(QLabel):
    resized = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def sizeHint(self): return QSize(800, 600)
    def minimumSizeHint(self): return QSize(320, 240)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resized.emit() 

    def paintEvent(self, event):
        if not self.pixmap():
            p = QPainter(self)
            p.fillRect(self.rect(), QColor(45, 45, 45))
            p.setPen(QColor(180, 180, 180))
            p.setFont(QFont("Microsoft YaHei", 14))
            p.drawText(self.rect(), Qt.AlignCenter, "请加载视频")
        else:
            super().paintEvent(event)

#================= 主窗口：检测 Tab =================
class DetectorTab(QWidget):
    detection_finished = Signal(list, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.video_paths = []
        self.processing = False
        self.paused = False
        self.roi_selected = False
        self.roi_points = []
        self.preview_frame = None
        self.mp_queue = None
        self.ui_queue = None
        self.processes = []
        self.worker_thread = None
        self._stop_event = None
        self._pause_event = None
        self._reload_requested = False
        self.background_mode = False
        self.current_speed = 1
        self.save_path = os.path.join(get_pictures_dir(), "变化截图")
        self.log_dir = os.path.join(get_app_data_dir(), "检测日志")
        os.makedirs(self.save_path, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        self.log_file_handle = None
        self.init_log_file()
        self.cleanup_old_logs()
        self._setup_ui()
        self.timer = QTimer()
        self.timer.timeout.connect(self.process_queue)
        self.timer.start(50)
        self.log("程序启动 | 引擎: Python (OpenCV + PyAV)")

    def _setup_ui(self):
        main_layout = QHBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        self.left_tabs = QTabWidget()
        self.left_tabs.addTab(self._create_settings_tab(), "参数设置")
        self.left_tabs.addTab(self._create_control_tab(), "处理控制")
        left_layout.addWidget(self.left_tabs)
        
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        self.preview_label = QLabel("请添加视频并点击预览")
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setStyleSheet("background-color: black; color: white; border: 1px solid #555;")
        self.preview_label.setMinimumSize(640, 480)
        right_layout.addWidget(self.preview_label, stretch=3)
        
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(200)
        self.log_text.setStyleSheet("background-color: #1e1e1e; color: #d4d4d4; font-family: Consolas;")
        right_layout.addWidget(self.log_text, stretch=1)
        
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([450, 850])

    def _create_settings_tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)
        
        grp_video = QGroupBox("视频文件管理")
        v_layout = QVBoxLayout(grp_video)
        v_layout.setContentsMargins(10, 20, 10, 10)
        v_layout.setSpacing(8)
        self.video_list = QListWidget()
        self.video_list.setMinimumHeight(80) 
        self.video_list.setMaximumHeight(150) 
        v_layout.addWidget(self.video_list)
        
        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self.btn_add = QPushButton("添加")
        self.btn_add.clicked.connect(self.add_videos)
        self.btn_rem = QPushButton("移除")
        self.btn_rem.clicked.connect(self.remove_video)
        self.btn_clr = QPushButton("清空")
        self.btn_clr.clicked.connect(self.clear_videos)
        self.btn_preview = QPushButton("预览")
        self.btn_preview.clicked.connect(self.preview_selected_video)
        for btn in [self.btn_add, self.btn_rem, self.btn_clr, self.btn_preview]:
            btn.setMinimumHeight(32)
            btn_row.addWidget(btn)
        btn_row.addStretch()
        v_layout.addLayout(btn_row)
        v_layout.addStretch()  
        layout.addWidget(grp_video)
        
        grp_roi = QGroupBox("关注区域 (ROI)")
        r_layout = QVBoxLayout(grp_roi)
        r_layout.setContentsMargins(10, 20, 10, 10)
        r_layout.setSpacing(8)
        self.btn_roi = QPushButton("选择 ROI 区域")
        self.btn_roi.setMinimumHeight(32)
        self.btn_roi.clicked.connect(self.select_roi)
        r_layout.addWidget(self.btn_roi)
        self.lbl_roi_status = QLabel("未选取关注区域")
        self.lbl_roi_status.setStyleSheet("color: gray;")
        r_layout.addWidget(self.lbl_roi_status)
        r_layout.addStretch()
        layout.addWidget(grp_roi)
        
        grp_param = QGroupBox("检测参数")
        p_layout = QFormLayout(grp_param)
        p_layout.setContentsMargins(10, 20, 10, 10)
        p_layout.setSpacing(8)
        p_layout.setLabelAlignment(Qt.AlignRight)
        self.combo_algo = QComboBox()
        self.combo_algo.addItems(["MOG2 + 帧间差分", "ViBe+ + 帧间差分", "KNN + 帧间差分"])
        self.combo_algo.currentIndexChanged.connect(self.on_algo_changed)
        p_layout.addRow("检测算法:", self.combo_algo)
        
        self.spin_mog2 = QSpinBox()
        self.spin_mog2.setRange(10, 50)
        self.spin_mog2.setValue(DEFAULT_MOG2_VAR)
        self.lbl_mog2 = QLabel("MOG2 阈值:")
        p_layout.addRow(self.lbl_mog2, self.spin_mog2)
        
        self.spin_vibe_r = QSpinBox()
        self.spin_vibe_r.setRange(5, 60)
        self.spin_vibe_r.setValue(DEFAULT_VIBE_RADIUS)
        self.lbl_vibe_r = QLabel("ViBe+ 半径:")
        p_layout.addRow(self.lbl_vibe_r, self.spin_vibe_r)
        
        self.spin_vibe_s = QSpinBox()
        self.spin_vibe_s.setRange(5, 50)
        self.spin_vibe_s.setValue(DEFAULT_VIBE_SAMPLES)
        self.lbl_vibe_s = QLabel("ViBe+ 样本数:")
        p_layout.addRow(self.lbl_vibe_s, self.spin_vibe_s)
        
        self.spin_knn_dist2 = QSpinBox()
        self.spin_knn_dist2.setRange(50, 1000)
        self.spin_knn_dist2.setValue(DEFAULT_KNN_DIST2)
        self.lbl_knn_dist2 = QLabel("KNN 距离阈值:")
        p_layout.addRow(self.lbl_knn_dist2, self.spin_knn_dist2)
        
        self.spin_fd = QSpinBox()
        self.spin_fd.setRange(5, 60)
        self.spin_fd.setValue(DEFAULT_FD_VAR)
        p_layout.addRow("帧间差分阈值:", self.spin_fd)
        
        self.spin_thresh = QDoubleSpinBox()
        self.spin_thresh.setRange(0.1, 50.0)
        self.spin_thresh.setValue(DEFAULT_CHANGE_THRESH*100)
        self.spin_thresh.setSuffix("%")
        p_layout.addRow("画面变化阈值:", self.spin_thresh)
        
        self.spin_interval = QDoubleSpinBox()
        self.spin_interval.setRange(0.1, 10.0)
        self.spin_interval.setValue(DEFAULT_MIN_INTERVAL)
        self.spin_interval.setSuffix("s")
        p_layout.addRow("截图最小间隔:", self.spin_interval)
        
        self.spin_height = QSpinBox()
        self.spin_height.setRange(240, 2160)
        self.spin_height.setValue(480)
        self.spin_height.setSuffix("p")
        p_layout.addRow("压缩处理分辨率:", self.spin_height)
        layout.addWidget(grp_param)
        
        grp_path = QGroupBox("输出路径")
        path_layout = QGridLayout(grp_path)
        path_layout.setContentsMargins(10, 20, 10, 10)
        path_layout.setSpacing(8)
        path_layout.setVerticalSpacing(10)
        path_layout.addWidget(QLabel("截图:"), 0, 0)
        self.edit_save = QLineEdit(self.save_path)
        path_layout.addWidget(self.edit_save, 0, 1)
        btn_save = QPushButton("更改")
        btn_save.setMinimumHeight(30)
        btn_save.clicked.connect(lambda: self.change_path('save'))
        path_layout.addWidget(btn_save, 0, 2)
        
        path_layout.addWidget(QLabel("日志:"), 1, 0)
        self.edit_log = QLineEdit(self.log_dir)
        path_layout.addWidget(self.edit_log, 1, 1)
        btn_log = QPushButton("更改")
        btn_log.setMinimumHeight(30)
        btn_log.clicked.connect(lambda: self.change_path('log'))
        path_layout.addWidget(btn_log, 1, 2)
        layout.addWidget(grp_path)
        layout.addStretch()  
        self.on_algo_changed()
        scroll.setWidget(widget)
        return scroll

    def _create_control_tab(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)
        
        grp_prog = QGroupBox("状态与进度")
        prog_layout = QVBoxLayout(grp_prog)
        prog_layout.setContentsMargins(10, 20, 10, 10)
        prog_layout.setSpacing(8)
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setMinimumHeight(22) 
        prog_layout.addWidget(self.progress_bar)
        self.task_list = QListWidget()
        self.task_list.setMaximumHeight(150)
        self.task_list.setMinimumHeight(80)
        prog_layout.addWidget(self.task_list)
        prog_layout.addStretch() 
        layout.addWidget(grp_prog)
        
        grp_speed = QGroupBox("处理速度")
        s_layout = QGridLayout(grp_speed)
        s_layout.setContentsMargins(10, 20, 10, 10)
        s_layout.setSpacing(8)  
        self.speed_buttons = []
        speed_levels = [1, 2, 4, 8, 16, 32]
        for i, s in enumerate(speed_levels):
            btn = QPushButton(f"{s}x")
            btn.setMinimumHeight(32)  
            btn.setMinimumWidth(80)   
            btn.clicked.connect(partial(self.set_speed, s))
            s_layout.addWidget(btn, i // 3, i % 3)
            self.speed_buttons.append(btn)
        self.lbl_speed = QLabel("当前：1x")
        self.lbl_speed.setStyleSheet("font-weight: bold; color: #1890ff; font-size: 14px;")
        self.lbl_speed.setAlignment(Qt.AlignCenter)
        self.lbl_speed.setMinimumHeight(30)
        s_layout.addWidget(self.lbl_speed, 2, 0, 1, 3)
        s_layout.setRowStretch(3, 1) 
        layout.addWidget(grp_speed)
        
        grp_ctrl = QGroupBox("控制命令")
        c_layout = QVBoxLayout(grp_ctrl)
        c_layout.setContentsMargins(10, 20, 10, 10)
        c_layout.setSpacing(10)
        self.chk_bg = QCheckBox("后台模式（关闭预览加速）")
        self.chk_parallel = QCheckBox("并行处理（多进程同时处理多个视频）")
        c_layout.addWidget(self.chk_bg)
        c_layout.addWidget(self.chk_parallel)
        
        thread_row = QHBoxLayout()
        thread_row.setSpacing(5)
        thread_row.addWidget(QLabel("进程数:"))
        self.spin_threads = QSpinBox()
        self.spin_threads.setRange(1, MAX_THREAD_COUNT)
        self.spin_threads.setValue(2)
        self.spin_threads.setMinimumWidth(60)
        thread_row.addWidget(self.spin_threads)
        thread_row.addStretch()
        c_layout.addLayout(thread_row)
        
        btn_row = QHBoxLayout()
        btn_row.setSpacing(15)
        self.btn_start = QPushButton("开始处理")
        self.btn_start.setStyleSheet("background-color: #1890ff; color: white; font-weight: bold;")
        self.btn_start.setMinimumSize(120, 36) 
        self.btn_start.clicked.connect(self.toggle_processing)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("background-color: #ff4d4f; color: white; font-weight: bold;")
        self.btn_stop.setMinimumSize(120, 36) 
        self.btn_stop.clicked.connect(self.stop_processing)
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_stop)
        btn_row.addStretch()
        c_layout.addLayout(btn_row)
        c_layout.addStretch()
        layout.addWidget(grp_ctrl)
        layout.addStretch()
        scroll.setWidget(widget)
        return scroll

    def log(self, msg):
        timestamp = datetime.now().strftime('%H:%M:%S')
        self.log_text.append(f"[{timestamp}] {msg}")
        if self.log_file_handle:
            try: 
                self.log_file_handle.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")
                self.log_file_handle.flush()
            except: pass

    def init_log_file(self):
        try:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_file_handle = open(os.path.join(self.log_dir, f"检测日志_{ts}.txt"), 'a', encoding='utf-8')
        except: pass

    def cleanup_old_logs(self):
        try:
            now = time.time()
            for f in os.listdir(self.log_dir):
                path = os.path.join(self.log_dir, f)
                if os.path.isfile(path) and f.endswith('.txt') and (now - os.path.getmtime(path)) > 7*24*3600:
                    os.remove(path)
        except: pass

    def on_algo_changed(self):
        text = self.combo_algo.currentText()
        is_mog2 = "MOG2" in text
        is_vibe = "ViBe+" in text
        is_knn = "KNN" in text
        self.spin_mog2.setVisible(is_mog2)
        self.lbl_mog2.setVisible(is_mog2)
        self.spin_vibe_r.setVisible(is_vibe)
        self.lbl_vibe_r.setVisible(is_vibe)
        self.spin_vibe_s.setVisible(is_vibe)
        self.lbl_vibe_s.setVisible(is_vibe)
        self.spin_knn_dist2.setVisible(is_knn)
        self.lbl_knn_dist2.setVisible(is_knn)

    def add_videos(self):
        files, _ = QFileDialog.getOpenFileNames(self, "选择视频", "", f"视频文件 ({video_filter})")
        for f in files:
            if f not in self.video_paths:
                self.video_paths.append(f)
                self.video_list.addItem(os.path.basename(f))

    def remove_video(self):
        row = self.video_list.currentRow()
        if row >= 0: 
            self.video_paths.pop(row)
            self.video_list.takeItem(row)

    def clear_videos(self):
        self.video_paths.clear()
        self.video_list.clear()
        self.roi_selected = False
        self.roi_points = []
        self.lbl_roi_status.setText("未选取关注区域")
        self.lbl_roi_status.setStyleSheet("color: gray;")

    def select_roi(self):
        if not self.video_paths: return QMessageBox.warning(self, "提示", "请先添加视频")
        if self.preview_frame is None:
            frame, backend = read_first_frame(self.video_paths[0])
            if frame is None:
                return QMessageBox.critical(self, "错误", "PyAV 与 OpenCV 均无法解码出任何画面")
            self.preview_frame = frame
            self.log(f"ROI 首帧读取成功（后端: {backend}）")
        dlg = ROISelectorDialog(self.preview_frame, self)
        if dlg.exec() == QDialog.Accepted:
            self.roi_points = dlg.canvas.points
            self.roi_selected = len(self.roi_points) >= 3
            if self.roi_selected:
                self.lbl_roi_status.setText(f"已选取 ROI ({len(self.roi_points)} 个顶点)")
                self.lbl_roi_status.setStyleSheet("color: #52c41a; font-weight: bold;")
                rgb_frame = cv2.cvtColor(self.preview_frame, cv2.COLOR_BGR2RGB)
                self.display_frame(rgb_frame)
            else:
                self.lbl_roi_status.setText("顶点不足，ROI 未生效")
                self.lbl_roi_status.setStyleSheet("color: orange;")

    def preview_selected_video(self):
        row = self.video_list.currentRow()
        if row < 0 or row >= len(self.video_paths):
            return QMessageBox.warning(self, "提示", "请先在列表中选择一个视频")
        video_path = self.video_paths[row]
        frame, backend = read_first_frame(video_path)
        if frame is None:
            return QMessageBox.critical(self, "错误", f"PyAV 与 OpenCV 均无法解码出画面：\n{os.path.basename(video_path)}")
        self.preview_frame = frame
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.display_frame(rgb_frame)
        self.log(f"已加载预览：{os.path.basename(video_path)}（后端: {backend}）")

    def change_path(self, target):
        path = QFileDialog.getExistingDirectory(self, "选择路径")
        if path:
            if target == 'save': 
                self.save_path = path
                self.edit_save.setText(path)
            else: 
                self.log_dir = path
                self.edit_log.setText(path)

    def set_speed(self, speed):
        self.current_speed = speed
        self.lbl_speed.setText(f"当前：{speed}x")
        self.log(f"✅ 处理倍速已设置为 {speed}x")
        for btn in self.speed_buttons:
            if btn.text() == f"{speed}x":
                btn.setStyleSheet("background-color: #1890ff; color: white; font-weight: bold; border: 1px solid #096dd9;")
            else:
                btn.setStyleSheet("")

    def _set_controls_enabled(self, enabled):
        for w in [self.video_list, self.btn_add, self.btn_rem, self.btn_clr, self.btn_preview, self.btn_roi, 
                  self.combo_algo, self.spin_mog2, self.spin_vibe_r, self.spin_vibe_s, self.spin_knn_dist2,
                  self.spin_fd, self.spin_thresh, self.spin_interval, self.spin_height]:
            w.setEnabled(enabled)

    def toggle_processing(self):
        if not self.processing:
            if not self.video_paths: return QMessageBox.warning(self, "提示", "请先添加视频")
            self.processing = True
            self.paused = False
            self.btn_start.setText("暂停")
            self.btn_stop.setEnabled(True)
            self._set_controls_enabled(False)
            self.start_workers()
        else:
            self.paused = not self.paused
            if self.paused:
                self._pause_event.clear()
                self.btn_start.setText("继续处理")
                self._set_controls_enabled(True)
                self._reload_requested = True
                self.log("处理已暂停，可修改参数")
            else:
                self._pause_event.set()
                self.btn_start.setText("暂停")
                self._set_controls_enabled(False)
                self.log("继续处理")

    def start_workers(self):
        self._stop_event = Event()
        self._pause_event = Event()
        self._pause_event.set()
        self._reload_requested = False
        self.task_list.clear()
        use_parallel = self.chk_parallel.isChecked() and len(self.video_paths) > 1
        algo_text = self.combo_algo.currentText()
        algo = 'MOG2' if 'MOG2' in algo_text else ('ViBe+' if 'ViBe+' in algo_text else 'KNN')
        
        if use_parallel:
            self.mp_queue = Queue()
            params = {
                'change_threshold': self.spin_thresh.value() / 100.0, 
                'fd_var': self.spin_fd.value(),
                'mog2_var': self.spin_mog2.value(), 
                'target_height': self.spin_height.value(),
                'algorithm': algo,
                'vibe_radius': self.spin_vibe_r.value(), 
                'vibe_samples': self.spin_vibe_s.value(),
                'knn_dist2': self.spin_knn_dist2.value(),
                'current_speed': self.current_speed, 
                'min_interval': self.spin_interval.value(),
                'save_path': self.save_path, 
                'roi_points': self.roi_points if self.roi_selected else None
            }
            process_count = min(self.spin_threads.value(), len(self.video_paths))
            for i in range(len(self.video_paths)): self.task_list.addItem(f"[{i}] 等待中...")
            self.task_queue = list(range(len(self.video_paths)))
            self.active_processes = {}
            
            def start_next():
                if not self.task_queue or len(self.active_processes) >= process_count: return
                idx = self.task_queue.pop(0)
                p = Process(target=worker_process_video, args=(self.video_paths[idx], idx, params, self._stop_event, self._pause_event, self.mp_queue))
                p.start()
                self.active_processes[idx] = p
                self.processes.append(p)
                
            for _ in range(process_count): start_next()
            self.monitor_thread = threading.Thread(target=self._monitor_processes, args=(start_next,), daemon=True)
            self.monitor_thread.start()
            self.log(f"启动 {process_count} 个进程处理 {len(self.video_paths)} 个视频 (算法: {algo})")
        else:
            self.ui_queue = queue.Queue()
            for i in range(len(self.video_paths)): self.task_list.addItem(f"[{i}] 等待中...")
            self.worker_thread = threading.Thread(target=self.process_single_thread, args=(algo,), daemon=True)
            self.worker_thread.start()
            self.log(f"启动单线程处理 {len(self.video_paths)} 个视频 (算法: {algo}, 支持实时预览)")

    def process_single_thread(self, algo):
        try:
            for idx, video_path in enumerate(self.video_paths):
                if self._stop_event.is_set(): break
                try:
                    src = VideoSource(video_path)
                except Exception as e:
                    if self.ui_queue:
                        self.ui_queue.put({'type': 'log', 'msg': f"[{idx}] 打开失败: {e}"})
                    continue
                if self.ui_queue:
                    self.ui_queue.put({'type': 'log', 'msg': f"[{idx}] 开始处理: {os.path.basename(video_path)} (后端: {src.backend})"})
                total_frames = src.total_frames if src.total_frames > 0 else 0
                roi_points = self.roi_points if self.roi_selected else None
                roi_built = False
                
                def new_processor():
                    return VideoProcessor(
                        mog2_var=self.spin_mog2.value(),
                        fd_var=self.spin_fd.value(),
                        roi_mask=None,
                        algorithm=algo,
                        vibe_radius=self.spin_vibe_r.value(),
                        vibe_samples=self.spin_vibe_s.value(),
                        knn_dist2=self.spin_knn_dist2.value()
                    )
                processor = new_processor()
                last_save = 0.0
                last_preview = 0.0
                step = max(1, int(self.current_speed))
                target_h = self.spin_height.value()
                saved = 0
                
                while not self._stop_event.is_set():
                    if not self._pause_event.is_set():
                        time.sleep(0.1)
                        continue
                    if self._reload_requested:
                        processor = new_processor()
                        roi_built = False
                        self._reload_requested = False
                        
                    ret, frame, fidx = src.read(step)
                    if not ret or frame is None:
                        break
                        
                    if roi_points and not roi_built:
                        h, w = frame.shape[:2]
                        roi_mask = np.zeros((h, w), dtype=np.uint8)
                        cv2.fillPoly(roi_mask, [np.array(roi_points, dtype=np.int32)], 255)
                        processor.roi_mask = roi_mask
                        processor.roi_pixel_count = -1
                        roi_built = True
                        
                    proc_frame, gray = processor.preprocess(frame, target_h)
                    valid, fg_mask, ratio = processor.detect(gray)
                    
                    if valid and (time.time() - last_save) > self.spin_interval.value():
                        fname = f"{os.path.splitext(os.path.basename(video_path))[0]}_frame_{fidx}.jpg"
                        if safe_imwrite(os.path.join(self.save_path, fname), frame):
                            last_save = time.time()
                            saved += 1
                            if self.ui_queue: 
                                self.ui_queue.put({'type': 'screenshot', 'filename': fname})
                                
                    if not self.chk_bg.isChecked():
                        if time.time() - last_preview > PREVIEW_UPDATE_INTERVAL:
                            if self.ui_queue: 
                                preview_rgb = cv2.cvtColor(proc_frame, cv2.COLOR_BGR2RGB)
                                self.ui_queue.put({'type': 'preview', 'frame': preview_rgb})
                            last_preview = time.time()
                            
                    prog = min(99.9, fidx / total_frames * 100) if total_frames > 0 else 0.0
                    if self.ui_queue: 
                        self.ui_queue.put({'type': 'progress', 'task_index': idx, 'status': '处理中', 
                                           'progress': prog, 'frame': fidx, 'total': total_frames, 'ratio': ratio})
                                           
                src.release()
                if self.ui_queue:
                    self.ui_queue.put({'type': 'log', 'msg': f"[{idx}] 结束，共保存 {saved} 张"})
        except Exception as e:
            if self.ui_queue:
                self.ui_queue.put({'type': 'log', 'msg': f"单线程处理异常: {str(e)}"})
        finally:
            if self.ui_queue:
                self.ui_queue.put({'type': 'finished'})

    def _monitor_processes(self, start_next_func):
        while self.active_processes:
            for idx, p in list(self.active_processes.items()):
                if not p.is_alive(): 
                    p.join()
                    del self.active_processes[idx]
                    start_next_func()
            time.sleep(0.2)
        if self.mp_queue:
            self.mp_queue.put({'type': 'finished'})

    def stop_processing(self):
        if not self.processing: return
        if self._stop_event: self._stop_event.set()
        self._stop_cleanup("stopped")

    def _stop_cleanup(self, reason="stopped"):
        self.processing = False
        self.paused = False
        self.btn_start.setText("开始处理")
        self.btn_stop.setEnabled(False)
        self._set_controls_enabled(True)
        if self.mp_queue:
            if self._stop_event: self._stop_event.set()
            for p in self.processes: 
                if p.is_alive(): p.terminate()
            self.processes = []
            self.mp_queue = None
        self.ui_queue = None
        self.detection_finished.emit(self.video_paths, self.save_path)
        if reason == "complete":
            self.log("✅ 所有视频处理完毕")
            self.progress_bar.setValue(100)
        else:
            self.log("⛔ 处理已停止")
            self.progress_bar.setValue(0)

    def process_queue(self):
        q = self.mp_queue if self.mp_queue else self.ui_queue
        if not q: return
        try:
            while not q.empty():
                msg = q.get_nowait()
                t = msg['type']
                if t == 'log': self.log(msg['msg'])
                elif t == 'screenshot': self.log(f"保存截图: {msg['filename']}")
                elif t == 'preview': self.display_frame(msg['frame'])
                elif t == 'progress': self._update_progress(msg)
                elif t == 'finished': self._stop_cleanup("complete")
        except: pass

    def _update_progress(self, msg):
        idx = msg['task_index']
        if idx < self.task_list.count():
            item = self.task_list.item(idx)
            status = msg['status']
            prog = msg['progress']
            frame_info = f"{msg.get('frame', 0)}/{msg.get('total', 0)}" if msg.get('total', 0) > 0 else ""
            ratio = f"变化:{msg.get('ratio', 0)*100:.1f}%" if 'ratio' in msg else ""
            item.setText(f"[{idx}] {status} | {prog:.1f}% | {frame_info} | {ratio}")
            if status == '完成': item.setForeground(QColor("#52c41a"))
            elif status in ('失败', '异常'): item.setForeground(QColor("#ff4d4f"))
        total_prog = 0
        for i in range(self.task_list.count()):
            text = self.task_list.item(i).text()
            match = re.search(r'\|\s*([\d.]+)%', text)
            if match: total_prog += float(match.group(1))
        if self.task_list.count() > 0: self.progress_bar.setValue(int(total_prog / self.task_list.count()))

    def display_frame(self, frame):
        h, w = frame.shape[:2]
        lbl_w, lbl_h = self.preview_label.width(), self.preview_label.height()
        if lbl_w <= 0 or lbl_h <= 0: return
        scale = min(lbl_w / w, lbl_h / h)
        resized = cv2.resize(frame, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
        if self.roi_selected and self.roi_points and self.preview_frame is not None:
            orig_h, orig_w = self.preview_frame.shape[:2]
            if orig_w > 0 and orig_h > 0:
                sx, sy = resized.shape[1] / orig_w, resized.shape[0] / orig_h
                pts = np.array([[int(x * sx), int(y * sy)] for x, y in self.roi_points], dtype=np.int32)
                cv2.polylines(resized, [pts], True, (0, 255, 0), thickness=2)
        self._current_rgb = resized 
        qimg = QImage(resized.data, resized.shape[1], resized.shape[0], resized.shape[1]*3, QImage.Format_RGB888).copy()
        self.preview_label.setPixmap(QPixmap.fromImage(qimg))

    def closeEvent(self, event):
        if self.log_file_handle is not None:
            try:
                self.log_file_handle.flush()
                self.log_file_handle.close()
            except Exception:
                pass
            self.log_file_handle = None
        super().closeEvent(event)


#================= 主窗口：查看 Tab =================
class ViewerTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.reader = None
        self.current_frame = 0
        self.total_frames = 0
        self.fps = 30.0
        self.is_playing = False
        self.playback_speed = 1.0
        self.video_files = []
        self.current_video_index = -1
        self.was_playing_before_drag = False
        self._current_frame_bgr = None
        self._qimg_bytes = None
        self._is_dragging = False

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(0)
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter)
        img_widget = QWidget()
        
        img_widget = QWidget()
        img_layout = QVBoxLayout(img_widget)
        img_layout.setContentsMargins(0, 0, 0, 0)
        img_layout.setSpacing(10)
        btn_load_imgs = QPushButton("选择图片文件夹")
        btn_load_imgs.setMinimumHeight(36)
        btn_load_imgs.clicked.connect(self.load_images)
        img_layout.addWidget(btn_load_imgs)
        self.list_view = AdaptiveListView()
        self.model = ImageListModel()
        self.delegate = ImageItemDelegate()
        self.list_view.setModel(self.model)
        self.list_view.setItemDelegate(self.delegate)
        self.list_view.clicked.connect(self.on_image_clicked)
        img_layout.addWidget(self.list_view, stretch=1)
        splitter.addWidget(img_widget)
        
        right_compound_widget = QWidget()
        right_compound_layout = QVBoxLayout(right_compound_widget)
        right_compound_layout.setSpacing(12)
        right_compound_layout.setContentsMargins(0, 0, 0, 0)
        
        video_widget = QWidget()
        video_layout = QVBoxLayout(video_widget)
        video_layout.setSpacing(8)
        video_layout.setContentsMargins(0, 0, 0, 0)
        self.video_label = VideoLabel()
        self.video_label.setScaledContents(True)
        self.video_label.resized.connect(self.refresh_display) 
        video_layout.addWidget(self.video_label, stretch=1)
        self.timeline = TimelineWidget()
        self.timeline.frame_changed.connect(self.on_timeline_changed)
        self.timeline.drag_started.connect(self.on_timeline_drag_started)
        self.timeline.drag_finished.connect(self.on_timeline_drag_finished)
        video_layout.addWidget(self.timeline)
        self.lbl_info = QLabel("0 / 0    |    00:00 / 00:00")
        self.lbl_info.setAlignment(Qt.AlignCenter)
        self.lbl_info.setMinimumHeight(20)
        video_layout.addWidget(self.lbl_info)
        right_compound_layout.addWidget(video_widget, stretch=9)
        
        ctrl_widget = QWidget()
        ctrl_layout = QHBoxLayout(ctrl_widget)
        ctrl_layout.setContentsMargins(0, 5, 0, 5)
        ctrl_layout.setSpacing(10)
       
        self.btn_jump_back = QPushButton("后退5秒")
        self.btn_jump_back.clicked.connect(lambda: self.jump_seconds(-5))
        self.btn_jump_forward = QPushButton("前进5秒")
        self.btn_jump_forward.clicked.connect(lambda: self.jump_seconds(5))
        
        self.btn_prev = QPushButton("上一帧")
        self.btn_prev.clicked.connect(lambda: self.step(-1))
        
        self.btn_play = QPushButton("播放")
        self.btn_play.clicked.connect(self.play_forward)
        self.btn_pause = QPushButton("暂停")
        self.btn_pause.clicked.connect(self.pause)
        
        self.btn_next = QPushButton("下一帧")
        self.btn_next.clicked.connect(lambda: self.step(1))
        
        self.btn_shot = QPushButton("截图")
        self.btn_shot.clicked.connect(self.screenshot)

        for btn in [self.btn_jump_back, self.btn_prev, self.btn_play, self.btn_pause, self.btn_next, self.btn_jump_forward, self.btn_shot]:
            btn.setMinimumHeight(32)
            btn.setMinimumWidth(60)
            ctrl_layout.addWidget(btn)
        ctrl_layout.addStretch()
        
        self.btn_speed_down = QPushButton("减速")
        self.btn_speed_down.clicked.connect(self.decrease_speed)
        self.lbl_speed = QLabel("1x")
        self.lbl_speed.setAlignment(Qt.AlignCenter)
        self.lbl_speed.setMinimumWidth(60)
        self.btn_speed_up = QPushButton("加速")
        self.btn_speed_up.clicked.connect(self.increase_speed)
        for btn in [self.btn_speed_down, self.btn_speed_up]:
            btn.setMinimumHeight(32)
            btn.setMinimumWidth(50)
            ctrl_layout.addWidget(btn)
        ctrl_layout.addWidget(self.lbl_speed)
        right_compound_layout.addWidget(ctrl_widget)
        
        jump_widget = QWidget()
        jump_layout = QHBoxLayout(jump_widget)
        jump_layout.setContentsMargins(0, 0, 0, 0)
        jump_layout.setSpacing(10)
        lbl_file = QLabel("文件：")
        lbl_file.setMinimumWidth(40)
        lbl_file.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.file_input = QLineEdit()
        self.file_input.setPlaceholderText("输入文件名或双击视频列表选择")
        self.file_input.setMinimumHeight(32)
        lbl_frame = QLabel("帧：")
        lbl_frame.setMinimumWidth(30)
        lbl_frame.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.frame_input = QSpinBox()
        self.frame_input.setRange(0, 999999)
        self.frame_input.setMinimumHeight(32)
        self.frame_input.setMinimumWidth(100)
        btn_jump = QPushButton("跳转到帧")
        btn_jump.setMinimumHeight(32)
        btn_jump.setMinimumWidth(80)
        btn_jump.clicked.connect(self.jump_to_frame)
        jump_layout.addWidget(lbl_file)
        jump_layout.addWidget(self.file_input, stretch=1)
        jump_layout.addWidget(lbl_frame)
        jump_layout.addWidget(self.frame_input)
        jump_layout.addWidget(btn_jump)
        right_compound_layout.addWidget(jump_widget)
        
        vid_list_widget = QWidget()
        vid_list_layout = QVBoxLayout(vid_list_widget)
        vid_list_layout.setSpacing(8)
        vid_list_layout.setContentsMargins(0, 5, 0, 0)
        list_label = QLabel("视频列表")
        list_label.setAlignment(Qt.AlignCenter)
        list_label.setMinimumHeight(25)
        vid_list_layout.addWidget(list_label)
        self.video_list = QListWidget()
        self.video_list.itemDoubleClicked.connect(self.on_video_selected)
        vid_list_layout.addWidget(self.video_list, stretch=1)
        btn_add_vid = QPushButton("添加视频")
        btn_add_vid.setMinimumHeight(36)
        btn_add_vid.clicked.connect(self.add_videos)
        vid_list_layout.addWidget(btn_add_vid)
        right_compound_layout.addWidget(vid_list_widget, stretch=1)
        splitter.addWidget(right_compound_widget)
        # 设置初始宽度比例保持为 4:6
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 6)

        
        self.play_timer = QTimer()
        self.play_timer.timeout.connect(self.update_frame)

    def sync_from_detector(self, video_paths, save_path):
        added_vids = False
        for f in video_paths:
            if f not in self.video_files:
                self.video_files.append(f)
                self.video_list.addItem(os.path.basename(f))
                added_vids = True
        if added_vids and self.current_video_index == -1 and self.video_files:
            self.load_video_by_index(0)
        if save_path and os.path.exists(save_path):
            items = []
            for f in os.listdir(save_path):
                if f.lower().endswith(IMG_EXTS):
                    match = re.match(r'^(.+)_frame_(\d+)\.(jpg|jpeg|png)$', f, re.IGNORECASE)
                    if match: 
                        items.append((os.path.join(save_path, f), match.group(1), int(match.group(2))))
            items.sort(key=lambda x: (x[1], x[2]))
            existing_paths = {item[0] for item in self.model._items}
            new_items = [item for item in items if item[0] not in existing_paths]
            if new_items:
                self.model.set_items(self.model._items + new_items)

    def load_images(self):
        folder = QFileDialog.getExistingDirectory(self, "选择截图文件夹")
        if not folder: return
        items = []
        for f in os.listdir(folder):
            if f.lower().endswith(IMG_EXTS):
                match = re.match(r'^(.+)_frame_(\d+)\.(jpg|jpeg|png)$', f, re.IGNORECASE)
                if match: items.append((os.path.join(folder, f), match.group(1), int(match.group(2))))
        items.sort(key=lambda x: (x[1], x[2]))
        self.model.set_items(items)

    def on_image_clicked(self, index):
        item = self.model.data(index, Qt.UserRole)
        if not item: return
        img_path, vname, fnum = item
        for i, vp in enumerate(self.video_files):
            if os.path.splitext(os.path.basename(vp))[0] == vname:
                self.load_video_by_index(i)
                self.seek_frame(fnum)
                self.play_forward()
                break

    def add_videos(self):
        files, _ = QFileDialog.getOpenFileNames(self, "选择视频", "", f"视频文件 ({video_filter})")
        for f in files:
            if f not in self.video_files:
                self.video_files.append(f)
                self.video_list.addItem(os.path.basename(f))
        if self.video_files and self.current_video_index == -1: self.load_video_by_index(0)

    def on_video_selected(self, item):
        self.load_video_by_index(self.video_list.row(item))

    def load_video(self):
        files, _ = QFileDialog.getOpenFileNames(self, "选择视频", "", f"视频文件 ({video_filter})")
        if not files: return
        for f in files:
            if f not in self.video_files:
                self.video_files.append(f)
                self.video_list.addItem(os.path.basename(f))
        self.load_video_by_index(len(self.video_files) - len(files))

    def load_video_by_index(self, index):
        self.pause()
        if self.reader:
            self.reader.release()
            self.reader = None
        if not PYAV_AVAILABLE:
            return QMessageBox.critical(self, "错误", "未安装 PyAV，请运行: pip install av")
        self.current_video_index = index
        path = self.video_files[index]
        try:
            self.reader = PreciseVideoReader(path)
            self.fps = self.reader.fps
            self.total_frames = self.reader.total_frames
        except Exception as e:
            return QMessageBox.critical(self, "错误", f"PyAV 无法打开视频:\n{str(e)}")
        self.timeline.set_total(self.total_frames)
        self.frame_input.setMaximum(max(0, self.total_frames - 1))
        self.file_input.setText(os.path.basename(path))
        self.current_frame = -1 
        self._current_frame_bgr = None
        self.seek_frame(0)

    def play_forward(self):
        if not self.reader: return
        self.is_playing = True
        self.restart_timer()

    def pause(self):
        self.is_playing = False
        self.play_timer.stop()

    def restart_timer(self):
        if self.is_playing:
            interval = max(10, int(1000 / (self.fps * self.playback_speed)))
            self.play_timer.start(interval)

    def step(self, delta): 
        self.seek_frame(self.current_frame + delta)

    def jump_seconds(self, seconds):
        if not self.reader: return
        frames_to_jump = int(seconds * self.fps)
        self.seek_frame(self.current_frame + frames_to_jump)

    def refresh_display(self):
        if self._current_frame_bgr is not None:
            self.display_frame(self._current_frame_bgr)

    def seek_frame(self, frame):
        if not self.reader: return
        if self.total_frames > 0:
            target_frame = max(0, min(frame, self.total_frames - 1))
        else:
            target_frame = max(0, frame)
        bgr_frame = self.reader.read(target_frame)
        if bgr_frame is not None:
            self._current_frame_bgr = bgr_frame
            self.current_frame = target_frame
            self.display_frame(self._current_frame_bgr)
        self.timeline.set_current(self.current_frame)
        self.frame_input.setValue(self.current_frame)
        self.update_info()

    def on_timeline_changed(self, frame):
        if self._is_dragging:
            self.current_frame = frame
            self.frame_input.setValue(self.current_frame)
            self.update_info()
        else:
            self.seek_frame(frame)

    def on_timeline_drag_started(self):
        self._is_dragging = True
        self.was_playing_before_drag = self.is_playing
        if self.is_playing:
            self.pause()

    def on_timeline_drag_finished(self, target_frame):
        self._is_dragging = False
        self.seek_frame(target_frame)
        if self.was_playing_before_drag:
            self.play_forward()

    def update_frame(self):
        if not self.is_playing or not self.reader: return
        if self.total_frames > 0 and self.current_frame >= self.total_frames - 1:
            self.pause()
            return
            self.pause()
            return
        self.step(1)

    def display_frame(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_data = rgb.tobytes()
        self._qimg_bytes = bytes_data  # 防止被垃圾回收
        qimg = QImage(bytes_data, w, h, w * ch, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qimg))

    def update_info(self):
        total_t = self.total_frames / self.fps if self.fps > 0 else 0
        cur_t = self.current_frame / self.fps if self.fps > 0 else 0
        fmt = lambda s: f"{int(s//3600):02d}:{int((s%3600)//60):02d}:{int(s%60):02d}" if s >= 3600 else f"{int(s//60):02d}:{int(s%60):02d}"
        self.lbl_info.setText(f"{self.current_frame} / {self.total_frames}    |    {fmt(cur_t)} / {fmt(total_t)}")

    def screenshot(self):
        if self._current_frame_bgr is None: return
        folder = QFileDialog.getExistingDirectory(self, "选择保存路径")
        if folder:
            path = os.path.join(folder, f"viewer_shot_{self.current_frame}.jpg")
            if safe_imwrite(path, self._current_frame_bgr):
                QMessageBox.information(self, "成功", f"截图已保存至:\n{path}")
            else:
                QMessageBox.critical(self, "失败", f"截图保存失败:\n{path}")

    def increase_speed(self):
        for s in PLAYBACK_SPEEDS:
            if s > self.playback_speed: self.playback_speed = s; break
        self.lbl_speed.setText(f"{self.playback_speed:g}x")
        self.restart_timer()

    def decrease_speed(self):
        for s in reversed(PLAYBACK_SPEEDS):
            if s < self.playback_speed: self.playback_speed = s; break
        self.lbl_speed.setText(f"{self.playback_speed:g}x")
        self.restart_timer()

    def jump_to_frame(self):
        target_file = self.file_input.text().strip()
        target_frame = self.frame_input.value()
        idx = -1
        for i, path in enumerate(self.video_files):
            if os.path.basename(path) == target_file: idx = i; break
        if idx == -1: return QMessageBox.warning(self, "未找到", f"视频列表中没有文件：{target_file}")
        if idx != self.current_video_index: self.load_video_by_index(idx)
        if 0 <= target_frame < self.total_frames:
            self.seek_frame(target_frame)
            self.pause()
        else: QMessageBox.warning(self, "帧号无效", f"帧号必须在 0 到 {self.total_frames - 1} 之间")

#================= 主窗口：帮助 Tab =================
class HelpTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        browser = QTextBrowser()
        browser.setOpenExternalLinks(True)
        browser.setStyleSheet("QTextBrowser { background: #ffffff; border: 1px solid #d9d9d9; border-radius: 4px; }")

        # ---------- 通用样式片段（QTextBrowser 富文本兼容） ----------
        SEC = ('<table width="100%" cellpadding="10" cellspacing="0" bgcolor="#e6f7ff" border="0">'
               '<tr><td><span style="color:#0958d9; font-size:16px; font-weight:bold;">{title}</span></td></tr></table>')
        SP = '<p style="margin:6px 0 12px 0;">&nbsp;</p>'

        help_html = """
        <style>
            body { font-family: 'Microsoft YaHei', sans-serif; font-size: 14px; line-height: 1.7; color: #333333; }
            p { margin: 6px 0; }
            ul, ol { margin: 6px 0 12px 22px; }
            li { margin-bottom: 5px; }
            table { margin: 6px 0 14px 0; }
            a { color: #1890ff; text-decoration: none; }
        </style>
        <!-- ===== 顶部横幅 ===== -->
        <table width="100%" cellpadding="18" cellspacing="0" bgcolor="#1890ff" border="0">
            <tr><td>
                <span style="color:#ffffff; font-size:22px; font-weight:bold;">📖 视频画面变化检测（VidChange V3.0）工具 · 使用帮助</span><br>
                <span style="color:#e6f4ff; font-size:13px;">基于背景减除（MOG2（OpenCV） / KNN（OpenCV） / ViBe+）＋帧间差分，自动分析画面像素变化，超过阈值自动截取关键帧。适合监控视频筛查、异常画面快速检索。</span>
            </td></tr>
        </table>
        <!-- ===== 目录 ===== -->
        <table width="100%" cellpadding="8" cellspacing="0" bgcolor="#f5f7fa" border="0">
            <tr><td>
                <span style="color:#666666; font-weight:bold;">快速跳转：</span>
                <a href="#s1">① 快速上手</a> · <a href="#s2">② 场景推荐参数</a> · <a href="#s3">③ 参数详解</a> ·
                <a href="#s4">④ 处理倍速</a> · <a href="#s5">⑤ 后台/并行</a> · <a href="#s6">⑥ 结果查看器</a> ·
                <a href="#s7">⑦ 截图与日志</a> · <a href="#s8">⑧ 常见问题</a> · <a href="#s9">⑨ 关于</a>
            </td></tr>
        </table>
        """ + SP + """
        <!-- ===== ① 快速上手 ===== -->
        <a name="s1"></a>
        """ + SEC.format(title="① 快速上手 · 七步完成一次检测") + """
        <ol>
            <li><b>添加视频：</b>在【参数设置】区点击【添加】，选择一个或多个视频文件（支持 MP4 / AVI / MOV / MKV / WMV / FLV / WebM / MPEG / MPG / VOB / TS / M2TS 等 PyAV/FFmpeg 可解码格式），列表选中后可以【移除】或【清空】。</li>
            <li><b>选择算法：</b>在【检测算法】下拉框选择 MOG2、KNN 或 ViBe+，UI会自动显示对应算法的可调参数。</li>
            <li><b>圈选 ROI（强烈推荐）：</b>选中列表里一个视频 → 点【预览】→ 点【选择 ROI 区域】；弹窗操作：<b>左键加点、右键撤销上一个点、R键清空全部点、滚轮缩放画面</b>；至少3个顶点后点确认，程序只在多边形区域内做变化检测，过滤无关画面干扰。</li>
            <li><b>调节参数：</b>参考场景推荐参数，先用一小段视频测试，观察截图效果再微调。</li>
            <li><b>设置输出路径：</b>截图默认保存到系统图片目录「变化截图」；日志保存位置 Windows：<code>%APPDATA%\\VCD\\检测日志</code>，Linux/macOS：<code>~/.vcd_detector/检测日志</code>，可点击【更改】自定义目录。</li>
            <li><b>开始处理：</b>切换【处理控制】标签，设置处理倍速，按需勾选后台模式、并行处理，点击开始；运行中支持暂停、继续、停止。</li>
            <li><b>查看结果：</b>截图保存到指定文件夹；切换【结果查看】标签页可以直接加载截图，联动原视频回放核对。</li>
        </ol>
        """ + SP + """
        <!-- ===== ② 场景推荐参数 ===== -->
        <a name="s2"></a>
        """ + SEC.format(title="② 按场景选算法与推荐参数（平衡漏报与误报）") + """
        <table width="100%" cellpadding="0" cellspacing="0" border="0">
            <tr>
                <td width="32%" valign="top" bgcolor="#f6ffed" style="border:1px solid #b7eb8a; padding:12px;">
                    <span style="color:#389e0d; font-size:15px; font-weight:bold;">🏠 场景一：固定摄像头（室内）</span><br>
                    <span style="color:#666666; font-size:12px;">光照稳定，背景几乎不动，检测人、物体闯入。</span>
                    <ul>
                        <li><b>推荐算法：</b>MOG2 ＋ 帧间差分</li>
                        <li><b>MOG2 阈值：</b>16 ~ 25</li>
                        <li><b>帧间差分阈值：</b>20 ~ 30</li>
                        <li><b>画面变化阈值：</b>1.0% ~ 3.0%</li>
                        <li><b>截图最小间隔：</b>1.0 ~ 2.0 s</li>
                    </ul>
                    <span style="color:#389e0d; font-size:12px;">MOG2适合静态背景，速度最快，室内监控首选。</span>
                </td>
                <td width="2%" border="0"></td>
                <td width="32%" valign="top" bgcolor="#e6f7ff" style="border:1px solid #91d5ff; padding:12px;">
                    <span style="color:#0958d9; font-size:15px; font-weight:bold;">🏢 场景二：光照渐变/中等复杂</span><br>
                    <span style="color:#666666; font-size:12px;">走廊、大厅，存在光影移动、轻微阴影干扰。</span>
                    <ul>
                        <li><b>推荐算法：</b>KNN ＋ 帧间差分</li>
                        <li><b>KNN 距离阈值：</b>200 ~ 400</li>
                        <li><b>帧间差分阈值：</b>25 ~ 35</li>
                        <li><b>画面变化阈值：</b>2.0% ~ 5.0%</li>
                        <li><b>截图最小间隔：</b>1.0 ~ 2.0 s</li>
                    </ul>
                    <span style="color:#0958d9; font-size:12px;">KNN对光照渐变、阴影有较好抵抗，性能介于MOG2与ViBe+之间。</span>
                </td>
                <td width="2%" border="0"></td>
                <td width="32%" valign="top" bgcolor="#fffbe6" style="border:1px solid #ffe58f; padding:12px;">
                    <span style="color:#d48806; font-size:15px; font-weight:bold;">🌳 场景三：复杂动态环境（室外）</span><br>
                    <span style="color:#666666; font-size:12px;">树叶晃动、水面波纹、云层光照变化，动态噪声多。</span>
                    <ul>
                        <li><b>推荐算法：</b>ViBe+ ＋ 帧间差分（本项目Python手写复现）</li>
                        <li><b>ViBe+ 匹配半径：</b>20 ~ 30</li>
                        <li><b>ViBe+ 样本数：</b>20 ~ 30</li>
                        <li><b>帧间差分阈值：</b>35 ~ 50</li>
                        <li><b>画面变化阈值：</b>5.0% ~ 15.0%</li>
                    </ul>
                    <span style="color:#d48806; font-size:12px;">ViBe+对摇摆树叶、水面这类动态背景抑制能力最强，适合室外场景。</span>
                </td>
            </tr>
        </table>
        <table width="100%" cellpadding="8" cellspacing="0" border="1" bordercolor="#d9d9d9">
            <tr bgcolor="#1890ff"><th><span style="color:#ffffff;">算法</span></th><th><span style="color:#ffffff;">特点</span></th><th><span style="color:#ffffff;">适用</span></th></tr>
            <tr><td><b>MOG2</b></td><td>OpenCV内置，静态背景建模优秀，速度快</td><td>室内固定机位、光照稳定</td></tr>
            <tr><td><b>KNN</b></td><td>OpenCV内置，抗光照渐变、阴影，速度中等</td><td>大厅、走廊，存在光影变化</td></tr>
            <tr><td><b>ViBe+</b></td><td>项目Python实现，抗动态背景噪声强，CPU开销更高</td><td>室外、树木晃动、水面等复杂场景</td></tr>
        </table>
        """ + SP + """
        <!-- ===== ③ 参数详解 ===== -->
        <a name="s3"></a>
        """ + SEC.format(title="③ 检测参数详解") + """
        <table width="100%" cellpadding="8" cellspacing="0" border="1" bordercolor="#d9d9d9">
            <tr bgcolor="#1890ff">
                <th><span style="color:#ffffff;">参数</span></th>
                <th><span style="color:#ffffff;">范围（默认）</span></th>
                <th><span style="color:#ffffff;">调小效果</span></th>
                <th><span style="color:#ffffff;">调大效果</span></th>
            </tr>
            <tr>
                <td><b>MOG2阈值 varThreshold</b></td>
                <td>10 ~ 50（25）</td>
                <td>更加敏感，暗光微小变化也触发，容易误报</td>
                <td>只识别明显变化，过滤噪点与轻微光照波动</td>
            </tr>
            <tr>
                <td><b>KNN距离阈值 dist2Threshold</b></td>
                <td>50 ~ 1000（400）</td>
                <td>更敏感，微小灰度变化就判定前景</td>
                <td>容忍更多光照噪声，降低误触发</td>
            </tr>
            <tr>
                <td><b>ViBe+ 匹配半径</b></td>
                <td>5 ~ 60（20）</td>
                <td>对灰度变化更灵敏，容易受噪声干扰</td>
                <td>容忍光照波动与传感器噪点，鲁棒提升</td>
            </tr>
            <tr>
                <td><b>ViBe+ 样本数</b></td>
                <td>5 ~ 50（20）</td>
                <td>背景模型更新速度快，适合背景持续变动</td>
                <td>背景记忆更强，模型更稳定，CPU消耗上升</td>
            </tr>
            <tr>
                <td><b>帧间差分阈值</b></td>
                <td>5 ~ 60（30）</td>
                <td>捕捉瞬间闯入物体，弥补背景模型“鬼影”缺陷，误报变多</td>
                <td>过滤小幅抖动噪声，但容易漏掉快速闪过目标</td>
            </tr>
            <tr>
                <td><b>画面变化阈值</b><br><span style="color:#999; font-size:12px;">核心过滤条件（%）</span></td>
                <td>0.1% ~ 50%（5%）</td>
                <td>更小就截图；看日志输出“变化比例”来参考调参</td>
                <td>条件更严格，减少误截图，但有可能漏检小物体</td>
            </tr>
            <tr>
                <td><b>截图最小间隔</b></td>
                <td>0.1 ~ 10.0 s（1.0s）</td>
                <td colspan="2">同一个连续事件，最短多少秒才允许再次截图，避免短时间大量重复截图；推荐设置1‑3秒。</td>
            </tr>
            <tr>
                <td><b>压缩处理分辨率</b></td>
                <td>240 ~ 2160p（480p）</td>
                <td>处理速度大幅提升，物体足够大的场景480p足够用</td>
                <td>细节更丰富，但CPU占用会显著升高，不建议直接1080p批量处理</td>
            </tr>
        </table>
        """ + SP + """
        <!-- ===== ④ 处理倍速 ===== -->
        <a name="s4"></a>
        """ + SEC.format(title="④ 处理倍速说明（跳帧提速，高倍速存在漏检风险）") + """
        <table width="100%" cellpadding="8" cellspacing="0" border="1" bordercolor="#d9d9d9">
            <tr bgcolor="#1890ff"><th><span style="color:#ffffff;">档位</span></th><th><span style="color:#ffffff;">取舍说明</span></th><th><span style="color:#ffffff;">适用场景</span></th></tr>
            <tr><td><b>1x</b></td><td>逐帧读取处理，精度最高，不会跳帧</td><td>重要视频，不能漏检</td></tr>
            <tr><td><b>2x</b></td><td>每2帧取1帧处理，速度和精度平衡</td><td>日常精确检测，最常用</td></tr>
            <tr><td><b>4x</b></td><td>每4帧取1帧处理</td><td>监控快速筛查，目标物体不会一闪而过</td></tr>
            <tr><td><b>8x</b></td><td>跳帧较多，速度快，快速移动对象有概率漏检</td><td>粗略过片，只看大幅度变化</td></tr>
            <tr><td><b>16x / 32x</b></td><td>极速粗筛，快速移动物体极易被跳过</td><td>仅用于素材快速浏览，不做严谨检测</td></tr>
        </table>
        <p><span style="color:#d4380d; font-weight:bold;">⚠ 重要提醒：</span>倍速本质是间隔跳帧，速度越高，快速一闪而过的目标越容易漏检；严谨检测建议1x‑2x。</p>
        """ + SP + """
        <!-- ===== ⑤ 后台 / 并行 ===== -->
        <a name="s5"></a>
        """ + SEC.format(title="⑤ 后台模式 与 并行多进程处理") + """
        <table width="100%" cellpadding="12" cellspacing="0" bgcolor="#e6f7ff" border="1" bordercolor="#91d5ff">
            <tr><td>
                <p><b>后台模式：</b>开启后关闭实时预览画面，减少绘图开销，CPU占用下降，处理速度提升；不需要一边看一边处理时建议勾选。</p>
                <p><b>并行处理：</b>开启后使用多进程，同时处理多个视频；进程数设置建议不超过CPU物理核心数，默认2；适合批量一堆视频。</p>
                <p style="color:#d4380d;">⚠ 开启后台模式或并行处理，预览画面将不可用，适合长时间批量后台任务。</p>
            </td></tr>
        </table>
        """ + SP + """
        <!-- ===== ⑥ 结果查看器 ===== -->
        <a name="s6"></a>
        """ + SEC.format(title="⑥ 结果查看器（【结果查看】标签页）") + """
        <ul>
            <li><b>自动同步：</b>检测任务停止/完成后，截图列表会自动加载到左侧缩略图。</li>
            <li><b>截图联动回放：</b>点击左侧截图，程序自动打开原视频并跳转到截图对应的帧，直接回放核对现场。</li>
            <li><b>播放控制：</b>播放、暂停、逐帧上/下一帧、时间轴拖拽、加速减速播放。</li>
            <li><b>帧跳转：</b>输入视频文件名和帧号，点跳转到帧；也可以双击视频列表条目加载视频。</li>
            <li><b>手动截图：</b>播放时可以手动保存当前画面到本地。</li>
        </ul>
        """ + SP + """
        <!-- ===== ⑦ 截图与日志 ===== -->
        <a name="s7"></a>
        """ + SEC.format(title="⑦ 截图与日志说明") + """
        <table width="100%" cellpadding="8" cellspacing="0" border="1" bordercolor="#d9d9d9">
            <tr><th bgcolor="#1890ff"><span style="color:#ffffff;">项目</span></th><th bgcolor="#1890ff"><span style="color:#ffffff;">说明</span></th></tr>
            <tr><td><b>截图命名格式</b></td><td><code>视频名_frame_帧号.jpg</code>，例如 <code>监控录像_frame_1234.jpg</code>；帧号为视频内部帧序号，从1开始计数；对应时间 = 帧号 ÷ 视频帧率。</td></tr>
            <tr><td><b>截图保存路径</b></td><td>默认：系统图片目录下「变化截图」文件夹；输出设置中支持自定义路径。</td></tr>
            <tr><td><b>日志保存路径</b></td><td>Windows：<code>%APPDATA%\\VCD\\检测日志</code>；Linux/macOS：<code>~/.vcd_detector/检测日志</code>；记录运行日志、异常报错。</td></tr>
            <tr><td><b>自动日志清理</b></td><td>程序启动时自动删除超过7天的旧日志，防止日志文件夹无限膨胀。</td></tr>
        </table>
        """ + SP + """
        <!-- ===== ⑧ FAQ常见问题 ===== -->
        <a name="s8"></a>
        """ + SEC.format(title="⑧ 常见问题 FAQ") + """
        <p><span style="color:#0958d9; font-weight:bold;">Q1：误报太多，生成大量无关截图怎么办？</span><br>
        A：①提高【画面变化阈值】；②调大算法阈值（MOG2/KNN/ViBe+）；③提高帧间差分阈值；④使用ROI圈选，把树叶、水面等干扰区域排除在外。</p>

        <p><span style="color:#0958d9; font-weight:bold;">Q2：明显画面变化，程序没有截图（漏检）？</span><br>
        A：①降低【画面变化阈值】；②降低算法对应阈值；③降低帧间差分阈值；④降低处理倍速，不要使用8x以上高倍速；⑤适当提高压缩处理分辨率。</p>

        <p><span style="color:#0958d9; font-weight:bold;">Q3：处理速度很慢，CPU占用很高？</span><br>
        A：①降低压缩分辨率（720p →480p/240p）；②调高处理倍速；③勾选后台模式关闭预览；④ViBe+算法CPU开销本身高于MOG2/KNN，批量优先选MOG2/KNN。</p>

        <p><span style="color:#0958d9; font-weight:bold;">Q4：无法打开部分视频文件？</span><br>
        A：确认已经安装pyav（pip install av）；部分损坏、特殊编码视频PyAV解码失败会自动降级OpenCV；仍然失败代表文件损坏或者编码不受支持。</p>

        <p><span style="color:#0958d9; font-weight:bold;">Q5：设置ROI之后检测效果反而变差？</span><br>
        A：①ROI多边形需要完整覆盖需要检测的区域；②ROI区域不要过小，建议不小于100×100像素；③多边形尽量不要紧贴画面边缘，留出少量边距；可以临时取消ROI做对比测试。</p>

        <p><span style="color:#0958d9; font-weight:bold;">Q6：截图文件名里 frame_xxxx 的数字是什么含义？</span><br>
        A：代表视频内部帧序号，从1开始；例如 frame_600，帧率25fps，对应时间 = 600 ÷ 25 =24秒。</p>

        <p><span style="color:#0958d9; font-weight:bold;">Q7：处理中途能不能修改参数？</span><br>
        A：可以，先点【暂停】，修改参数，再点继续；切换检测算法会重置背景模型，会短暂重新初始化。</p>

        <p><span style="color:#0958d9; font-weight:bold;">Q8：怎么挑选最合适我的算法？</span><br>
        A：室内固定监控优先MOG2；走廊大厅有光影变化优先KNN；室外树叶、水面晃动优先ViBe+；可以截取一小段测试视频，三个算法分别跑一遍对比截图质量。</p>
        """ + SP + """
        <!-- ===== ⑨ 关于本软件 ===== -->
        <a name="s9"></a>
        """ + SEC.format(title="⑨ 技术信息、依赖与免责声明") + """
        <table width="100%" cellpadding="10" cellspacing="0" bgcolor="#f5f7fa" border="0">
            <tr><td style="color:#666666; font-size:12px;">
                <b>技术架构：</b><br>
                • UI界面：Python PySide6<br>
                • 图像底层库：OpenCV‑Python；<br>
                • 视频解码：PyAV(ffmpeg)优先，失败自动降级OpenCV VideoCapture<br>
                • 运行平台：Windows10/11 64位；理论支持Linux/macOS（未充分测试）<br>
                • Python依赖： opencv-python-headless、pyside6、av(pyav)、numpy<br>
                <br>
                <b>安装依赖命令：</b><br>
                <code>pip install PySide6  numpy  av  opencv-python-headless</code>
                <br><br>
                <b>免责声明：</b><br>
                VidChange V3.0 为开源免费工具，仅供个人学习、研究使用，禁止商用；使用本软件请遵守当地法律法规。开发者不对软件使用产生的任何直接或间接损失承担责任。<br>
                Bug反馈：geckotao@hotmail.com 或 <a href="https://github.com/geckotao/Video-Change-Detection">github</a>
            </td></tr>
        </table>
        """
        browser.setHtml(help_html)
        layout.addWidget(browser)


#================= 主窗口整合 =================
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("视频画面变化检测(V3.0) by geckotao")
        self.resize(1400, 900)
        if getattr(sys, 'frozen', False):
            base_dir = os.path.dirname(sys.executable)
        else:
            base_dir = os.path.dirname(os.path.abspath(__file__))
        icon_path = os.path.join(base_dir, "vcd.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        self.setStyleSheet("""
            QMainWindow { background-color: #f5f7fa; }
            QGroupBox { font-weight: bold; border: 1px solid #d9d9d9; border-radius: 4px; margin-top: 10px; padding-top: 15px; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
            QPushButton { background-color: #ffffff; border: 1px solid #d9d9d9; border-radius: 4px; padding: 6px 12px; }
            QPushButton:hover { background-color: #e6f7ff; border-color: #1890ff; }
            QTabWidget::pane { border: 1px solid #d9d9d9; background: white; }
            QTabBar::tab { background: #f0f0f0; padding: 10px 25px; border: 1px solid #d9d9d9; border-bottom: none; font-weight: bold; }
            QTabBar::tab:selected { background: white; border-bottom: 2px solid #1890ff; color: #1890ff; }
        """)

        tabs = QTabWidget()
        self.detector_tab = DetectorTab()
        self.viewer_tab = ViewerTab()
        self.help_tab = HelpTab()
        self.detector_tab.detection_finished.connect(self.viewer_tab.sync_from_detector)
        tabs.addTab(self.detector_tab, "🔍 变化率检测")
        tabs.addTab(self.viewer_tab, "🎬 结果查看")
        tabs.addTab(self.help_tab, "❓ 使用帮助")
        self.setCentralWidget(tabs)

    def closeEvent(self, event):
        # 关闭前停止检测任务，终止子进程，防止exe残留后台
        if self.detector_tab.processing:
            self.detector_tab.stop_processing()
        # 释放detector内部资源、日志句柄
        self.detector_tab.closeEvent(event)
        event.accept()

if __name__ == "__main__":
    if os.name == 'nt':
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("vcd_detector.app.1")
        from multiprocessing import freeze_support
        freeze_support()
        try: ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except: pass
        
    app = QApplication(sys.argv)
    if sys.platform == 'win32':
        # 开启 Windows 高精度定时器
        import ctypes
        winmm = ctypes.WinDLL('winmm')
        winmm.timeBeginPeriod(1) 

    app.setFont(QFont("Microsoft YaHei", 10))
    window = MainWindow()
    window.show()
    sys.exit(app.exec())