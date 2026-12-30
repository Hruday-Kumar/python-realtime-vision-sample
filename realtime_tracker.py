"""Threaded webcam tracker with calibration, smoothing and session statistics.

Excerpt from a larger project. The web server and account code are left out.
"""

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import cv2
import mediapipe as mp


try:
    import screen_brightness_control as sbc
    HAS_BRIGHTNESS = True
except ImportError:
    HAS_BRIGHTNESS = False
    print("⚠️ screen_brightness_control not available - brightness control disabled")


BASE_DIR = Path(__file__).parent
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374
FONT_SMOOTH = 0.15
BRIGHTNESS_SMOOTH = 0.2
ANALYTICS_FILE = BASE_DIR / "analytics.json"


def load_analytics() -> Dict:
    """Load analytics data"""
    if not ANALYTICS_FILE.exists():
        default = {"sessions": [], "daily_stats": {}}
        save_analytics(default)
        return default
    return json.loads(ANALYTICS_FILE.read_text())


def save_analytics(data: Dict):
    """Save analytics data"""
    ANALYTICS_FILE.write_text(json.dumps(data, indent=2))


class SessionTracker:
    """Track reading session analytics in real-time"""
    
    def __init__(self):
        self.active = False
        self.start_time = None
        self.article = "Unknown"
        self.font_sizes = []
        self.comfort_scores = []
        self.adjustments = 0
        self.strain_events = 0
        self.last_font = 24
    
    def start(self, article: str = "The Future of Human-Computer Interaction"):
        """Start a new session"""
        self.active = True
        self.start_time = time.time()
        self.article = article
        self.font_sizes = []
        self.comfort_scores = []
        self.adjustments = 0
        self.strain_events = 0
        self.last_font = 24
    
    def record(self, font_size: int, comfort: int, eye_openness: float):
        """Record a data point"""
        if not self.active:
            return
        
        self.font_sizes.append(font_size)
        self.comfort_scores.append(comfort)
        
        # Track adjustments
        if abs(font_size - self.last_font) > 1:
            self.adjustments += 1
        self.last_font = font_size
        
        # Track strain events (low eye openness)
        if eye_openness < 8:
            self.strain_events += 1
    
    def end(self, username: str):
        """End session and save to analytics"""
        if not self.active or not self.start_time:
            return
        
        duration = int(time.time() - self.start_time)
        if duration < 5:  # Skip very short sessions
            self.active = False
            return
        
        avg_font = sum(self.font_sizes) / len(self.font_sizes) if self.font_sizes else 24
        avg_comfort = sum(self.comfort_scores) / len(self.comfort_scores) if self.comfort_scores else 75
        
        # Determine comfort rating
        if avg_comfort >= 80:
            rating = "Excellent"
        elif avg_comfort >= 60:
            rating = "Good"
        elif avg_comfort >= 40:
            rating = "Fair"
        else:
            rating = "Poor"
        
        session_data = {
            "username": username,
            "article": self.article,
            "duration": duration,
            "avg_font": round(avg_font),
            "avg_comfort": round(avg_comfort),
            "adjustments": self.adjustments,
            "strain_events": self.strain_events,
            "rating": rating,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Save to analytics
        analytics = load_analytics()
        analytics["sessions"].insert(0, session_data)  # Most recent first
        analytics["sessions"] = analytics["sessions"][:50]  # Keep last 50 sessions
        
        # Update daily stats
        today = time.strftime("%Y-%m-%d")
        if today not in analytics["daily_stats"]:
            analytics["daily_stats"][today] = {
                "total_time": 0,
                "articles_read": 0,
                "avg_comfort": 0,
                "strain_events": 0,
                "comfort_samples": []
            }
        
        daily = analytics["daily_stats"][today]
        daily["total_time"] += duration
        daily["articles_read"] += 1
        daily["strain_events"] += self.strain_events
        daily["comfort_samples"].append(avg_comfort)
        daily["avg_comfort"] = round(sum(daily["comfort_samples"]) / len(daily["comfort_samples"]))
        
        save_analytics(analytics)
        self.active = False
        print(f"📊 Session saved: {duration}s, comfort={avg_comfort:.0f}%, adjustments={self.adjustments}")


session_tracker = SessionTracker()


@dataclass
class DisplayState:
    """Current display state - single source of truth"""
    font_size: int = 24
    brightness: int = 60
    comfort: int = 75
    eye_openness: float = 0.0
    status: str = "Initializing..."
    is_tracking: bool = False
    is_locked: bool = False
    face_detected: bool = False
    camera_on: bool = False
    tracking: bool = False


class EyeTracker:
    """Clean eye tracker with proper start/stop"""
    
    def __init__(self):
        self.camera: Optional[cv2.VideoCapture] = None
        self.face_mesh = None
        self.running = False
        self.thread: Optional[threading.Thread] = None
        
        # Calibration values (will be set per user)
        self.open_value = 12.0
        self.squint_value = 5.0
        
        # Smoothed values
        self._smoothed_font = 24.0
        self._smoothed_brightness = 60.0
        
        # Current state
        self.state = DisplayState()
        
        # Lock for thread safety
        self._lock = threading.Lock()
        
        # Callback for state updates
        self.on_update: Optional[Callable[[DisplayState], None]] = None
    
    def set_calibration(self, open_val: float, squint_val: float):
        """Set calibration values for current user"""
        with self._lock:
            self.open_value = max(open_val, squint_val + 1)
            self.squint_value = squint_val
            print(f"📐 Calibration set: open={self.open_value:.2f}, squint={self.squint_value:.2f}")
    
    def start(self) -> bool:
        """Start the camera and tracking"""
        # Already running? Just return success
        if self.running:
            print("📷 Camera already running")
            return True
        
        # Use lock to prevent race conditions
        with self._lock:
            if self.running:
                return True
            
            print("📷 Starting camera...")
            
            # Release any existing camera first
            if self.camera is not None:
                try:
                    self.camera.release()
                except:
                    pass
                self.camera = None
            
            # Try opening camera with retries
            for attempt in range(3):
                try:
                    self.camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
                    if self.camera.isOpened():
                        break
                    print(f"📷 Camera attempt {attempt + 1} failed, retrying...")
                    time.sleep(0.5)
                except Exception as e:
                    print(f"📷 Camera error: {e}")
                    time.sleep(0.5)
            
            if not self.camera or not self.camera.isOpened():
                print("❌ Failed to open camera after retries")
                self.state.status = "Camera not available"
                self.state.camera_on = False
                return False
            
            # Initialize face mesh
            try:
                self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
            except Exception as e:
                print(f"❌ Failed to init face mesh: {e}")
                self.camera.release()
                self.camera = None
                return False
            
            self.running = True
            self.state.is_tracking = True
            self.state.is_locked = False
            self.state.camera_on = True
            self.state.tracking = True
            self.state.status = "Tracking active"
        
        # Start processing thread outside lock
        self.thread = threading.Thread(target=self._process_loop, daemon=True)
        self.thread.start()
        
        print("✅ Camera started, tracking active")
        return True
    
    def stop(self):
        """Stop the camera completely"""
        if not self.running:
            return
        
        print("📷 Stopping camera...")
        
        self.running = False
        
        # Wait for thread to finish
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        
        # Release camera
        if self.camera:
            self.camera.release()
            self.camera = None
        
        # Close face mesh
        if self.face_mesh:
            self.face_mesh.close()
            self.face_mesh = None
        
        self.state.is_tracking = False
        self.state.camera_on = False
        self.state.tracking = False
        self.state.status = "Camera stopped"
        self.state.face_detected = False
        
        print("✅ Camera stopped")
    
    def lock(self):
        """Lock current values and stop camera"""
        with self._lock:
            self.state.is_locked = True
        self.stop()
        self.state.status = f"LOCKED: {self.state.font_size}px | {self.state.brightness}%"
        print(f"🔒 Locked at font={self.state.font_size}px, brightness={self.state.brightness}%")
    
    def unlock(self):
        """Unlock and resume tracking"""
        with self._lock:
            self.state.is_locked = False
        # Only start if not already running
        if not self.running:
            self.start()
        else:
            self.state.status = "Tracking active"
        print("🔓 Unlocked, tracking resumed")
    
    def _process_loop(self):
        """Main processing loop - runs in separate thread"""
        openness_history = []
        
        while self.running:
            ret, frame = self.camera.read()
            if not ret:
                time.sleep(0.01)
                continue
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process face
            results = self.face_mesh.process(rgb)
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                h, w = frame.shape[:2]
                
                # Calculate eye openness
                openness = self._calculate_openness(landmarks, h)
                openness_history.append(openness)
                if len(openness_history) > 8:
                    openness_history.pop(0)
                
                avg_openness = sum(openness_history) / len(openness_history)
                
                # Map to font size and brightness
                font_size = self._map_value(avg_openness, self.squint_value, self.open_value, 48, 18)
                brightness = self._map_value(avg_openness, self.squint_value, self.open_value, 100, 30)
                comfort = self._map_value(avg_openness, self.squint_value, self.open_value, 40, 100)
                
                # Smooth the values
                self._smoothed_font = self._smoothed_font * (1 - FONT_SMOOTH) + font_size * FONT_SMOOTH
                self._smoothed_brightness = self._smoothed_brightness * (1 - BRIGHTNESS_SMOOTH) + brightness * BRIGHTNESS_SMOOTH
                
                # Update state
                with self._lock:
                    self.state.font_size = int(self._smoothed_font)
                    self.state.brightness = int(self._smoothed_brightness)
                    self.state.comfort = int(comfort)
                    self.state.eye_openness = avg_openness
                    self.state.face_detected = True
                    self.state.status = "Tracking active"
                
                # Record data for analytics
                session_tracker.record(
                    font_size=int(self._smoothed_font),
                    comfort=int(comfort),
                    eye_openness=avg_openness
                )
                
                # Apply system brightness
                if HAS_BRIGHTNESS:
                    try:
                        sbc.set_brightness(int(self._smoothed_brightness))
                    except:
                        pass
            else:
                with self._lock:
                    self.state.face_detected = False
                    self.state.status = "Face not detected"
                    self.state.eye_openness = 0
            
            # Notify callback
            if self.on_update:
                self.on_update(self.state)
            
            time.sleep(0.033)  # ~30 FPS
    
    def _calculate_openness(self, landmarks, height: int) -> float:
        """Calculate eye openness from landmarks"""
        # Left eye
        left_top = landmarks[LEFT_EYE_TOP].y * height
        left_bottom = landmarks[LEFT_EYE_BOTTOM].y * height
        left_open = abs(left_bottom - left_top)
        
        # Right eye
        right_top = landmarks[RIGHT_EYE_TOP].y * height
        right_bottom = landmarks[RIGHT_EYE_BOTTOM].y * height
        right_open = abs(right_bottom - right_top)
        
        return (left_open + right_open) / 2
    
    def _map_value(self, value: float, in_min: float, in_max: float, out_min: float, out_max: float) -> float:
        """Map value from one range to another"""
        if in_max == in_min:
            return out_min
        ratio = (value - in_min) / (in_max - in_min)
        ratio = max(0, min(1, ratio))
        return out_min + ratio * (out_max - out_min)
    
    def get_state(self) -> DisplayState:
        """Get current state (thread-safe)"""
        with self._lock:
            return DisplayState(
                font_size=self.state.font_size,
                brightness=self.state.brightness,
                comfort=self.state.comfort,
                eye_openness=self.state.eye_openness,
                status=self.state.status,
                is_tracking=self.state.is_tracking,
                is_locked=self.state.is_locked,
                face_detected=self.state.face_detected
            )
