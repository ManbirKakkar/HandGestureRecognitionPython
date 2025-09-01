#!/usr/bin/env python3
"""
Improved Hand Gesture Recognition System
A real-time hand gesture recognition application with enhanced hand detection
that focuses specifically on hands with landmark points for better accuracy.

Author: AI Assistant
Date: 2024
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont
import threading
import time
import os
from datetime import datetime
import pygame
import math

class ImprovedHandGestureRecognizer:
    """
    Improved Hand Gesture Recognition Class
    Detects and classifies hand gestures using enhanced hand detection
    """
    
    def __init__(self):
        # Enhanced gesture definitions with more emojis
        self.gestures = {
            'thumbs_up': '👍 Thumbs Up',
            'thumbs_down': '👎 Thumbs Down',
            'peace': '✌️ Peace',
            'fist': '✊ Fist',
            'open_palm': '🖐️ Open Palm',
            'pointing': '☝️ Pointing',
            'ok_sign': '👌 OK Sign',
            'rock_on': '🤘 Rock On',
            'victory': '✌️ Victory',
            'wave': '👋 Wave',
            'heart': '💖 Heart',
            'phone': '📞 Phone',
            'gun': '🔫 Gun',
            'spider_man': '🕷️ Spider-Man',
            'money': '💰 Money',
            'love': '❤️ Love',
            'stop': '🛑 Stop',
            'go': '🟢 Go',
            'number_1': '1️⃣ One',
            'number_2': '2️⃣ Two',
            'number_3': '3️⃣ Three',
            'number_4': '4️⃣ Four',
            'number_5': '5️⃣ Five',
            'unknown': '❓ Unknown'
        }
        
        # Initialize pygame for volume control
        pygame.mixer.init()
        
        # Hand detection parameters
        self.min_hand_area = 8000  # Minimum area for hand detection
        self.max_hand_area = 50000  # Maximum area for hand detection
        self.aspect_ratio_range = (0.5, 2.0)  # Hand aspect ratio range
        
        # Gesture confidence tracking
        self.gesture_confidence = {}
        self.confidence_threshold = 0.6
        
        # Hand tracking for stability
        self.previous_hand_center = None
        self.hand_stability_threshold = 30
        
    def create_hand_mask(self, frame):
        """Create a mask specifically for hand detection"""
        # Convert to HSV color space
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define multiple skin color ranges for better detection
        skin_ranges = [
            # Light skin tones
            (np.array([0, 20, 70], dtype=np.uint8), np.array([20, 255, 255], dtype=np.uint8)),
            # Medium skin tones
            (np.array([0, 30, 60], dtype=np.uint8), np.array([20, 255, 255], dtype=np.uint8)),
            # Darker skin tones
            (np.array([0, 50, 50], dtype=np.uint8), np.array([20, 255, 255], dtype=np.uint8)),
            # Additional range for better coverage
            (np.array([0, 40, 60], dtype=np.uint8), np.array([20, 255, 255], dtype=np.uint8))
        ]
        
        # Combine multiple skin masks
        combined_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        for lower, upper in skin_ranges:
            mask = cv2.inRange(hsv, lower, upper)
            combined_mask = cv2.bitwise_or(combined_mask, mask)
        
        return combined_mask
    
    def filter_hand_contours(self, contours, frame_shape):
        """Filter contours to find only hand-like shapes"""
        hand_contours = []
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Check area constraints
            if area < self.min_hand_area or area > self.max_hand_area:
                continue
            
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = float(w) / h if h > 0 else 0
            
            # Check aspect ratio (hands are typically wider than tall)
            if aspect_ratio < self.aspect_ratio_range[0] or aspect_ratio > self.aspect_ratio_range[1]:
                continue
            
            # Check if contour is in the lower part of the frame (where hands typically are)
            frame_height = frame_shape[0]
            if y < frame_height * 0.3:  # Skip contours in the upper 30% of frame
                continue
            
            # Calculate solidity (area ratio to convex hull)
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / hull_area if hull_area > 0 else 0
            
            # Hands typically have solidity between 0.3 and 0.9
            if solidity < 0.3 or solidity > 0.9:
                continue
            
            # Check if contour is not too circular (hands are not perfectly circular)
            perimeter = cv2.arcLength(contour, True)
            circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
            
            if circularity > 0.8:  # Too circular, likely not a hand
                continue
            
            hand_contours.append(contour)
        
        return hand_contours
    
    def find_best_hand_contour(self, hand_contours, frame_shape):
        """Find the best hand contour based on position and size"""
        if not hand_contours:
            return None
        
        best_contour = None
        best_score = 0
        
        frame_center_x = frame_shape[1] // 2
        frame_center_y = frame_shape[0] // 2
        
        for contour in hand_contours:
            # Calculate contour center
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
            else:
                continue
            
            # Calculate distance from frame center
            distance_from_center = np.sqrt((cx - frame_center_x)**2 + (cy - frame_center_y)**2)
            
            # Calculate area score (prefer larger hands)
            area = cv2.contourArea(contour)
            area_score = min(area / self.max_hand_area, 1.0)
            
            # Calculate position score (prefer hands closer to center)
            max_distance = np.sqrt(frame_center_x**2 + frame_center_y**2)
            position_score = 1.0 - (distance_from_center / max_distance)
            
            # Combined score
            score = area_score * 0.6 + position_score * 0.4
            
            if score > best_score:
                best_score = score
                best_contour = contour
        
        return best_contour
    
    def detect_hand_landmarks(self, contour, frame):
        """Detect key landmarks on the hand contour"""
        if contour is None:
            return None
        
        # Get convex hull and defects
        hull = cv2.convexHull(contour, returnPoints=False)
        defects = cv2.convexityDefects(contour, hull)
        
        landmarks = {}
        
        # Get extreme points
        leftmost = tuple(contour[contour[:, :, 0].argmin()][0])
        rightmost = tuple(contour[contour[:, :, 0].argmax()][0])
        topmost = tuple(contour[contour[:, :, 1].argmin()][0])
        bottommost = tuple(contour[contour[:, :, 1].argmax()][0])
        
        landmarks['extreme_points'] = {
            'left': leftmost,
            'right': rightmost,
            'top': topmost,
            'bottom': bottommost
        }
        
        # Get contour center
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            landmarks['center'] = (cx, cy)
        else:
            landmarks['center'] = None
        
        # Analyze defects for finger detection
        finger_tips = []
        finger_defects = []
        
        if defects is not None:
            for i in range(defects.shape[0]):
                s, e, f, d = defects[i, 0]
                start = tuple(contour[s][0])
                end = tuple(contour[e][0])
                far = tuple(contour[f][0])
                
                # Calculate distances
                a = np.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
                b = np.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
                c = np.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
                
                # Calculate angle
                if b * c > 0:
                    angle = np.arccos((b**2 + c**2 - a**2) / (2 * b * c)) * 57
                    
                    # Filter defects based on angle and distance
                    if angle <= 90 and d > 15000:
                        finger_tips.append(end)
                        finger_defects.append(far)
        
        landmarks['finger_tips'] = finger_tips
        landmarks['finger_defects'] = finger_defects
        landmarks['finger_count'] = len(finger_tips)
        
        return landmarks
    
    def draw_hand_landmarks(self, frame, landmarks):
        """Draw landmarks on the hand"""
        if landmarks is None:
            return frame
        
        # Draw extreme points
        for point_name, point in landmarks['extreme_points'].items():
            color = (255, 0, 0)  # Blue
            cv2.circle(frame, point, 8, color, -1)
            cv2.putText(frame, point_name, (point[0] + 10, point[1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # Draw center point
        if landmarks['center']:
            cv2.circle(frame, landmarks['center'], 10, (0, 255, 255), -1)  # Yellow
            cv2.putText(frame, 'C', (landmarks['center'][0] + 15, landmarks['center'][1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Draw finger tips
        for i, tip in enumerate(landmarks['finger_tips']):
            cv2.circle(frame, tip, 6, (0, 255, 0), -1)  # Green
            cv2.putText(frame, f'F{i+1}', (tip[0] + 10, tip[1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Draw finger defects
        for i, defect in enumerate(landmarks['finger_defects']):
            cv2.circle(frame, defect, 4, (0, 0, 255), -1)  # Red
        
        return frame
    
    def recognize_gesture(self, landmarks):
        """
        Recognize hand gesture based on landmarks
        """
        if landmarks is None:
            return 'unknown'
        
        finger_count = landmarks['finger_count']
        extreme_points = landmarks['extreme_points']
        
        # Get hand dimensions
        width = extreme_points['right'][0] - extreme_points['left'][0]
        height = extreme_points['bottom'][1] - extreme_points['top'][1]
        aspect_ratio = width / height if height > 0 else 0
        
        # Enhanced gesture recognition logic
        if finger_count == 0:
            # Check if it's a fist or thumbs down
            if aspect_ratio > 1.2:
                return 'fist'
            else:
                return 'thumbs_down'
        
        elif finger_count == 1:
            # Check if it's pointing up or down
            top_y = extreme_points['top'][1]
            bottom_y = extreme_points['bottom'][1]
            if top_y < bottom_y - 50:  # Pointing up
                return 'pointing'
            else:
                return 'thumbs_down'
        
        elif finger_count == 2:
            # Check for peace sign vs victory
            if len(landmarks['finger_tips']) >= 2:
                # Calculate distance between finger tips
                tip1 = landmarks['finger_tips'][0]
                tip2 = landmarks['finger_tips'][1]
                dist = np.sqrt((tip1[0] - tip2[0])**2 + (tip1[1] - tip2[1])**2)
                
                if dist > 50:
                    return 'peace'
                else:
                    return 'victory'
            return 'peace'
        
        elif finger_count == 3:
            # Check for OK sign vs rock on
            if aspect_ratio < 1.5:
                return 'ok_sign'
            else:
                return 'rock_on'
        
        elif finger_count == 4:
            return 'wave'
        
        elif finger_count >= 5:
            # Check for specific gestures with 5+ fingers
            if aspect_ratio > 1.2:
                return 'open_palm'
            else:
                return 'heart'
        
        return 'unknown'
    
    def preprocess_frame(self, frame):
        """Enhanced preprocessing for better hand detection"""
        # Create hand mask
        hand_mask = self.create_hand_mask(frame)
        
        # Apply morphological operations
        kernel = np.ones((5, 5), np.uint8)
        hand_mask = cv2.dilate(hand_mask, kernel, iterations=2)
        hand_mask = cv2.erode(hand_mask, kernel, iterations=1)
        
        # Apply Gaussian blur to smooth the mask
        hand_mask = cv2.GaussianBlur(hand_mask, (5, 5), 0)
        
        return hand_mask
    
    def find_hand_contour(self, skin_mask, frame):
        """Find the best hand contour with improved filtering"""
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours to find only hand-like shapes
        hand_contours = self.filter_hand_contours(contours, frame.shape)
        
        # Find the best hand contour
        best_contour = self.find_best_hand_contour(hand_contours, frame.shape)
        
        return best_contour

class ImprovedGestureRecognitionApp:
    """
    Improved Application Class with Enhanced Hand Detection
    Provides a beautiful interface with better hand detection
    """
    
    def __init__(self, root):
        self.root = root
        self.root.title("🤖 Improved Hand Gesture Recognition System")
        self.root.geometry("1600x1000")
        self.root.configure(bg='#0f0f23')
        
        # Initialize components
        self.gesture_recognizer = ImprovedHandGestureRecognizer()
        self.cap = None
        self.is_running = False
        self.current_gesture = "unknown"
        self.gesture_history = []
        self.snapshot_count = 0
        self.fps_counter = 0
        self.fps_start_time = time.time()
        
        # Create UI
        self.create_widgets()
        self.setup_styles()
        
    def setup_styles(self):
        """Configure ultra-modern styling for the UI"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure modern colors
        style.configure('Title.TLabel', 
                       font=('Helvetica', 32, 'bold'), 
                       foreground='#00ff88',
                       background='#0f0f23')
        
        style.configure('Gesture.TLabel', 
                       font=('Helvetica', 24, 'bold'), 
                       foreground='#ff6b6b',
                       background='#0f0f23')
        
        style.configure('Stats.TLabel', 
                       font=('Helvetica', 14), 
                       foreground='#a8e6cf',
                       background='#0f0f23')
        
        style.configure('Control.TButton', 
                       font=('Helvetica', 14, 'bold'),
                       padding=20)
        
        style.configure('Modern.TFrame', 
                       background='#1a1a2e')
        
    def create_widgets(self):
        """Create and arrange all UI widgets with ultra-modern design"""
        # Main container with dark theme
        main_frame = tk.Frame(self.root, bg='#0f0f23')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=25, pady=25)
        
        # Title with emoji and subtitle
        title_frame = tk.Frame(main_frame, bg='#0f0f23')
        title_frame.pack(fill=tk.X, pady=(0, 25))
        
        title_label = ttk.Label(title_frame, 
                               text="🤖 Improved Hand Gesture Recognition System", 
                               style='Title.TLabel')
        title_label.pack()
        
        subtitle_label = ttk.Label(title_frame,
                                  text="Enhanced hand detection with landmark points for better accuracy",
                                  style='Stats.TLabel')
        subtitle_label.pack(pady=(10, 0))
        
        # Content frame
        content_frame = tk.Frame(main_frame, bg='#0f0f23')
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel - Video feed with ultra-modern styling
        left_panel = tk.Frame(content_frame, bg='#1a1a2e', relief=tk.FLAT, bd=0)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 20))
        
        # Video container with gradient border effect
        video_container = tk.Frame(left_panel, bg='#16213e', relief=tk.FLAT, bd=3)
        video_container.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        # Video label
        self.video_label = tk.Label(video_container, 
                                   text="🎥 Click 'Start Camera' to begin", 
                                   bg='#16213e', 
                                   fg='#e94560',
                                   font=('Helvetica', 18))
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        # Right panel - Controls and info with ultra-modern design
        right_panel = tk.Frame(content_frame, bg='#1a1a2e', relief=tk.FLAT, bd=0)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(20, 0))
        
        # Control buttons with ultra-modern styling
        control_frame = tk.Frame(right_panel, bg='#1a1a2e')
        control_frame.pack(fill=tk.X, padx=20, pady=20)
        
        # Ultra-modern button styling
        button_style = {'bg': '#e94560', 'fg': 'white', 'font': ('Helvetica', 14, 'bold'),
                       'relief': tk.FLAT, 'bd': 0, 'padx': 25, 'pady': 15}
        
        self.start_button = tk.Button(control_frame, 
                                     text="🎥 Start Camera", 
                                     command=self.start_camera,
                                     **button_style)
        self.start_button.pack(fill=tk.X, pady=8)
        
        self.stop_button = tk.Button(control_frame, 
                                   text="⏹️ Stop Camera", 
                                   command=self.stop_camera,
                                   state=tk.DISABLED,
                                   **button_style)
        self.stop_button.pack(fill=tk.X, pady=8)
        
        self.snapshot_button = tk.Button(control_frame, 
                                       text="📸 Take Snapshot", 
                                       command=self.take_snapshot,
                                       **button_style)
        self.snapshot_button.pack(fill=tk.X, pady=8)
        
        # Gesture display with ultra-modern styling
        gesture_frame = tk.Frame(right_panel, bg='#1a1a2e')
        gesture_frame.pack(fill=tk.X, padx=20, pady=20)
        
        ttk.Label(gesture_frame, 
                 text="🎯 Current Gesture:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        self.gesture_label = ttk.Label(gesture_frame, 
                                      text="❓ Unknown", 
                                      style='Gesture.TLabel')
        self.gesture_label.pack(anchor=tk.W, pady=8)
        
        # FPS counter
        self.fps_label = ttk.Label(gesture_frame,
                                  text="📊 FPS: 0",
                                  style='Stats.TLabel')
        self.fps_label.pack(anchor=tk.W, pady=5)
        
        # Detection info
        self.detection_label = ttk.Label(gesture_frame,
                                        text="🔍 Hand Detected: No",
                                        style='Stats.TLabel')
        self.detection_label.pack(anchor=tk.W, pady=5)
        
        # Statistics with ultra-modern design
        stats_frame = tk.Frame(right_panel, bg='#1a1a2e')
        stats_frame.pack(fill=tk.X, padx=20, pady=20)
        
        ttk.Label(stats_frame, 
                 text="📈 Statistics:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        self.stats_label = ttk.Label(stats_frame, 
                                     text="📸 Snapshots: 0\n🎯 Gestures Detected: 0", 
                                     style='Stats.TLabel')
        self.stats_label.pack(anchor=tk.W, pady=8)
        
        # Gesture history with ultra-modern styling
        history_frame = tk.Frame(right_panel, bg='#1a1a2e')
        history_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        ttk.Label(history_frame, 
                 text="📜 Recent Gestures:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        # Create scrollable text widget for history
        history_container = tk.Frame(history_frame, bg='#16213e')
        history_container.pack(fill=tk.BOTH, expand=True, pady=8)
        
        self.history_text = tk.Text(history_container, 
                                   height=12, 
                                   bg='#16213e', 
                                   fg='#a8e6cf',
                                   font=('Helvetica', 11),
                                   wrap=tk.WORD,
                                   relief=tk.FLAT,
                                   bd=0)
        scrollbar = ttk.Scrollbar(history_container, orient=tk.VERTICAL, command=self.history_text.yview)
        self.history_text.configure(yscrollcommand=scrollbar.set)
        
        self.history_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8, pady=8)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=8)
        
        # Enhanced instructions
        instructions_frame = tk.Frame(right_panel, bg='#1a1a2e')
        instructions_frame.pack(fill=tk.X, padx=20, pady=20)
        
        ttk.Label(instructions_frame, 
                 text="📖 Hand Detection Tips:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        instructions_text = """
• 🖐️ Keep your hand clearly visible
• 📍 Position hand in lower part of frame
• 💡 Ensure good lighting conditions
• 🎯 Avoid showing face in camera
• 📏 Hand should be medium size (not too small/large)
• 🔍 Look for colored landmark points on hand
        """
        
        instruction_label = ttk.Label(instructions_frame, 
                                     text=instructions_text, 
                                     style='Stats.TLabel',
                                     justify=tk.LEFT)
        instruction_label.pack(anchor=tk.W, pady=8)
        
    def start_camera(self):
        """Start the webcam feed"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Error", "Could not open webcam!")
                return
            
            self.is_running = True
            self.start_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            
            # Start video processing thread
            self.video_thread = threading.Thread(target=self.process_video, daemon=True)
            self.video_thread.start()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start camera: {str(e)}")
    
    def stop_camera(self):
        """Stop the webcam feed"""
        self.is_running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        
        self.start_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
        self.video_label.config(text="🎥 Click 'Start Camera' to begin")
    
    def process_video(self):
        """Process video frames and detect gestures with improved hand detection"""
        while self.is_running:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    # Flip frame horizontally for mirror effect
                    frame = cv2.flip(frame, 1)
                    
                    # Preprocess frame for hand detection
                    skin_mask = self.gesture_recognizer.preprocess_frame(frame)
                    
                    # Find hand contour with improved filtering
                    hand_contour = self.gesture_recognizer.find_hand_contour(skin_mask, frame)
                    
                    # Detect hand landmarks
                    landmarks = None
                    if hand_contour is not None:
                        landmarks = self.gesture_recognizer.detect_hand_landmarks(hand_contour, frame)
                        
                        # Draw hand contour and landmarks
                        cv2.drawContours(frame, [hand_contour], -1, (0, 255, 0), 3)
                        frame = self.gesture_recognizer.draw_hand_landmarks(frame, landmarks)
                        
                        # Update detection status
                        self.detection_label.config(text="🔍 Hand Detected: Yes")
                        
                        # Recognize gesture
                        gesture = self.gesture_recognizer.recognize_gesture(landmarks)
                        self.current_gesture = gesture
                        
                        # Add to history
                        self.add_to_history(gesture)
                        
                        # Handle gesture actions
                        self.handle_gesture_action(gesture)
                    else:
                        self.detection_label.config(text="🔍 Hand Detected: No")
                        self.current_gesture = "unknown"
                    
                    # Add gesture text to frame with enhanced styling
                    gesture_text = self.gesture_recognizer.gestures.get(self.current_gesture, "❓ Unknown")
                    
                    # Create a background rectangle for text
                    text_size = cv2.getTextSize(gesture_text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0]
                    cv2.rectangle(frame, (10, 10), (10 + text_size[0] + 20, 10 + text_size[1] + 20), 
                                (0, 0, 0), -1)
                    cv2.putText(frame, gesture_text, (20, 40), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                    
                    # Calculate FPS
                    self.fps_counter += 1
                    if time.time() - self.fps_start_time >= 1.0:
                        fps = self.fps_counter
                        self.fps_counter = 0
                        self.fps_start_time = time.time()
                        self.fps_label.config(text=f"📊 FPS: {fps}")
                    
                    # Convert frame for tkinter
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_pil = Image.fromarray(frame_rgb)
                    
                    # Resize frame to fit in UI
                    frame_pil = frame_pil.resize((800, 600), Image.Resampling.LANCZOS)
                    frame_tk = ImageTk.PhotoImage(frame_pil)
                    
                    # Update video label
                    self.video_label.config(image=frame_tk)
                    self.video_label.image = frame_tk
                    
                    # Update gesture label
                    self.gesture_label.config(text=gesture_text)
                    
                    # Update statistics
                    self.update_statistics()
            
            time.sleep(0.03)  # ~30 FPS
    
    def add_to_history(self, gesture):
        """Add gesture to history with timestamp"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        gesture_text = self.gesture_recognizer.gestures.get(gesture, "❓ Unknown")
        history_entry = f"[{timestamp}] {gesture_text}\n"
        
        # Add to history list (keep last 30 entries)
        self.gesture_history.append(history_entry)
        if len(self.gesture_history) > 30:
            self.gesture_history.pop(0)
        
        # Update history display
        self.history_text.delete(1.0, tk.END)
        for entry in self.gesture_history:
            self.history_text.insert(tk.END, entry)
        
        # Auto-scroll to bottom
        self.history_text.see(tk.END)
    
    def handle_gesture_action(self, gesture):
        """Handle specific actions for detected gestures"""
        if gesture == 'open_palm':
            # Increase volume
            try:
                current_volume = pygame.mixer.music.get_volume()
                new_volume = min(1.0, current_volume + 0.1)
                pygame.mixer.music.set_volume(new_volume)
            except:
                pass
        
        elif gesture == 'fist':
            # Decrease volume
            try:
                current_volume = pygame.mixer.music.get_volume()
                new_volume = max(0.0, current_volume - 0.1)
                pygame.mixer.music.set_volume(new_volume)
            except:
                pass
        
        elif gesture == 'thumbs_up':
            # Mute/unmute
            try:
                current_volume = pygame.mixer.music.get_volume()
                if current_volume > 0:
                    pygame.mixer.music.set_volume(0.0)
                else:
                    pygame.mixer.music.set_volume(0.5)
            except:
                pass
    
    def take_snapshot(self):
        """Take a snapshot of the current frame"""
        if self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                # Create snapshots directory if it doesn't exist
                if not os.path.exists('snapshots'):
                    os.makedirs('snapshots')
                
                # Save snapshot with timestamp and gesture
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                gesture_name = self.current_gesture.replace(' ', '_')
                filename = f"snapshots/snapshot_{timestamp}_{gesture_name}.jpg"
                
                cv2.imwrite(filename, frame)
                self.snapshot_count += 1
                
                messagebox.showinfo("Snapshot Saved", f"📸 Snapshot saved as: {filename}")
                self.update_statistics()
    
    def update_statistics(self):
        """Update statistics display"""
        stats_text = f"📸 Snapshots: {self.snapshot_count}\n🎯 Gestures Detected: {len(self.gesture_history)}"
        self.stats_label.config(text=stats_text)
    
    def on_closing(self):
        """Handle application closing"""
        self.stop_camera()
        self.root.destroy()

def main():
    """Main function to run the application"""
    root = tk.Tk()
    app = ImprovedGestureRecognitionApp(root)
    
    # Set up closing handler
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # Start the application
    root.mainloop()

if __name__ == "__main__":
    main()
