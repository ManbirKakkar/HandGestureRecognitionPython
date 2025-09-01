#!/usr/bin/env python3
"""
MediaPipe Hand Gesture Recognition System
A real-time hand gesture recognition application using MediaPipe for accurate
hand detection with 21 landmark points and enhanced gesture recognition.

Based on: https://gautamaditee.medium.com/hand-recognition-using-opencv-a7b109941c88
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
import mediapipe as mp

class MediaPipeHandGestureRecognizer:
    """
    MediaPipe Hand Gesture Recognition Class
    Detects and classifies hand gestures using MediaPipe's 21 landmark points
    """
    
    def __init__(self, mode=False, max_hands=2, detection_con=0.7, track_con=0.5):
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
        
        # MediaPipe initialization
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Configure MediaPipe Hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=mode,
            max_num_hands=max_hands,
            min_detection_confidence=detection_con,
            min_tracking_confidence=track_con
        )
        
        # Finger tip IDs (MediaPipe landmark indices)
        self.tip_ids = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky tips
        
        # Gesture confidence tracking
        self.gesture_confidence = {}
        self.confidence_threshold = 0.6
        
        # Hand tracking for stability
        self.previous_hand_center = None
        self.hand_stability_threshold = 30
        
    def find_hands(self, frame, draw=True):
        """Detect hands using MediaPipe"""
        # Convert BGR to RGB
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the image
        self.results = self.hands.process(img_rgb)
        
        # Draw landmarks if requested
        if self.results.multi_hand_landmarks and draw:
            for hand_landmarks in self.results.multi_hand_landmarks:
                # Draw landmarks
                self.mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
        
        return frame
    
    def find_position(self, frame, hand_no=0, draw=True):
        """Get hand landmark positions"""
        x_list = []
        y_list = []
        bbox = []
        self.lm_list = []
        
        if self.results.multi_hand_landmarks:
            if len(self.results.multi_hand_landmarks) > hand_no:
                my_hand = self.results.multi_hand_landmarks[hand_no]
                
                for id, lm in enumerate(my_hand.landmark):
                    h, w, c = frame.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    x_list.append(cx)
                    y_list.append(cy)
                    self.lm_list.append([id, cx, cy])
                    
                    if draw:
                        cv2.circle(frame, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
                
                # Calculate bounding box
                if x_list and y_list:
                    xmin, xmax = min(x_list), max(x_list)
                    ymin, ymax = min(y_list), max(y_list)
                    bbox = [xmin, ymin, xmax, ymax]
                    
                    if draw:
                        cv2.rectangle(frame, (xmin - 20, ymin - 20), (xmax + 20, ymax + 20),
                                    (0, 255, 0), 2)
        
        return self.lm_list, bbox
    
    def find_fingers_up(self):
        """Detect which fingers are extended"""
        fingers = []
        
        if len(self.lm_list) > 0:
            # Thumb (check horizontal position)
            if self.lm_list[self.tip_ids[0]][1] > self.lm_list[self.tip_ids[0] - 1][1]:
                fingers.append(1)
            else:
                fingers.append(0)
            
            # Other fingers (check vertical position)
            for id in range(1, 5):
                if self.lm_list[self.tip_ids[id]][2] < self.lm_list[self.tip_ids[id] - 2][2]:
                    fingers.append(1)
                else:
                    fingers.append(0)
        
        return fingers
    
    def find_distance(self, p1, p2, frame, draw=True, r=15, t=3):
        """Calculate distance between two points"""
        if len(self.lm_list) > max(p1, p2):
            x1, y1 = self.lm_list[p1][1:]
            x2, y2 = self.lm_list[p2][1:]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            
            if draw:
                cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), t)
                cv2.circle(frame, (x1, y1), r, (255, 0, 255), cv2.FILLED)
                cv2.circle(frame, (x2, y2), r, (255, 0, 0), cv2.FILLED)
                cv2.circle(frame, (cx, cy), r, (0, 0, 255), cv2.FILLED)
            
            length = math.hypot(x2 - x1, y2 - y1)
            return length, frame, [x1, y1, x2, y2, cx, cy]
        
        return 0, frame, [0, 0, 0, 0, 0, 0]
    
    def get_hand_landmarks(self, frame, hand_no=0):
        """Get comprehensive hand landmark information"""
        landmarks = {}
        
        if self.results.multi_hand_landmarks:
            if len(self.results.multi_hand_landmarks) > hand_no:
                hand_landmarks = self.results.multi_hand_landmarks[hand_no]
                
                # Get all 21 landmarks
                landmarks['points'] = []
                for id, lm in enumerate(hand_landmarks.landmark):
                    h, w, c = frame.shape
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    landmarks['points'].append([id, cx, cy])
                
                # Get finger states
                landmarks['fingers'] = self.find_fingers_up()
                
                # Get hand type (left/right)
                landmarks['hand_type'] = self.results.multi_handedness[hand_no].classification[0].label
                
                # Calculate hand center
                if landmarks['points']:
                    x_coords = [point[1] for point in landmarks['points']]
                    y_coords = [point[2] for point in landmarks['points']]
                    landmarks['center'] = [int(np.mean(x_coords)), int(np.mean(y_coords))]
                
                return landmarks
        
        return None
    
    def recognize_gesture(self, landmarks):
        """
        Recognize hand gesture based on MediaPipe landmarks
        """
        if landmarks is None or not landmarks['points']:
            return 'unknown'
        
        fingers = landmarks['fingers']
        points = landmarks['points']
        
        # Enhanced gesture recognition using MediaPipe landmarks
        if len(fingers) >= 5:
            # All fingers closed
            if sum(fingers) == 0:
                return 'fist'
            
            # All fingers open
            elif sum(fingers) == 5:
                return 'open_palm'
            
            # Thumbs up (only thumb extended)
            elif fingers[0] == 1 and sum(fingers[1:]) == 0:
                return 'thumbs_up'
            
            # Thumbs down (thumb pointing down)
            elif fingers[0] == 0 and sum(fingers[1:]) == 0:
                return 'thumbs_down'
            
            # Pointing (only index finger)
            elif fingers[1] == 1 and sum(fingers[:1] + fingers[2:]) == 0:
                return 'pointing'
            
            # Peace sign (index and middle)
            elif fingers[1] == 1 and fingers[2] == 1 and sum(fingers[:1] + fingers[3:]) == 0:
                return 'peace'
            
            # Victory sign (index and middle with different spacing)
            elif fingers[1] == 1 and fingers[2] == 1 and sum(fingers[:1] + fingers[3:]) == 0:
                # Check distance between index and middle finger tips
                if len(points) > 12:
                    index_tip = points[8]  # Index finger tip
                    middle_tip = points[12]  # Middle finger tip
                    distance = math.hypot(index_tip[1] - middle_tip[1], index_tip[2] - middle_tip[2])
                    if distance < 50:  # Close together
                        return 'victory'
                    else:
                        return 'peace'
            
            # OK sign (thumb and index forming circle)
            elif fingers[0] == 1 and fingers[1] == 1 and sum(fingers[2:]) == 0:
                # Check if thumb and index are close (forming circle)
                if len(points) > 8:
                    thumb_tip = points[4]  # Thumb tip
                    index_tip = points[8]  # Index tip
                    distance = math.hypot(thumb_tip[1] - index_tip[1], thumb_tip[2] - index_tip[2])
                    if distance < 40:  # Close enough to form circle
                        return 'ok_sign'
            
            # Rock on (index and pinky)
            elif fingers[1] == 1 and fingers[4] == 1 and sum(fingers[:1] + fingers[2:4]) == 0:
                return 'rock_on'
            
            # Wave (4 fingers extended)
            elif sum(fingers[1:]) == 4 and fingers[0] == 0:
                return 'wave'
            
            # Heart (all fingers except middle)
            elif fingers[0] == 1 and fingers[1] == 1 and fingers[3] == 1 and fingers[4] == 1 and fingers[2] == 0:
                return 'heart'
            
            # Number gestures
            elif sum(fingers) == 1:
                return 'number_1'
            elif sum(fingers) == 2:
                return 'number_2'
            elif sum(fingers) == 3:
                return 'number_3'
            elif sum(fingers) == 4:
                return 'number_4'
        
        return 'unknown'
    
    def draw_hand_info(self, frame, landmarks):
        """Draw additional hand information on frame"""
        if landmarks is None:
            return frame
        
        # Draw hand type
        if 'hand_type' in landmarks:
            hand_type = landmarks['hand_type']
            cv2.putText(frame, f"Hand: {hand_type}", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Draw finger count
        if 'fingers' in landmarks:
            finger_count = sum(landmarks['fingers'])
            cv2.putText(frame, f"Fingers: {finger_count}", (10, 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Draw hand center
        if 'center' in landmarks:
            center = landmarks['center']
            cv2.circle(frame, center, 10, (0, 255, 255), -1)
            cv2.putText(frame, "C", (center[0] + 15, center[1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        return frame

class MediaPipeGestureRecognitionApp:
    """
    MediaPipe Application Class with Enhanced Hand Detection
    Provides a beautiful interface with MediaPipe hand detection
    """
    
    def __init__(self, root):
        self.root = root
        self.root.title("🤖 MediaPipe Hand Gesture Recognition System")
        self.root.geometry("1600x1000")
        self.root.configure(bg='#0f0f23')
        
        # Initialize components
        self.gesture_recognizer = MediaPipeHandGestureRecognizer()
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
                               text="🤖 MediaPipe Hand Gesture Recognition System", 
                               style='Title.TLabel')
        title_label.pack()
        
        subtitle_label = ttk.Label(title_frame,
                                  text="Advanced hand detection using MediaPipe's 21 landmark points",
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
        
        # Hand type info
        self.hand_type_label = ttk.Label(gesture_frame,
                                        text="🤚 Hand Type: None",
                                        style='Stats.TLabel')
        self.hand_type_label.pack(anchor=tk.W, pady=5)
        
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
                 text="📖 MediaPipe Features:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        instructions_text = """
• 🎯 21 landmark points detection
• 🤚 Left/Right hand recognition
• 📍 Precise finger tracking
• 🔍 Real-time hand detection
• 🎨 Beautiful landmark visualization
• ⚡ High accuracy recognition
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
        """Process video frames and detect gestures with MediaPipe"""
        while self.is_running:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    # Flip frame horizontally for mirror effect
                    frame = cv2.flip(frame, 1)
                    
                    # Detect hands using MediaPipe
                    frame = self.gesture_recognizer.find_hands(frame)
                    
                    # Get hand landmarks
                    landmarks = self.gesture_recognizer.get_hand_landmarks(frame)
                    
                    if landmarks is not None:
                        # Update detection status
                        self.detection_label.config(text="🔍 Hand Detected: Yes")
                        
                        # Update hand type
                        hand_type = landmarks.get('hand_type', 'Unknown')
                        self.hand_type_label.config(text=f"🤚 Hand Type: {hand_type}")
                        
                        # Draw additional hand information
                        frame = self.gesture_recognizer.draw_hand_info(frame, landmarks)
                        
                        # Recognize gesture
                        gesture = self.gesture_recognizer.recognize_gesture(landmarks)
                        self.current_gesture = gesture
                        
                        # Add to history
                        self.add_to_history(gesture)
                        
                        # Handle gesture actions
                        self.handle_gesture_action(gesture)
                    else:
                        self.detection_label.config(text="🔍 Hand Detected: No")
                        self.hand_type_label.config(text="🤚 Hand Type: None")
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
    app = MediaPipeGestureRecognitionApp(root)
    
    # Set up closing handler
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # Start the application
    root.mainloop()

if __name__ == "__main__":
    main()
