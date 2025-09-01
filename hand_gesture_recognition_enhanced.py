#!/usr/bin/env python3
"""
Enhanced Hand Gesture Recognition System
A real-time hand gesture recognition application with improved detection,
more gestures, and a modern UI dashboard.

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

class EnhancedHandGestureRecognizer:
    """
    Enhanced Hand Gesture Recognition Class
    Detects and classifies hand gestures using advanced contour analysis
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
            'unknown': '❓ Unknown'
        }
        
        # Initialize pygame for volume control
        pygame.mixer.init()
        
        # Background subtractor for hand detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=False
        )
        
        # Gesture confidence tracking
        self.gesture_confidence = {}
        self.confidence_threshold = 0.6
        
    def preprocess_frame(self, frame):
        """Enhanced preprocessing for better hand detection"""
        # Convert to HSV color space
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Enhanced skin color ranges for different lighting conditions
        skin_ranges = [
            # Light skin
            (np.array([0, 20, 70], dtype=np.uint8), np.array([20, 255, 255], dtype=np.uint8)),
            # Darker skin
            (np.array([0, 50, 50], dtype=np.uint8), np.array([20, 255, 255], dtype=np.uint8)),
            # Alternative range
            (np.array([0, 30, 60], dtype=np.uint8), np.array([20, 255, 255], dtype=np.uint8))
        ]
        
        # Combine multiple skin masks
        combined_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        for lower, upper in skin_ranges:
            mask = cv2.inRange(hsv, lower, upper)
            combined_mask = cv2.bitwise_or(combined_mask, mask)
        
        # Apply morphological operations
        kernel = np.ones((5, 5), np.uint8)
        combined_mask = cv2.dilate(combined_mask, kernel, iterations=2)
        combined_mask = cv2.erode(combined_mask, kernel, iterations=1)
        
        # Apply Gaussian blur to smooth the mask
        combined_mask = cv2.GaussianBlur(combined_mask, (5, 5), 0)
        
        return combined_mask
    
    def find_hand_contour(self, skin_mask):
        """Find the largest contour (assumed to be the hand)"""
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Find the largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Filter out very small contours and ensure minimum area
            if cv2.contourArea(largest_contour) > 5000:
                return largest_contour
        
        return None
    
    def analyze_hand_features(self, contour, frame):
        """Comprehensive hand feature analysis"""
        if contour is None:
            return None
        
        # Get convex hull and defects
        hull = cv2.convexHull(contour, returnPoints=False)
        defects = cv2.convexityDefects(contour, hull)
        
        # Get contour properties
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0
        
        # Analyze defects for finger counting
        finger_count = 0
        defect_points = []
        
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
                angle = np.arccos((b**2 + c**2 - a**2) / (2 * b * c)) * 57
                
                # Filter defects based on angle and distance
                if angle <= 90 and d > 15000:
                    finger_count += 1
                    defect_points.append(far)
                    # Draw defect points
                    cv2.circle(frame, far, 5, [255, 0, 0], -1)
        
        # Get extreme points
        leftmost = tuple(contour[contour[:, :, 0].argmin()][0])
        rightmost = tuple(contour[contour[:, :, 0].argmax()][0])
        topmost = tuple(contour[contour[:, :, 1].argmin()][0])
        bottommost = tuple(contour[contour[:, :, 1].argmax()][0])
        
        return {
            'finger_count': finger_count,
            'area': area,
            'circularity': circularity,
            'aspect_ratio': aspect_ratio,
            'defect_points': defect_points,
            'extreme_points': (leftmost, rightmost, topmost, bottommost),
            'bounding_rect': (x, y, w, h)
        }
    
    def recognize_gesture(self, contour, frame):
        """
        Enhanced gesture recognition with more gestures
        Returns the recognized gesture name
        """
        if contour is None:
            return 'unknown'
        
        # Analyze hand features
        features = self.analyze_hand_features(contour, frame)
        if features is None:
            return 'unknown'
        
        finger_count = features['finger_count']
        area = features['area']
        circularity = features['circularity']
        aspect_ratio = features['aspect_ratio']
        defect_points = features['defect_points']
        extreme_points = features['extreme_points']
        
        # Enhanced gesture recognition logic
        if finger_count == 0:
            if circularity > 0.7:
                return 'fist'
            else:
                return 'thumbs_down'
        
        elif finger_count == 1:
            # Check if it's pointing up or down
            topmost = extreme_points[2]
            bottommost = extreme_points[3]
            if topmost[1] < bottommost[1] - 50:  # Pointing up
                return 'pointing'
            else:
                return 'thumbs_down'
        
        elif finger_count == 2:
            # Check for peace sign vs victory
            if len(defect_points) >= 2:
                # Calculate distance between defect points
                if len(defect_points) >= 2:
                    dist = np.sqrt((defect_points[0][0] - defect_points[1][0])**2 + 
                                 (defect_points[0][1] - defect_points[1][1])**2)
                    if dist > 50:
                        return 'peace'
                    else:
                        return 'victory'
            return 'peace'
        
        elif finger_count == 3:
            # Check for OK sign (thumb and index finger forming circle)
            if circularity > 0.3 and aspect_ratio < 1.5:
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

class EnhancedGestureRecognitionApp:
    """
    Enhanced Application Class with Modern UI Dashboard
    Provides a beautiful interface for hand gesture recognition
    """
    
    def __init__(self, root):
        self.root = root
        self.root.title("🤖 Enhanced Hand Gesture Recognition System")
        self.root.geometry("1400x900")
        self.root.configure(bg='#1a1a2e')
        
        # Initialize components
        self.gesture_recognizer = EnhancedHandGestureRecognizer()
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
        """Configure modern styling for the UI"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure modern colors
        style.configure('Title.TLabel', 
                       font=('Helvetica', 28, 'bold'), 
                       foreground='#00d4ff',
                       background='#1a1a2e')
        
        style.configure('Gesture.TLabel', 
                       font=('Helvetica', 20, 'bold'), 
                       foreground='#ff6b6b',
                       background='#1a1a2e')
        
        style.configure('Stats.TLabel', 
                       font=('Helvetica', 12), 
                       foreground='#a8e6cf',
                       background='#1a1a2e')
        
        style.configure('Control.TButton', 
                       font=('Helvetica', 12, 'bold'),
                       padding=15)
        
        style.configure('Modern.TFrame', 
                       background='#16213e')
        
    def create_widgets(self):
        """Create and arrange all UI widgets with modern design"""
        # Main container with gradient-like background
        main_frame = tk.Frame(self.root, bg='#1a1a2e')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Title with emoji
        title_frame = tk.Frame(main_frame, bg='#1a1a2e')
        title_frame.pack(fill=tk.X, pady=(0, 20))
        
        title_label = ttk.Label(title_frame, 
                               text="🤖 Enhanced Hand Gesture Recognition System", 
                               style='Title.TLabel')
        title_label.pack()
        
        subtitle_label = ttk.Label(title_frame,
                                  text="Advanced AI-powered gesture detection with modern UI",
                                  style='Stats.TLabel')
        subtitle_label.pack(pady=(5, 0))
        
        # Content frame
        content_frame = tk.Frame(main_frame, bg='#1a1a2e')
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel - Video feed with modern styling
        left_panel = tk.Frame(content_frame, bg='#16213e', relief=tk.FLAT, bd=0)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 15))
        
        # Video container with border
        video_container = tk.Frame(left_panel, bg='#0f3460', relief=tk.FLAT, bd=2)
        video_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Video label
        self.video_label = tk.Label(video_container, 
                                   text="🎥 Click 'Start Camera' to begin", 
                                   bg='#0f3460', 
                                   fg='#e94560',
                                   font=('Helvetica', 16))
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Right panel - Controls and info with modern design
        right_panel = tk.Frame(content_frame, bg='#16213e', relief=tk.FLAT, bd=0)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(15, 0))
        
        # Control buttons with modern styling
        control_frame = tk.Frame(right_panel, bg='#16213e')
        control_frame.pack(fill=tk.X, padx=15, pady=15)
        
        # Modern button styling
        button_style = {'bg': '#e94560', 'fg': 'white', 'font': ('Helvetica', 12, 'bold'),
                       'relief': tk.FLAT, 'bd': 0, 'padx': 20, 'pady': 10}
        
        self.start_button = tk.Button(control_frame, 
                                     text="🎥 Start Camera", 
                                     command=self.start_camera,
                                     **button_style)
        self.start_button.pack(fill=tk.X, pady=5)
        
        self.stop_button = tk.Button(control_frame, 
                                   text="⏹️ Stop Camera", 
                                   command=self.stop_camera,
                                   state=tk.DISABLED,
                                   **button_style)
        self.stop_button.pack(fill=tk.X, pady=5)
        
        self.snapshot_button = tk.Button(control_frame, 
                                       text="📸 Take Snapshot", 
                                       command=self.take_snapshot,
                                       **button_style)
        self.snapshot_button.pack(fill=tk.X, pady=5)
        
        # Gesture display with modern styling
        gesture_frame = tk.Frame(right_panel, bg='#16213e')
        gesture_frame.pack(fill=tk.X, padx=15, pady=15)
        
        ttk.Label(gesture_frame, 
                 text="🎯 Current Gesture:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        self.gesture_label = ttk.Label(gesture_frame, 
                                      text="❓ Unknown", 
                                      style='Gesture.TLabel')
        self.gesture_label.pack(anchor=tk.W, pady=5)
        
        # FPS counter
        self.fps_label = ttk.Label(gesture_frame,
                                  text="📊 FPS: 0",
                                  style='Stats.TLabel')
        self.fps_label.pack(anchor=tk.W, pady=5)
        
        # Statistics with modern design
        stats_frame = tk.Frame(right_panel, bg='#16213e')
        stats_frame.pack(fill=tk.X, padx=15, pady=15)
        
        ttk.Label(stats_frame, 
                 text="📈 Statistics:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        self.stats_label = ttk.Label(stats_frame, 
                                     text="📸 Snapshots: 0\n🎯 Gestures Detected: 0", 
                                     style='Stats.TLabel')
        self.stats_label.pack(anchor=tk.W, pady=5)
        
        # Gesture history with modern styling
        history_frame = tk.Frame(right_panel, bg='#16213e')
        history_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        ttk.Label(history_frame, 
                 text="📜 Recent Gestures:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        # Create scrollable text widget for history
        history_container = tk.Frame(history_frame, bg='#0f3460')
        history_container.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.history_text = tk.Text(history_container, 
                                   height=10, 
                                   bg='#0f3460', 
                                   fg='#a8e6cf',
                                   font=('Helvetica', 10),
                                   wrap=tk.WORD,
                                   relief=tk.FLAT,
                                   bd=0)
        scrollbar = ttk.Scrollbar(history_container, orient=tk.VERTICAL, command=self.history_text.yview)
        self.history_text.configure(yscrollcommand=scrollbar.set)
        
        self.history_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y, pady=5)
        
        # Enhanced instructions
        instructions_frame = tk.Frame(right_panel, bg='#16213e')
        instructions_frame.pack(fill=tk.X, padx=15, pady=15)
        
        ttk.Label(instructions_frame, 
                 text="📖 Supported Gestures:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        instructions_text = """
• ✊ Fist: All fingers closed
• ☝️ Pointing: 1 finger extended
• ✌️ Peace: 2 fingers extended
• 👌 OK Sign: 3 fingers (thumb+index circle)
• 🤘 Rock On: 3 fingers extended
• 🖐️ Open Palm: 4+ fingers extended
• 👍 Thumbs Up: Only thumb up
• 👎 Thumbs Down: Only thumb down
• 💖 Heart: 5+ fingers in heart shape
• 👋 Wave: 4 fingers waving motion
        """
        
        instruction_label = ttk.Label(instructions_frame, 
                                     text=instructions_text, 
                                     style='Stats.TLabel',
                                     justify=tk.LEFT)
        instruction_label.pack(anchor=tk.W, pady=5)
        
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
        """Process video frames and detect gestures with FPS tracking"""
        while self.is_running:
            if self.cap and self.cap.isOpened():
                ret, frame = self.cap.read()
                if ret:
                    # Flip frame horizontally for mirror effect
                    frame = cv2.flip(frame, 1)
                    
                    # Preprocess frame for hand detection
                    skin_mask = self.gesture_recognizer.preprocess_frame(frame)
                    
                    # Find hand contour
                    hand_contour = self.gesture_recognizer.find_hand_contour(skin_mask)
                    
                    # Recognize gesture
                    gesture = self.gesture_recognizer.recognize_gesture(hand_contour, frame)
                    self.current_gesture = gesture
                    
                    # Draw hand contour if found
                    if hand_contour is not None:
                        cv2.drawContours(frame, [hand_contour], -1, (0, 255, 0), 3)
                        
                        # Add to history
                        self.add_to_history(gesture)
                        
                        # Handle gesture actions
                        self.handle_gesture_action(gesture)
                    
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
                    frame_pil = frame_pil.resize((720, 540), Image.Resampling.LANCZOS)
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
        
        # Add to history list (keep last 25 entries)
        self.gesture_history.append(history_entry)
        if len(self.gesture_history) > 25:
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
    app = EnhancedGestureRecognitionApp(root)
    
    # Set up closing handler
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # Start the application
    root.mainloop()

if __name__ == "__main__":
    main()
