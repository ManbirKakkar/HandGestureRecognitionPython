#!/usr/bin/env python3
"""
Advanced Hand Gesture Recognition System
A real-time hand gesture recognition application with training capabilities,
custom gestures, and an ultra-modern UI dashboard.

Author: AI Assistant
Date: 2024
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk, ImageDraw, ImageFont
import threading
import time
import os
import json
import pickle
from datetime import datetime
import pygame
import math
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

class AdvancedHandGestureRecognizer:
    """
    Advanced Hand Gesture Recognition Class
    Detects and classifies hand gestures using machine learning
    """
    
    def __init__(self):
        # Advanced gesture definitions with extensive emojis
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
        
        # Machine learning components
        self.classifier = KNeighborsClassifier(n_neighbors=3)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.training_data = []
        self.training_labels = []
        
        # Gesture confidence tracking
        self.gesture_confidence = {}
        self.confidence_threshold = 0.6
        
        # Load saved model if exists
        self.load_model()
        
    def load_model(self):
        """Load trained model from file"""
        try:
            if os.path.exists('gesture_model.pkl'):
                with open('gesture_model.pkl', 'rb') as f:
                    model_data = pickle.load(f)
                    self.classifier = model_data['classifier']
                    self.scaler = model_data['scaler']
                    self.is_trained = model_data['is_trained']
                print("✅ Loaded trained model")
        except Exception as e:
            print(f"⚠️ Could not load model: {e}")
    
    def save_model(self):
        """Save trained model to file"""
        try:
            model_data = {
                'classifier': self.classifier,
                'scaler': self.scaler,
                'is_trained': self.is_trained
            }
            with open('gesture_model.pkl', 'wb') as f:
                pickle.dump(model_data, f)
            print("✅ Model saved successfully")
        except Exception as e:
            print(f"❌ Could not save model: {e}")
    
    def extract_features(self, contour):
        """Extract comprehensive features from hand contour"""
        if contour is None:
            return None
        
        # Basic contour features
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        
        # Bounding rectangle features
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = float(w) / h if h > 0 else 0
        extent = area / (w * h) if w * h > 0 else 0
        
        # Convex hull features
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0
        
        # Convexity defects
        hull_indices = cv2.convexHull(contour, returnPoints=False)
        defects = cv2.convexityDefects(contour, hull_indices)
        
        defect_count = 0
        defect_angles = []
        defect_depths = []
        
        if defects is not None:
            defect_count = len(defects)
            for defect in defects:
                s, e, f, d = defect[0]
                start = tuple(contour[s][0])
                end = tuple(contour[e][0])
                far = tuple(contour[f][0])
                
                # Calculate angle
                a = np.sqrt((end[0] - start[0])**2 + (end[1] - start[1])**2)
                b = np.sqrt((far[0] - start[0])**2 + (far[1] - start[1])**2)
                c = np.sqrt((end[0] - far[0])**2 + (end[1] - far[1])**2)
                
                if b * c > 0:
                    angle = np.arccos((b**2 + c**2 - a**2) / (2 * b * c)) * 57
                    defect_angles.append(angle)
                    defect_depths.append(d)
        
        # Extreme points
        leftmost = tuple(contour[contour[:, :, 0].argmin()][0])
        rightmost = tuple(contour[contour[:, :, 0].argmax()][0])
        topmost = tuple(contour[contour[:, :, 1].argmin()][0])
        bottommost = tuple(contour[contour[:, :, 1].argmax()][0])
        
        # Distance features
        width = rightmost[0] - leftmost[0]
        height = bottommost[1] - topmost[1]
        
        # Center of mass
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
        else:
            cx, cy = 0, 0
        
        # Feature vector
        features = [
            area, perimeter, circularity, aspect_ratio, extent,
            solidity, defect_count, width, height, cx, cy
        ]
        
        # Add defect statistics
        if defect_angles:
            features.extend([
                np.mean(defect_angles), np.std(defect_angles),
                np.mean(defect_depths), np.std(defect_depths)
            ])
        else:
            features.extend([0, 0, 0, 0])
        
        return np.array(features)
    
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
            (np.array([0, 30, 60], dtype=np.uint8), np.array([20, 255, 255], dtype=np.uint8)),
            # Additional range for better detection
            (np.array([0, 40, 60], dtype=np.uint8), np.array([20, 255, 255], dtype=np.uint8))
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
    
    def train_gesture(self, contour, gesture_name):
        """Train the model with a new gesture sample"""
        features = self.extract_features(contour)
        if features is not None:
            self.training_data.append(features)
            self.training_labels.append(gesture_name)
            return True
        return False
    
    def train_model(self):
        """Train the machine learning model"""
        if len(self.training_data) < 10:
            return False, "Need at least 10 samples to train"
        
        try:
            # Convert to numpy arrays
            X = np.array(self.training_data)
            y = np.array(self.training_labels)
            
            # Scale features
            X_scaled = self.scaler.fit_transform(X)
            
            # Train classifier
            self.classifier.fit(X_scaled, y)
            self.is_trained = True
            
            # Save model
            self.save_model()
            
            return True, f"Model trained with {len(self.training_data)} samples"
        except Exception as e:
            return False, f"Training failed: {str(e)}"
    
    def recognize_gesture(self, contour, frame):
        """
        Recognize gesture using machine learning or fallback to rule-based
        """
        if contour is None:
            return 'unknown'
        
        # Try machine learning first
        if self.is_trained:
            features = self.extract_features(contour)
            if features is not None:
                try:
                    features_scaled = self.scaler.transform([features])
                    prediction = self.classifier.predict(features_scaled)[0]
                    confidence = self.classifier.predict_proba(features_scaled).max()
                    
                    if confidence > self.confidence_threshold:
                        return prediction
                except Exception as e:
                    print(f"ML prediction failed: {e}")
        
        # Fallback to rule-based recognition
        return self.rule_based_recognition(contour, frame)
    
    def rule_based_recognition(self, contour, frame):
        """Rule-based gesture recognition as fallback"""
        features = self.extract_features(contour)
        if features is None:
            return 'unknown'
        
        area, perimeter, circularity, aspect_ratio, extent, solidity, defect_count = features[:7]
        
        # Rule-based classification
        if defect_count == 0:
            if circularity > 0.7:
                return 'fist'
            else:
                return 'thumbs_down'
        
        elif defect_count == 1:
            return 'pointing'
        
        elif defect_count == 2:
            return 'peace'
        
        elif defect_count == 3:
            if circularity > 0.3 and aspect_ratio < 1.5:
                return 'ok_sign'
            else:
                return 'rock_on'
        
        elif defect_count == 4:
            return 'wave'
        
        elif defect_count >= 5:
            if aspect_ratio > 1.2:
                return 'open_palm'
            else:
                return 'heart'
        
        return 'unknown'

class AdvancedGestureRecognitionApp:
    """
    Advanced Application Class with Ultra-Modern UI Dashboard
    Provides a beautiful interface with training capabilities
    """
    
    def __init__(self, root):
        self.root = root
        self.root.title("🤖 Advanced Hand Gesture Recognition System")
        self.root.geometry("1600x1000")
        self.root.configure(bg='#0f0f23')
        
        # Initialize components
        self.gesture_recognizer = AdvancedHandGestureRecognizer()
        self.cap = None
        self.is_running = False
        self.is_training = False
        self.current_gesture = "unknown"
        self.gesture_history = []
        self.snapshot_count = 0
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.training_gesture = None
        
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
                               text="🤖 Advanced Hand Gesture Recognition System", 
                               style='Title.TLabel')
        title_label.pack()
        
        subtitle_label = ttk.Label(title_frame,
                                  text="AI-powered gesture detection with machine learning training capabilities",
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
        
        # Training controls
        training_frame = tk.Frame(right_panel, bg='#1a1a2e')
        training_frame.pack(fill=tk.X, padx=20, pady=20)
        
        ttk.Label(training_frame, 
                 text="🎓 Training Mode:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        # Training gesture selection
        self.training_var = tk.StringVar(value='fist')
        training_combo = ttk.Combobox(training_frame, 
                                     textvariable=self.training_var,
                                     values=list(self.gesture_recognizer.gestures.keys()),
                                     state='readonly',
                                     font=('Helvetica', 12))
        training_combo.pack(fill=tk.X, pady=5)
        
        # Training buttons
        train_button_style = {'bg': '#00d4ff', 'fg': 'white', 'font': ('Helvetica', 12, 'bold'),
                             'relief': tk.FLAT, 'bd': 0, 'padx': 20, 'pady': 10}
        
        self.train_button = tk.Button(training_frame, 
                                     text="🎯 Start Training", 
                                     command=self.start_training,
                                     **train_button_style)
        self.train_button.pack(fill=tk.X, pady=5)
        
        self.stop_train_button = tk.Button(training_frame, 
                                          text="⏹️ Stop Training", 
                                          command=self.stop_training,
                                          state=tk.DISABLED,
                                          **train_button_style)
        self.stop_train_button.pack(fill=tk.X, pady=5)
        
        self.train_model_button = tk.Button(training_frame, 
                                           text="🧠 Train Model", 
                                           command=self.train_model,
                                           **train_button_style)
        self.train_model_button.pack(fill=tk.X, pady=5)
        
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
        
        # Training status
        self.training_label = ttk.Label(gesture_frame,
                                       text="🎓 Training: Inactive",
                                       style='Stats.TLabel')
        self.training_label.pack(anchor=tk.W, pady=5)
        
        # Statistics with ultra-modern design
        stats_frame = tk.Frame(right_panel, bg='#1a1a2e')
        stats_frame.pack(fill=tk.X, padx=20, pady=20)
        
        ttk.Label(stats_frame, 
                 text="📈 Statistics:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        self.stats_label = ttk.Label(stats_frame, 
                                     text="📸 Snapshots: 0\n🎯 Gestures Detected: 0\n🎓 Training Samples: 0", 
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
• 💰 Money: Pinching gesture
• ❤️ Love: Heart shape with hands
        """
        
        instruction_label = ttk.Label(instructions_frame, 
                                     text=instructions_text, 
                                     style='Stats.TLabel',
                                     justify=tk.LEFT)
        instruction_label.pack(anchor=tk.W, pady=8)
        
    def start_training(self):
        """Start training mode"""
        self.is_training = True
        self.training_gesture = self.training_var.get()
        self.train_button.config(state=tk.DISABLED)
        self.stop_train_button.config(state=tk.NORMAL)
        self.training_label.config(text=f"🎓 Training: {self.training_gesture}")
        
    def stop_training(self):
        """Stop training mode"""
        self.is_training = False
        self.training_gesture = None
        self.train_button.config(state=tk.NORMAL)
        self.stop_train_button.config(state=tk.DISABLED)
        self.training_label.config(text="🎓 Training: Inactive")
        
    def train_model(self):
        """Train the machine learning model"""
        success, message = self.gesture_recognizer.train_model()
        if success:
            messagebox.showinfo("Training Complete", f"✅ {message}")
        else:
            messagebox.showerror("Training Failed", f"❌ {message}")
        self.update_statistics()
        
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
        """Process video frames and detect gestures with training support"""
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
                    
                    # Training mode
                    if self.is_training and hand_contour is not None:
                        if self.gesture_recognizer.train_gesture(hand_contour, self.training_gesture):
                            # Draw training indicator
                            cv2.putText(frame, f"TRAINING: {self.training_gesture}", (10, 70), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                    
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
        training_samples = len(self.gesture_recognizer.training_data)
        stats_text = f"📸 Snapshots: {self.snapshot_count}\n🎯 Gestures Detected: {len(self.gesture_history)}\n🎓 Training Samples: {training_samples}"
        self.stats_label.config(text=stats_text)
    
    def on_closing(self):
        """Handle application closing"""
        self.stop_camera()
        self.root.destroy()

def main():
    """Main function to run the application"""
    root = tk.Tk()
    app = AdvancedGestureRecognitionApp(root)
    
    # Set up closing handler
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # Start the application
    root.mainloop()

if __name__ == "__main__":
    main()
