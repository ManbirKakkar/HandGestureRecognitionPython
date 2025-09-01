#!/usr/bin/env python3
"""
Hand Gesture Recognition System (Alternative Version)
A real-time hand gesture recognition application using OpenCV with contour detection
for systems where MediaPipe is not available.

Author: AI Assistant
Date: 2024
"""

import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import threading
import time
import os
from datetime import datetime
import pygame

class SimpleHandGestureRecognizer:
    """
    Simple Hand Gesture Recognition Class
    Detects and classifies hand gestures using contour detection
    """
    
    def __init__(self):
        # Gesture definitions
        self.gestures = {
            'thumbs_up': '👍 Thumbs Up',
            'peace': '✌️ Peace',
            'fist': '✊ Fist',
            'open_palm': '🖐️ Open Palm',
            'pointing': '☝️ Pointing',
            'unknown': '❓ Unknown'
        }
        
        # Initialize pygame for volume control
        pygame.mixer.init()
        
        # Background subtractor for hand detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=50, detectShadows=False
        )
        
    def preprocess_frame(self, frame):
        """Preprocess frame for hand detection"""
        # Convert to HSV color space
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define skin color range
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)
        
        # Create skin mask
        skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
        
        # Apply morphological operations
        kernel = np.ones((3, 3), np.uint8)
        skin_mask = cv2.dilate(skin_mask, kernel, iterations=2)
        skin_mask = cv2.erode(skin_mask, kernel, iterations=1)
        
        return skin_mask
    
    def find_hand_contour(self, skin_mask):
        """Find the largest contour (assumed to be the hand)"""
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Find the largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            
            # Filter out very small contours
            if cv2.contourArea(largest_contour) > 3000:
                return largest_contour
        
        return None
    
    def count_fingers(self, contour, frame):
        """Count extended fingers using convex hull and defects"""
        # Get convex hull
        hull = cv2.convexHull(contour, returnPoints=False)
        
        # Get convexity defects
        defects = cv2.convexityDefects(contour, hull)
        
        if defects is None:
            return 0
        
        # Count fingers based on defects
        finger_count = 0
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
            
            # Filter defects based on angle
            if angle <= 90 and d > 10000:
                finger_count += 1
                # Draw defect points
                cv2.circle(frame, far, 3, [255, 0, 0], -1)
        
        return finger_count
    
    def recognize_gesture(self, contour, frame):
        """
        Recognize hand gesture based on finger count and contour analysis
        Returns the recognized gesture name
        """
        if contour is None:
            return 'unknown'
        
        # Count fingers
        finger_count = self.count_fingers(contour, frame)
        
        # Get contour area and perimeter
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # Calculate circularity
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter > 0 else 0
        
        # Gesture recognition based on finger count and shape
        if finger_count == 0:
            return 'fist'
        elif finger_count == 1:
            return 'pointing'
        elif finger_count == 2:
            return 'peace'
        elif finger_count >= 4:
            return 'open_palm'
        else:
            return 'unknown'

class GestureRecognitionApp:
    """
    Main Application Class with UI Dashboard
    Provides a modern interface for hand gesture recognition
    """
    
    def __init__(self, root):
        self.root = root
        self.root.title("Hand Gesture Recognition System")
        self.root.geometry("1200x800")
        self.root.configure(bg='#2c3e50')
        
        # Initialize components
        self.gesture_recognizer = SimpleHandGestureRecognizer()
        self.cap = None
        self.is_running = False
        self.current_gesture = "unknown"
        self.gesture_history = []
        self.snapshot_count = 0
        
        # Create UI
        self.create_widgets()
        self.setup_styles()
        
    def setup_styles(self):
        """Configure modern styling for the UI"""
        style = ttk.Style()
        style.theme_use('clam')
        
        # Configure colors
        style.configure('Title.TLabel', 
                       font=('Arial', 24, 'bold'), 
                       foreground='#ecf0f1',
                       background='#2c3e50')
        
        style.configure('Gesture.TLabel', 
                       font=('Arial', 18, 'bold'), 
                       foreground='#e74c3c',
                       background='#2c3e50')
        
        style.configure('Stats.TLabel', 
                       font=('Arial', 12), 
                       foreground='#bdc3c7',
                       background='#2c3e50')
        
        style.configure('Control.TButton', 
                       font=('Arial', 12, 'bold'),
                       padding=10)
        
    def create_widgets(self):
        """Create and arrange all UI widgets"""
        # Main container
        main_frame = tk.Frame(self.root, bg='#2c3e50')
        main_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Title
        title_label = ttk.Label(main_frame, 
                               text="🤖 Hand Gesture Recognition System", 
                               style='Title.TLabel')
        title_label.pack(pady=(0, 20))
        
        # Content frame
        content_frame = tk.Frame(main_frame, bg='#2c3e50')
        content_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left panel - Video feed
        left_panel = tk.Frame(content_frame, bg='#34495e', relief=tk.RAISED, bd=2)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        # Video label
        self.video_label = tk.Label(left_panel, 
                                   text="Click 'Start Camera' to begin", 
                                   bg='#34495e', 
                                   fg='#ecf0f1',
                                   font=('Arial', 14))
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Right panel - Controls and info
        right_panel = tk.Frame(content_frame, bg='#34495e', relief=tk.RAISED, bd=2)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(10, 0))
        
        # Control buttons
        control_frame = tk.Frame(right_panel, bg='#34495e')
        control_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.start_button = ttk.Button(control_frame, 
                                      text="🎥 Start Camera", 
                                      command=self.start_camera,
                                      style='Control.TButton')
        self.start_button.pack(fill=tk.X, pady=5)
        
        self.stop_button = ttk.Button(control_frame, 
                                     text="⏹️ Stop Camera", 
                                     command=self.stop_camera,
                                     state=tk.DISABLED,
                                     style='Control.TButton')
        self.stop_button.pack(fill=tk.X, pady=5)
        
        self.snapshot_button = ttk.Button(control_frame, 
                                         text="📸 Take Snapshot", 
                                         command=self.take_snapshot,
                                         style='Control.TButton')
        self.snapshot_button.pack(fill=tk.X, pady=5)
        
        # Gesture display
        gesture_frame = tk.Frame(right_panel, bg='#34495e')
        gesture_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Label(gesture_frame, 
                 text="Current Gesture:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        self.gesture_label = ttk.Label(gesture_frame, 
                                      text="❓ Unknown", 
                                      style='Gesture.TLabel')
        self.gesture_label.pack(anchor=tk.W, pady=5)
        
        # Statistics
        stats_frame = tk.Frame(right_panel, bg='#34495e')
        stats_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Label(stats_frame, 
                 text="Statistics:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        self.stats_label = ttk.Label(stats_frame, 
                                    text="Snapshots: 0\nGestures Detected: 0", 
                                    style='Stats.TLabel')
        self.stats_label.pack(anchor=tk.W, pady=5)
        
        # Gesture history
        history_frame = tk.Frame(right_panel, bg='#34495e')
        history_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        ttk.Label(history_frame, 
                 text="Recent Gestures:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        # Create scrollable text widget for history
        history_container = tk.Frame(history_frame, bg='#34495e')
        history_container.pack(fill=tk.BOTH, expand=True)
        
        self.history_text = tk.Text(history_container, 
                                   height=8, 
                                   bg='#2c3e50', 
                                   fg='#ecf0f1',
                                   font=('Arial', 10),
                                   wrap=tk.WORD)
        scrollbar = ttk.Scrollbar(history_container, orient=tk.VERTICAL, command=self.history_text.yview)
        self.history_text.configure(yscrollcommand=scrollbar.set)
        
        self.history_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Instructions
        instructions_frame = tk.Frame(right_panel, bg='#34495e')
        instructions_frame.pack(fill=tk.X, padx=10, pady=10)
        
        ttk.Label(instructions_frame, 
                 text="Instructions:", 
                 style='Stats.TLabel').pack(anchor=tk.W)
        
        instructions_text = """
• ✊ Fist: No fingers extended
• ☝️ Pointing: 1 finger extended
• ✌️ Peace: 2 fingers extended
• 🖐️ Open Palm: 4+ fingers extended
• Ensure good lighting and clear hand view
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
        self.video_label.config(text="Click 'Start Camera' to begin")
    
    def process_video(self):
        """Process video frames and detect gestures"""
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
                        cv2.drawContours(frame, [hand_contour], -1, (0, 255, 0), 2)
                        
                        # Add to history
                        self.add_to_history(gesture)
                        
                        # Handle gesture actions
                        self.handle_gesture_action(gesture)
                    
                    # Add gesture text to frame
                    gesture_text = self.gesture_recognizer.gestures.get(self.current_gesture, "❓ Unknown")
                    cv2.putText(frame, gesture_text, (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # Convert frame for tkinter
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame_pil = Image.fromarray(frame_rgb)
                    
                    # Resize frame to fit in UI
                    frame_pil = frame_pil.resize((640, 480), Image.Resampling.LANCZOS)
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
        
        # Add to history list (keep last 20 entries)
        self.gesture_history.append(history_entry)
        if len(self.gesture_history) > 20:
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
                
                messagebox.showinfo("Snapshot Saved", f"Snapshot saved as: {filename}")
                self.update_statistics()
    
    def update_statistics(self):
        """Update statistics display"""
        stats_text = f"Snapshots: {self.snapshot_count}\nGestures Detected: {len(self.gesture_history)}"
        self.stats_label.config(text=stats_text)
    
    def on_closing(self):
        """Handle application closing"""
        self.stop_camera()
        self.root.destroy()

def main():
    """Main function to run the application"""
    root = tk.Tk()
    app = GestureRecognitionApp(root)
    
    # Set up closing handler
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    
    # Start the application
    root.mainloop()

if __name__ == "__main__":
    main()
