#!/usr/bin/env python3
"""
Test script for Hand Gesture Recognition System
Verifies that all dependencies are properly installed and working.
"""

import sys
import importlib

def test_imports():
    """Test if all required modules can be imported"""
    required_modules = [
        'cv2',
        'mediapipe',
        'numpy',
        'tkinter',
        'PIL',
        'threading',
        'time',
        'os',
        'datetime',
        'pygame'
    ]
    
    print("🔍 Testing module imports...")
    failed_imports = []
    
    for module in required_modules:
        try:
            importlib.import_module(module)
            print(f"✅ {module}")
        except ImportError as e:
            print(f"❌ {module}: {e}")
            failed_imports.append(module)
    
    return failed_imports

def test_opencv():
    """Test OpenCV functionality"""
    print("\n📹 Testing OpenCV...")
    try:
        import cv2
        print(f"✅ OpenCV version: {cv2.__version__}")
        
        # Test camera access
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("✅ Camera access: Available")
            cap.release()
        else:
            print("⚠️  Camera access: Not available (may be in use by another application)")
        
        return True
    except Exception as e:
        print(f"❌ OpenCV test failed: {e}")
        return False

def test_mediapipe():
    """Test MediaPipe functionality"""
    print("\n🤖 Testing MediaPipe...")
    try:
        import mediapipe as mp
        print(f"✅ MediaPipe version: {mp.__version__}")
        
        # Test hands module
        hands = mp.solutions.hands.Hands()
        print("✅ MediaPipe Hands: Initialized successfully")
        
        return True
    except Exception as e:
        print(f"❌ MediaPipe test failed: {e}")
        return False

def test_tkinter():
    """Test Tkinter functionality"""
    print("\n🖥️  Testing Tkinter...")
    try:
        import tkinter as tk
        root = tk.Tk()
        root.withdraw()  # Hide the window
        print("✅ Tkinter: Working")
        root.destroy()
        return True
    except Exception as e:
        print(f"❌ Tkinter test failed: {e}")
        return False

def test_pygame():
    """Test Pygame functionality"""
    print("\n🎵 Testing Pygame...")
    try:
        import pygame
        pygame.mixer.init()
        print(f"✅ Pygame version: {pygame.version.ver}")
        pygame.mixer.quit()
        return True
    except Exception as e:
        print(f"❌ Pygame test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Hand Gesture Recognition System - Dependency Test")
    print("=" * 50)
    
    # Test imports
    failed_imports = test_imports()
    
    # Test specific functionality
    opencv_ok = test_opencv()
    mediapipe_ok = test_mediapipe()
    tkinter_ok = test_tkinter()
    pygame_ok = test_pygame()
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Summary:")
    
    if not failed_imports and opencv_ok and mediapipe_ok and tkinter_ok and pygame_ok:
        print("🎉 All tests passed! The system is ready to run.")
        print("\nTo start the application, run:")
        print("python hand_gesture_recognition.py")
    else:
        print("⚠️  Some tests failed. Please check the issues above.")
        
        if failed_imports:
            print(f"\n❌ Failed imports: {', '.join(failed_imports)}")
            print("💡 Solution: Run 'pip install -r requirements.txt'")
        
        if not opencv_ok:
            print("\n❌ OpenCV issues detected")
            print("💡 Solution: Ensure webcam is available and not in use")
        
        if not mediapipe_ok:
            print("\n❌ MediaPipe issues detected")
            print("💡 Solution: Reinstall MediaPipe: pip install mediapipe --upgrade")
        
        if not tkinter_ok:
            print("\n❌ Tkinter issues detected")
            print("💡 Solution: Tkinter should be included with Python")
        
        if not pygame_ok:
            print("\n❌ Pygame issues detected")
            print("💡 Solution: Reinstall Pygame: pip install pygame --upgrade")

if __name__ == "__main__":
    main()
