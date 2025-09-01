# 🤖 Enhanced Hand Gesture Recognition System

A real-time hand gesture recognition application built with Python, OpenCV, and MediaPipe featuring a modern UI dashboard with machine learning capabilities.

## ✨ Features

- **Real-time Gesture Recognition**: Detect 15+ different hand gestures in real-time
- **Modern UI Dashboard**: Clean, intuitive interface with live video feed
- **Machine Learning Training**: Train custom gestures with your own data
- **Gesture History**: Track and display recent gesture detections
- **Snapshot Capture**: Save images when specific gestures are detected
- **Volume Control**: Control system volume using hand gestures
- **Statistics Tracking**: Monitor usage statistics and performance
- **FPS Monitoring**: Real-time frame rate display
- **Training Mode**: Collect samples for custom gesture recognition

## 🎯 Supported Gestures

| Gesture | Description | Hand Position | Emoji |
|---------|-------------|---------------|-------|
| 👍 Thumbs Up | Only thumb extended, others closed | Control volume up | 👍 |
| 👎 Thumbs Down | Only thumb down, others closed | - | 👎 |
| ✌️ Peace | Index and middle fingers extended | - | ✌️ |
| ✊ Fist | All fingers closed | Control volume down | ✊ |
| 🖐️ Open Palm | All fingers extended | Control volume up | 🖐️ |
| ☝️ Pointing | Only index finger extended | - | ☝️ |
| 👌 OK Sign | Thumb and index forming circle | - | 👌 |
| 🤘 Rock On | Three fingers extended | - | 🤘 |
| ✌️ Victory | Two fingers in V shape | - | ✌️ |
| 👋 Wave | Four fingers waving motion | - | 👋 |
| 💖 Heart | Five fingers in heart shape | - | 💖 |
| 📞 Phone | Hand to ear gesture | - | 📞 |
| 🔫 Gun | Finger gun gesture | - | 🔫 |
| 🕷️ Spider-Man | Web shooting gesture | - | 🕷️ |
| 💰 Money | Pinching gesture | - | 💰 |
| ❤️ Love | Heart shape with hands | - | ❤️ |
| 🛑 Stop | Open palm facing forward | - | 🛑 |
| 🟢 Go | Thumbs up gesture | - | 🟢 |
| 1️⃣-5️⃣ Numbers | Counting gestures | - | 1️⃣-5️⃣ |

## 🚀 Installation

### Prerequisites

- Python 3.7 or higher
- Webcam (built-in or external)
- macOS, Windows, or Linux

### Setup

1. **Clone or download the project files**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application**:
   
   **Option 1: Simple version (OpenCV only)**:
   ```bash
   python hand_gesture_recognition_simple.py
   ```
   
   **Option 2: Enhanced version (Improved detection)**:
   ```bash
   python hand_gesture_recognition_enhanced.py
   ```
   
   **Option 3: Advanced version (Machine Learning)**:
   ```bash
   python hand_gesture_recognition_advanced.py
   ```

## 🎮 How to Use

### Basic Usage
1. **Launch the Application**: Run one of the Python scripts to open the UI dashboard
2. **Start Camera**: Click "🎥 Start Camera" to begin video capture
3. **Show Your Hand**: Position your hand in front of the webcam
4. **Make Gestures**: Perform the supported hand gestures
5. **Monitor Results**: Watch real-time recognition in the video feed and dashboard
6. **Take Snapshots**: Click "📸 Take Snapshot" to save current frame
7. **Stop Camera**: Click "⏹️ Stop Camera" when finished

### Advanced Usage (Machine Learning)
1. **Select Gesture**: Choose a gesture from the dropdown menu
2. **Start Training**: Click "🎯 Start Training" to begin collecting samples
3. **Perform Gesture**: Show the selected gesture multiple times
4. **Stop Training**: Click "⏹️ Stop Training" when done
5. **Train Model**: Click "🧠 Train Model" to create the ML model
6. **Test Recognition**: The system will now recognize your custom gestures

## 🏗️ Project Structure

```
GestureRecognition/
├── hand_gesture_recognition_simple.py      # Simple version (OpenCV only)
├── hand_gesture_recognition_enhanced.py   # Enhanced version (Improved detection)
├── hand_gesture_recognition_advanced.py   # Advanced version (Machine Learning)
├── requirements.txt                        # Python dependencies
├── test_dependencies.py                   # Dependency testing script
├── install.py                              # Installation script
├── config.ini                              # Configuration file
├── README.md                               # This file
├── QUICK_START.md                          # Quick start guide
├── snapshots/                              # Saved images (created automatically)
└── gesture_model.pkl                       # Trained ML model (created automatically)
```

## 🔧 Technical Details

### Core Components

- **SimpleHandGestureRecognizer**: Basic contour detection
- **EnhancedHandGestureRecognizer**: Advanced contour analysis
- **AdvancedHandGestureRecognizer**: Machine learning with scikit-learn
- **GestureRecognitionApp**: UI application with tkinter dashboard
- **OpenCV**: Video capture and image processing
- **Threading**: Real-time video processing without UI blocking
- **Machine Learning**: K-Nearest Neighbors classifier for custom gestures

### Gesture Recognition Algorithms

#### Simple Version (OpenCV)
The system uses basic OpenCV contour detection and convex hull analysis:

1. **Skin Detection**: Use HSV color space to detect skin regions
2. **Contour Analysis**: Find hand contours using morphological operations
3. **Finger Counting**: Count extended fingers using convexity defects
4. **Gesture Classification**: Classify based on finger count and shape

#### Enhanced Version (Advanced OpenCV)
The system uses enhanced preprocessing and multiple skin color ranges:

1. **Multi-range Skin Detection**: Multiple HSV ranges for different lighting
2. **Advanced Contour Analysis**: Enhanced morphological operations
3. **Comprehensive Feature Extraction**: Area, perimeter, circularity, etc.
4. **Improved Classification**: Better gesture recognition logic

#### Advanced Version (Machine Learning)
The system uses machine learning for custom gesture recognition:

1. **Feature Extraction**: Comprehensive hand feature analysis
2. **Training Mode**: Collect samples for custom gestures
3. **ML Classification**: K-Nearest Neighbors with confidence scoring
4. **Model Persistence**: Save and load trained models
5. **Fallback Recognition**: Rule-based recognition when ML fails

### Key Features

- **Modular Design**: Separated gesture detection logic from UI
- **Error Handling**: Graceful handling of camera and processing errors
- **Performance Optimized**: Efficient threading for smooth UI experience
- **Cross-platform**: Works on Windows, macOS, and Linux
- **Three Versions**: Simple, Enhanced, and Advanced with ML
- **Training Capabilities**: Custom gesture training with ML
- **Model Persistence**: Save and reload trained models
- **Real-time FPS**: Monitor performance with FPS counter

## 🎨 UI Dashboard Features

### All Versions
- **Live Video Feed**: Real-time webcam display with gesture overlay
- **Gesture Display**: Current recognized gesture with emoji
- **Control Panel**: Start/stop camera and snapshot buttons
- **Statistics Panel**: Track snapshots taken and gestures detected
- **History Log**: Scrollable list of recent gesture detections
- **Instructions**: Built-in help for supported gestures

### Enhanced & Advanced Versions
- **FPS Counter**: Real-time frame rate monitoring
- **Enhanced Styling**: Modern dark theme with gradient effects
- **Larger Video Display**: Higher resolution video feed
- **Better Typography**: Improved fonts and spacing

### Advanced Version Only
- **Training Mode**: Collect samples for custom gestures
- **Gesture Selection**: Dropdown for choosing training gestures
- **Training Controls**: Start/stop training and model training buttons
- **Training Status**: Real-time training mode indicator
- **Sample Counter**: Track number of training samples collected
- **Model Status**: Indicate if ML model is trained and active

## 🔧 Customization

### Adding New Gestures

To add new gestures, modify the `gestures` dictionary in the recognizer class:

```python
self.gestures = {
    'new_gesture': '🆕 New Gesture',
    # ... existing gestures
}
```

### Adjusting Detection Sensitivity

For the simple version, adjust skin detection parameters:

```python
# Define skin color range
lower_skin = np.array([0, 20, 70], dtype=np.uint8)
upper_skin = np.array([20, 255, 255], dtype=np.uint8)
```

For the enhanced version, modify multiple skin ranges:

```python
skin_ranges = [
    (np.array([0, 20, 70], dtype=np.uint8), np.array([20, 255, 255], dtype=np.uint8)),
    # Add more ranges for better detection
]
```

For the advanced version, adjust ML parameters:

```python
self.classifier = KNeighborsClassifier(n_neighbors=3)  # Adjust neighbors
self.confidence_threshold = 0.6  # Adjust confidence threshold
```

## 🐛 Troubleshooting

### Common Issues

1. **Camera not working**:
   - Ensure webcam is connected and not in use by other applications
   - Try changing camera index in `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`

2. **Poor gesture recognition**:
   - Ensure good lighting conditions
   - Keep hand clearly visible in camera frame
   - For simple version: Adjust skin detection parameters
   - For enhanced version: Try different lighting conditions
   - For advanced version: Train more samples for better accuracy

3. **Performance issues**:
   - Close other applications using the camera
   - Reduce video resolution if needed
   - For advanced version: Reduce number of neighbors in ML model

4. **Import errors**:
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Check Python version compatibility
   - For ML features: Install scikit-learn: `pip install scikit-learn`

5. **MediaPipe not available**:
   - MediaPipe may not be available for all Python versions
   - Use the simple, enhanced, or advanced versions instead
   - These versions provide similar functionality using OpenCV

6. **Training issues**:
   - Collect at least 10 samples per gesture for good accuracy
   - Ensure consistent lighting during training
   - Try different hand positions and angles
   - Retrain model if recognition is poor

### System Requirements

- **Minimum**: 4GB RAM, dual-core processor
- **Recommended**: 8GB RAM, quad-core processor
- **Camera**: Any webcam with 720p or higher resolution
- **For ML**: Additional 2GB RAM for model training

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Feel free to contribute by:
- Adding new gesture recognition patterns
- Improving the UI design
- Optimizing performance
- Adding new features
- Enhancing machine learning capabilities

## 📞 Support

For issues or questions:
1. Check the troubleshooting section above
2. Review the code comments for implementation details
3. Try different versions based on your needs
4. For ML issues, ensure scikit-learn is installed
5. Create an issue with detailed description of the problem

---

**Happy Gesturing! 🎉**
