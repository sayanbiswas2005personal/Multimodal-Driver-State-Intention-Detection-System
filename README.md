# Multimodal Driver State & Intention Detection System 

## PROJECT OVERVIEW

This is a **real-time driver monitoring system** that analyzes facial expressions, eye movements, head position, and voice patterns to detect driver drowsiness, emotional state, and driving intention. The system provides real-time feedback through a visual overlay and alerts.

**Purpose**: Prevent accidents by monitoring driver alertness and emotional state while driving.

**Use Case**: Vehicle safety system that detects when a driver is drowsy, distracted, angry, or stressed.

---

## FILE STRUCTURE & ARCHITECTURE

```
driver_project/
├── main.py              # Entry point - camera/video capture + main loop
├── emotion.py           # Detects facial emotion (happy, angry, sad, etc.)
├── drowsiness.py        # Detects eye closure via Eye Aspect Ratio (EAR)
├── head_pose.py         # Estimates head direction (left, right, down, center)
├── audio.py             # Captures microphone + classifies stress level
├── fusion.py            # Rule-based logic to combine all signals → risk level
├── utils.py             # HUD rendering, FPS counter, beep alerts
├── requirements.txt     # Python dependencies
└── driver_log.txt       # Output log file (created at runtime)
```

---

## SYSTEM FLOW (Real-time Pipeline)

### Step 1: Input Capture
- **Source**: Webcam (camera index 0) or video file
- **Resolution**: 1280x720 (configurable via `--width`, `--height`)
- **Frame Rate**: 30 FPS
- **Video Backend**: 
  - Windows/Linux: Default OpenCV backend
  - macOS: AVFoundation backend (for better camera access)

### Step 2: Face Detection (MediaPipe)
- Use **MediaPipe Face Mesh** to detect 468 facial landmarks on each frame
- Landmarks include eye positions, nose, chin, forehead (key for head pose calculation)
- If no face found → skip emotion/drowsiness analysis, display "NO FACE DETECTED" warning

### Step 3: Multimodal Analysis (Parallel Processing)

#### 3A. Emotion Detection (emotion.py)
- **How**: DeepFace AI model analyzes BGR frame
- **Frequency**: Every 15 frames (throttled for CPU efficiency)
- **Output**: Emotion category: happy, neutral, angry, sad, fear, disgust, surprise
- **Default**: If no face or error → returns last known emotion (caching)

#### 3B. Drowsiness Detection (drowsiness.py)
- **How**: Computes Eye Aspect Ratio (EAR) from MediaPipe landmarks
- **Formula**: EAR = (‖p2-p6‖ + ‖p3-p5‖) / (2 * ‖p1-p4‖)
  - Ratio of eye openness: high EAR = open eyes, low EAR = closed eyes
- **Logic**:
  1. Extract left/right eye landmark coordinates
  2. Calculate normalized distances between eyelid points
  3. If EAR < 0.22 (threshold) for 2+ seconds → DROWSY alert
  4. Otherwise → ALERT status
- **Output**: ("DROWSY" or "ALERT", average_ear_value)

#### 3C. Head Pose Estimation (head_pose.py)
- **How**: Geometric calculation using facial landmarks (nose, eyes, chin, forehead)
- **Metrics**:
  - **Yaw**: Horizontal deviation of nose from eye center
    - If yaw_ratio < -0.12 → HEAD LEFT
    - If yaw_ratio > +0.12 → HEAD RIGHT
  - **Pitch**: Vertical deviation of chin from forehead
    - If pitch_ratio < 0.70 → HEAD DOWN
    - Otherwise → HEAD CENTER
- **Output**: Direction + yaw_ratio + pitch_ratio

#### 3D. Audio Analysis (audio.py)
- **How**: Background thread continuously captures microphone input (16kHz, 1-channel)
- **Metrics**: Root Mean Square (RMS) energy of audio signal
  - RMS < 0.02 → LOW (CALM)
  - 0.02 ≤ RMS < 0.07 → MEDIUM (MODERATE)
  - RMS ≥ 0.07 → HIGH (STRESS)
- **Thread Safety**: Uses locks to prevent race conditions
- **Output**: (audio_level, audio_status, rms_value)

### Step 4: Multimodal Fusion (fusion.py)
- **Logic**: Rule-based decision tree combining all signals
- **Priority Hierarchy** (highest to lowest):
  1. **CRITICAL** (Red border): Driver is DROWSY
  2. **HIGH** (Orange): Head DOWN while driving OR (Angry/Disgusted + Stressed voice)
  3. **MODERATE** (Yellow): Head turned sideways + negative emotion OR Fear/Sad OR Stressed voice
  4. **SAFE** (Green): All signals normal

**Output**: FusionResult dataclass containing:
- `risk_level`: "SAFE" | "MODERATE" | "HIGH" | "CRITICAL"
- `intention`: "FORWARD" | "LEFT_TURN" | "RIGHT_TURN" | "DISTRACTED"
- `alert_msg`: Human-readable warning message
- `color`: BGR tuple for visual feedback

### Step 5: Real-Time Display (utils.py + main.py)
- **HUD Overlay**: Semi-transparent dark panel on left side showing:
  - Current emotion
  - Eye status (EAR value)
  - Head direction
  - Audio level/status
  - Detected driving intention
  - Overall risk level
- **Alert Banner**: Bottom of screen with dynamic color coding
- **Visual Feedback**:
  - CRITICAL: Red flashing border around entire frame
  - HIGH: Orange/red colors
  - MODERATE: Yellow colors
  - SAFE: Green colors
- **FPS Counter**: Top-right corner tracks performance

### Step 6: Alerts & Logging
- **Audio Alert**: Beep sound when risk_level is HIGH or CRITICAL (3-second cooldown)
- **Logging**: Every 5 seconds, writes to `driver_log.txt`:
  ```
  EMOTION=angry | DROWSY=ALERT | EAR=0.45 | HEAD=CENTER | AUDIO=STRESS | RISK=HIGH | INTENTION=FORWARD
  ```

### Step 7: User Controls
- **Q Key**: Quit application
- **S Key**: Save screenshot of current frame

---

## KEY TECHNICAL CONCEPTS

### 1. Eye Aspect Ratio (EAR) - Drowsiness Detection
- Pioneered by Tereza Soukupová and Adrian Kaehler
- Formula measures the ratio of eye height to eye width
- Values > 0.22 = eyes open, < 0.22 = eyes closed
- Persistent closure for 2+ seconds triggers drowsiness alert

### 2. MediaPipe Face Mesh
- Lightweight ML model (468 3D landmarks)
- Works in real-time on CPU
- No training required; pre-trained model
- Provides accurate facial geometry for all downstream tasks

### 3. DeepFace Emotion Recognition
- Deep CNN trained on emotion classification
- 7 emotion categories (happy, sad, angry, fear, surprise, disgust, neutral)
- Throttled to every 15 frames for CPU efficiency
- Auto-downloads pre-trained model weights on first run

### 4. Audio RMS Energy
- Measures microphone intensity as proxy for driver stress/shouting
- RMS = √(mean(audio_signal²))
- Runs in background thread to avoid blocking video capture

### 5. Rule-Based Fusion (vs. ML Models)
- **Advantage**: Interpretable, debuggable, configurable thresholds
- **Disadvantage**: Cannot learn complex patterns
- **Strategy**: Simple rules combine independent modalities → risk score

### 6. Threading Model
- **Main Thread**: Video capture + face detection + display
- **Audio Thread**: Continuous microphone capture (sounddevice InputStream)
- **Thread Safety**: Uses `threading.Lock()` to protect shared RMS value

---

## DATA FLOW DIAGRAM

```
┌─────────────────────────────────────────────────────┐
│          Video Input (Camera/File)                  │
└────────────────┬────────────────────────────────────┘
                 │
                 ▼
         ┌───────────────────────┐
         │  MediaPipe Face Mesh  │  (468 landmarks)
         └───────────┬───────────┘
                     │
        ┌────────────┼────────────┐
        │            │            │
        ▼            ▼            ▼
    ┌───────┐  ┌──────────┐  ┌──────────┐
    │Emotion│  │Drowsiness│  │Head Pose │
    └───┬───┘  └────┬─────┘  └────┬─────┘
        │           │             │
        └───────────┼─────────────┘
                    │
                    ▼
         ┌──────────────────────┐
         │   Audio Stream       │
         │  (Stress Detection)  │
         └──────────┬───────────┘
                    │
        ┌───────────┼───────────┐
        │           │           │
        ▼           ▼           ▼
    emotion   drowsy_status  head_dir
    audio_status
        │
        └───────────┬───────────┘
                    │
                    ▼
          ┌──────────────────────┐
          │  Fusion Engine       │ (Rule-based)
          │  (fusion.py)         │
          └──────────┬───────────┘
                     │
                     ▼
          ┌──────────────────────┐
          │   FusionResult       │
          │  - risk_level        │
          │  - intention         │
          │  - alert_msg         │
          │  - color             │
          └──────────┬───────────┘
                     │
        ┌────────────┴────────────┐
        │                         │
        ▼                         ▼
   ┌─────────────┐      ┌──────────────┐
   │HUD Overlay  │      │Audio Alert   │
   │(draw_hud)   │      │(beep_alert)  │
   └─────────────┘      └──────────────┘
        │
        ▼
   ┌─────────────────────┐
   │ Display on Screen   │
   │ + Logging to File   │
   └─────────────────────┘
```

---

## CONFIGURATION & PARAMETERS

### Runtime Arguments
```bash
python main.py [--camera 0] [--width 1280] [--height 720] [--no-audio] [--video <path>]
```

- `--camera`: Webcam index (default: 0)
- `--width`, `--height`: Frame resolution (default: 1280x720)
- `--no-audio`: Disable microphone (default: enabled)
- `--video`: Path to video file (for testing without webcam)

### Tunable Thresholds

**drowsiness.py:**
- `EAR_THRESHOLD = 0.22`: Eye aspect ratio threshold for closure
- `CLOSED_SECONDS = 2.0`: Duration to trigger DROWSY alert

**emotion.py:**
- `ANALYSIS_INTERVAL = 15`: Frames between emotion updates (CPU throttling)

**head_pose.py:**
- `YAW_THRESH = 0.12`: Horizontal head turn threshold
- `PITCH_THRESH = 0.70`: Vertical head tilt threshold

**audio.py:**
- `RMS_MEDIUM = 0.02`: Threshold for medium audio level
- `RMS_HIGH = 0.07`: Threshold for high (stress) audio level
- `SAMPLE_RATE = 16000`: Microphone sample rate (Hz)

**utils.py:**
- `_BEEP_COOLDOWN = 3.0`: Minimum seconds between alert beeps

**main.py:**
- `LOG_INTERVAL = 5.0`: Seconds between log writes

---

## RISK ASSESSMENT LOGIC (fusion.py)

### Decision Tree (Evaluated Top-to-Bottom)

```python
IF drowsy_status == "DROWSY":
    RISK = CRITICAL, MSG = "⚠ DROWSY! PULL OVER NOW!"
    
ELIF head_dir == "DOWN":
    RISK = HIGH, MSG = "⚠ HEAD DOWN – Eyes on road!"
    
ELIF (emotion in [angry, disgust]) AND (audio_status == STRESS):
    RISK = HIGH, MSG = "⚠ AGGRESSIVE STATE detected"
    
ELIF (head_dir in [LEFT, RIGHT]) AND (emotion NOT in [happy, neutral]):
    RISK = MODERATE, MSG = "! Distracted – head turned"
    
ELIF (emotion in [fear, sad]) OR (audio_status == STRESS):
    RISK = MODERATE, MSG = "! Elevated stress detected"
    
ELIF head_dir in [LEFT, RIGHT]:
    RISK = MODERATE, MSG = "! Head turned – stay alert"
    
ELSE:
    RISK = SAFE, MSG = "All clear"
```

---

## DEPENDENCIES & ENVIRONMENT

```
opencv-python==4.9.0.80      # Video capture & image processing
mediapipe==0.10.5             # Face mesh detection
deepface==0.0.93              # Emotion recognition (uses TensorFlow backend)
numpy==1.26.4                 # Numerical computations
sounddevice==0.4.6            # Microphone input
scipy==1.13.0                 # Scientific computing
protobuf==3.20.3              # Protocol buffers (for TensorFlow)
tensorflow==2.16.1            # Deep learning framework (for DeepFace)
tf-keras==2.16.0              # Keras API (for DeepFace models)
```

---

## EXECUTION TIMELINE (Per Frame)

```
Time 0ms:     cap.read() → fetch next frame from camera/video
Time 5ms:     cv2.cvtColor() → convert BGR to RGB
Time 10ms:    face_mesh.process() → MediaPipe landmark detection
Time 15ms:    detect_emotion() (every 15 frames) → DeepFace analysis
Time 20ms:    detect_drowsiness() → EAR calculation
Time 25ms:    detect_head_pose() → Geometric calculations
Time 30ms:    get_audio_level() → Read RMS from audio thread
Time 35ms:    fuse() → Apply fusion rules
Time 40ms:    draw_hud() → Render overlay
Time 45ms:    cv2.imshow() → Display on screen
Time 50ms:    cv2.waitKey(1) → Check for user input
═════════════════════════════════════════════════════
Total:        ~50-100ms per frame (10-30 FPS typical)
```

---

## ERROR HANDLING STRATEGIES

1. **No Face Detected**: Display warning text, keep last known state
2. **DeepFace Error**: Gracefully degrade, return cached emotion
3. **Audio Device Not Found**: Skip audio analysis if sounddevice unavailable
4. **Camera Permission (macOS)**: Print helpful message directing user to System Settings
5. **Video File Not Found**: Exit with clear error message
6. **Frame Grab Failure**: Retry up to 3 times, then exit

---

## REAL-WORLD LIMITATIONS

1. **Lighting Dependency**: Poor lighting reduces face detection accuracy
2. **Face Angle**: Extreme head rotations may lose landmarks
3. **Glasses/Sunglasses**: May affect eye detection accuracy
4. **Audio Thresholds**: Hardcoded RMS thresholds don't adapt to mic sensitivity
5. **Single Face**: System assumes one driver; multi-face detection would need changes
6. **No Context**: System doesn't know if vehicle is parked, stopped, or moving

---

## SUMMARY

This is a **real-time multimodal monitoring system** that:
1. Captures video from camera/file in 30 FPS
2. Detects facial landmarks using MediaPipe (468 points)
3. Analyzes 4 independent signals: emotion, drowsiness, head pose, audio
4. Combines signals using rule-based fusion logic
5. Outputs risk level (SAFE → CRITICAL) with visual/audio alerts
6. Logs results to file every 5 seconds
7. Displays live HUD overlay with all metrics

**Core Innovation**: Lightweight, interpretable, rule-based fusion of independent modalities (no heavy ML model needed for fusion layer).

## System Output Screenshots

### Detection Under Normal Conditions

![Detection Under Normal Conditions](screenshot_1778004875.png)

**Figure 1:** Detection under normal driving conditions showing SAFE status with stable head pose, normal emotion, and alert eye state.

---

### Detection Under Emergency Conditions

![Emergency Condition Detection](screenshot_1778061105.png)

**Figure 2:** Emergency condition detection showing CRITICAL risk level due to driver drowsiness, stress, or distraction.

---

## Run locally

Activate the project virtual environment and start the app:

```bash
cd /Users/sayanbiswas/Documents/driver_project
source venv/bin/activate
python main.py --no-audio
```

Or use the helper script:

```bash
cd /Users/sayanbiswas/Documents/driver_project
./run.sh
```

## macOS camera permissions

If the app fails to open the camera, allow access in:

`System Settings → Privacy & Security → Camera`

Grant permission for the app launching Python (`Terminal` or `Visual Studio Code`).

## Alternative input

If your camera still cannot open, you can use a recorded video file instead:

```bash
python main.py --video path/to/video.mp4 --no-audio
```
