# MLX Vision Test Pipeline

Complete testing guide for the MLX Vision NFL analysis system, from basic functionality to live game analysis.

---

## 🧪 Test Pipeline Overview

The test pipeline is designed to validate each component incrementally:

1. **Core MLX Operations** → Basic computer vision functions
2. **Model Components** → Neural network architectures  
3. **NFL Models** → Football-specific analysis
4. **Screen Capture** → Monitor capture functionality
5. **Live Analysis** → Real-time NFL game analysis
6. **Integration Tests** → End-to-end validation

---

## 📋 Complete Test Checklist

### ✅ Phase 1: Core Operations Tests
```bash
# Test fundamental MLX Vision operations
python3.11 simple_test.py
python3.11 debug_test.py  
python3.11 test_models.py
```

**Expected Results:**
```
=== Box Area Test ===          ✅ PASSED
=== IoU Computation Test ===   ✅ PASSED  
=== NMS Algorithm Test ===     ✅ PASSED
=== Anchor Generation Test === ✅ PASSED
=== Transform Test ===         ✅ PASSED
```

### ✅ Phase 2: NFL Model Tests
```bash
# Test NFL-specific models and analysis
python3.11 test_nfl.py
python3.11 examples/nfl_demo.py
```

**Expected Results:**
```
✓ NFL Player Detection working
✓ Formation Analysis working
✓ Play Prediction working
✓ Game Simulation working perfectly
```

### ✅ Phase 3: Screen Capture Tests
```bash
# Test screen capture capabilities
python3.11 test_screen_capture.py --monitor 1 --show-preview
python3.11 test_screen_capture.py --monitor 1 --detect-nfl --test-duration 5
```

**Expected Results:**
```
✅ Successfully captured frame: (1080, 1920, 3)
📊 PERFORMANCE RESULTS:
  Average FPS: 28.3
  Average capture time: 35.2ms
```

### ✅ Phase 4: Live Analysis Tests
```bash
# Test live NFL analysis system
python3.11 live_nfl_analyzer.py --test
# OR run with actual screen capture
python3.11 live_nfl_analyzer.py --monitor 1 --region "200,100,1720,900"
```

**Expected Results:**
```
🏈 LIVE NFL ANALYSIS - FPS: 25.1 | Processing: 42.3ms
✅ Real-time player detection
✅ Formation recognition
✅ Play prediction  
✅ Strategic insights
```

---

## 🔬 Detailed Test Instructions

### **Step 1: Environment Setup**
```bash
# Ensure you're in the correct directory
cd /Users/smokestack/Projects/MLXSmokeStack/mlx_vision

# Verify MLX installation
python3.11 -c "import mlx.core as mx; print(f'MLX version: {mx.__version__}')"

# Install live analysis dependencies
pip install -r requirements_live.txt
```

### **Step 2: Core Functionality Tests**

#### A. Basic Operations Test
```bash
python3.11 simple_test.py
```
**What it tests:**
- Bounding box operations (IoU, transforms)
- Non-maximum suppression algorithms
- Anchor generation
- MLX compatibility

**Success criteria:**
- All operations return correct numerical results
- No MLX API errors
- Processing completes in <1 second

#### B. Model Architecture Test  
```bash
python3.11 test_models.py
```
**What it tests:**
- ConvBNAct building blocks
- Detection head architecture
- Backbone networks
- End-to-end model inference

**Success criteria:**
- Model creates 1.5M parameters
- Forward pass completes successfully
- Output shapes are correct
- No gradient flow issues

### **Step 3: NFL-Specific Tests**

#### A. NFL Models Test
```bash
python3.11 test_nfl.py
```
**What it tests:**
- NFL player position detection
- Formation analysis (offense/defense)
- Play prediction logic
- Game state simulation

**Success criteria:**
- Player detection identifies positions
- Formation analysis shows realistic formations
- Play predictions match game situations
- Game simulation runs complete drives

#### B. NFL Demo System
```bash
python3.11 examples/nfl_demo.py
```
**What it tests:**
- Complete NFL analytics pipeline
- Drive-level analysis
- Scouting report generation
- Real-time insights

**Success criteria:**
- Complete game analysis runs
- Realistic play-by-play progression
- Strategic insights are relevant
- Performance metrics are reasonable

### **Step 4: Screen Capture Tests**

#### A. Basic Capture Test
```bash
python3.11 test_screen_capture.py --monitor 1
```
**What it tests:**
- Monitor detection and enumeration
- Basic frame capture functionality
- Performance benchmarking
- Memory usage patterns

**Success criteria:**
- Detects available monitors
- Captures frames consistently
- Achieves >20 FPS on Apple Silicon
- No memory leaks over time

#### B. Live Preview Test
```bash
python3.11 test_screen_capture.py --monitor 1 --show-preview
```
**What it tests:**
- Real-time capture and display
- Frame rate consistency
- OpenCV display functionality
- User interaction (quit with 'q')

**Success criteria:**
- Smooth preview window display
- Consistent frame rate display
- No significant lag or stuttering
- Clean exit on user command

#### C. NFL Graphics Detection
```bash
python3.11 test_screen_capture.py --monitor 1 --detect-nfl
```
**What it tests:**
- Green field detection (color analysis)
- White line detection (yard markers)
- Horizontal line detection (field structure)
- NFL broadcast identification

**Success criteria:**
- Detects green field areas >20%
- Identifies horizontal yard lines
- Correctly classifies NFL vs non-NFL content
- Processing completes quickly

### **Step 5: Live Analysis Tests**

#### A. System Integration Test
```bash
python3.11 live_nfl_analyzer.py --test
```
**What it tests:**
- Complete system initialization
- Model loading and compilation
- Threading and queue management
- Performance monitoring

**Success criteria:**
- All models load successfully
- JIT compilation completes
- Threading starts without errors
- Performance metrics are reasonable

#### B. Live Capture Analysis
```bash
# Start with a region to improve performance
python3.11 live_nfl_analyzer.py --monitor 1 --region "200,100,1720,900"
```
**What it tests:**
- Real-time screen capture
- Live frame analysis
- Real-time display updates
- System performance under load

**Success criteria:**
- Consistent >20 FPS analysis
- Real-time display updates
- No dropped frames or stuttering
- Graceful handling of interruption

---

## 🎯 Performance Benchmarks

### **Target Performance Metrics**

| Test | Apple M1 | Apple M1 Pro | Apple M2 |
|------|----------|--------------|----------|
| Core Operations | <1ms | <0.5ms | <0.5ms |
| Model Inference | 10-15ms | 5-10ms | 5-10ms |
| Screen Capture | 25-30 FPS | 30+ FPS | 30+ FPS |
| Live Analysis | 20-25 FPS | 25-30 FPS | 30+ FPS |

### **Memory Usage Targets**
- **Core Operations**: <50MB
- **Model Loading**: <200MB  
- **Live Analysis**: <400MB
- **Peak Usage**: <600MB

---

## 🐛 Troubleshooting Guide

### **Common Issues and Solutions**

#### "MLX not found" or Import Errors
```bash
# Check MLX installation
python3.11 -c "import mlx.core as mx; print('MLX OK')"

# Reinstall if needed
pip install mlx
```

#### "Screen capture dependencies not available"
```bash
# Install required packages
pip install mss pillow opencv-python

# Verify installation
python3.11 -c "import mss, cv2, PIL; print('Screen capture OK')"
```

#### Low Performance or High CPU Usage
```bash
# Test with smaller region
python3.11 live_nfl_analyzer.py --monitor 1 --region "400,200,1520,800"

# Lower target FPS
python3.11 live_nfl_analyzer.py --monitor 1 --fps 15
```

#### "No players detected" in Live Analysis
```bash
# Verify NFL content is visible
python3.11 test_screen_capture.py --monitor 1 --detect-nfl --show-preview

# Check capture region includes game area
python3.11 test_screen_capture.py --monitor 1 --region "0,0,1920,1080" --show-preview
```

#### macOS Screen Recording Permissions
1. System Preferences → Security & Privacy → Privacy
2. Screen Recording → Add Terminal/Python
3. Restart terminal and retry

---

## 📊 Test Results Validation

### **Expected Test Output Examples**

#### Core Operations Success:
```
🎉 All tests passed! MLX Vision operations working correctly.

Summary:
✓ Box operations (area, IoU, transform, clip)
✓ Non-Maximum Suppression
✓ Anchor generation
✓ MLX compatibility verified
```

#### NFL Models Success:
```
🏈 NFL Analysis System Test Complete!

Summary:
✓ Player position detection
✓ Formation analysis
✓ Play prediction
✓ Game simulation
✓ Real-time analytics ready!
```

#### Screen Capture Success:
```
📊 PERFORMANCE RESULTS:
  Frames captured: 283
  Average FPS: 28.3
  Average capture time: 35.2ms
  
📊 NFL DETECTION RESULTS:
  Green field percentage: 34.2%
  Horizontal lines detected: 12
  Likely football field: YES
```

#### Live Analysis Success:
```
🏈 LIVE NFL ANALYSIS - FPS: 28.3 | Processing: 35.2ms
======================================================================
🔍 REAL-TIME ANALYSIS:
   Players Detected: 18
   Formation: Shotgun vs Nickel
   Play Prediction: Pass-Medium (0.78)

⚡ PERFORMANCE:
   Analysis FPS: 28.3
   Processing Time: 35.2ms
```

---

## 🚀 Quick Test Commands

### **Run All Tests (Full Pipeline)**
```bash
# Core functionality
python3.11 simple_test.py && python3.11 test_models.py

# NFL capabilities  
python3.11 test_nfl.py && python3.11 examples/nfl_demo.py

# Screen capture
python3.11 test_screen_capture.py --monitor 1 --test-duration 3

# Live analysis (requires NFL game on screen)
python3.11 live_nfl_analyzer.py --monitor 1 --region "200,100,1720,900"
```

### **Quick Validation (30 seconds)**
```bash
# Essential tests only
python3.11 simple_test.py
python3.11 test_screen_capture.py --monitor 1 --test-duration 3
echo "✅ Core system validated"
```

### **Performance Test (Monitor System Load)**
```bash
# Run with system monitoring
top -pid $(pgrep python3.11) &
python3.11 live_nfl_analyzer.py --monitor 1
```

---

## 📋 Test Checklist for Game Day

Before using the system for live NFL analysis:

- [ ] **Core tests pass** (`simple_test.py`)
- [ ] **NFL models work** (`test_nfl.py`)  
- [ ] **Screen capture functional** (`test_screen_capture.py --show-preview`)
- [ ] **NFL detection working** (`test_screen_capture.py --detect-nfl`)
- [ ] **Performance acceptable** (>20 FPS)
- [ ] **Live analysis starts** (`live_nfl_analyzer.py`)
- [ ] **Monitor permissions set** (macOS)
- [ ] **NFL game visible** on target monitor
- [ ] **Region optimized** for performance

**🏈 Ready for live NFL analysis!**