#!/usr/bin/env python3

"""
Test Screen Capture for Live NFL Analysis

This script tests the screen capture functionality and shows you what it can detect.
Run this first to make sure everything works before running the full NFL analyzer.

Requirements:
pip install opencv-python pillow mss numpy

Usage:
python3.11 test_screen_capture.py --monitor 1 --show-preview
"""

import cv2
import numpy as np
import time
import argparse
from typing import Optional, Tuple

# Screen capture dependencies
try:
    import mss
    from PIL import Image
    SCREEN_CAPTURE_AVAILABLE = True
    print("✅ Screen capture dependencies available")
except ImportError as e:
    print(f"❌ Screen capture not available: {e}")
    print("📦 Install with: pip install mss pillow opencv-python")
    SCREEN_CAPTURE_AVAILABLE = False

class SimpleScreenCapture:
    """Simple screen capture for testing"""
    
    def __init__(self, monitor: int = 1, region: Optional[Tuple[int, int, int, int]] = None):
        if not SCREEN_CAPTURE_AVAILABLE:
            raise ImportError("Screen capture dependencies not available")
        
        self.sct = mss.mss()
        self.monitor = monitor
        
        # Show available monitors
        print(f"📺 Available monitors: {len(self.sct.monitors)} total")
        for i, monitor_info in enumerate(self.sct.monitors):
            if i == 0:
                continue  # Skip "All in One" monitor
            print(f"  Monitor {i}: {monitor_info}")
        
        # Setup capture region
        if region:
            self.capture_region = {
                "top": region[1],
                "left": region[0], 
                "width": region[2] - region[0],
                "height": region[3] - region[1]
            }
            print(f"📏 Using custom region: {region}")
        else:
            # Use specified monitor
            if monitor < len(self.sct.monitors):
                self.capture_region = self.sct.monitors[monitor]
                print(f"📺 Using monitor {monitor}: {self.capture_region}")
            else:
                print(f"❌ Monitor {monitor} not available, using monitor 1")
                self.capture_region = self.sct.monitors[1]
        
        print(f"✅ Capture region setup: {self.capture_region}")
    
    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture single frame"""
        try:
            # Capture screen
            screenshot = self.sct.grab(self.capture_region)
            
            # Convert to numpy array
            frame = np.array(screenshot)
            
            # Convert BGRA to RGB
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
            
            return frame
        except Exception as e:
            print(f"❌ Capture failed: {e}")
            return None
    
    def test_capture_rate(self, duration: int = 10) -> dict:
        """Test capture rate and performance"""
        
        print(f"🧪 Testing capture rate for {duration} seconds...")
        
        frames_captured = 0
        total_time = 0
        capture_times = []
        
        start_time = time.time()
        
        while time.time() - start_time < duration:
            frame_start = time.time()
            
            frame = self.capture_frame()
            
            frame_time = time.time() - frame_start
            capture_times.append(frame_time)
            
            if frame is not None:
                frames_captured += 1
                total_time += frame_time
                
                # Show progress
                if frames_captured % 30 == 0:
                    avg_fps = frames_captured / (time.time() - start_time)
                    avg_capture_time = np.mean(capture_times[-30:]) * 1000
                    print(f"  📊 {frames_captured} frames | {avg_fps:.1f} FPS | {avg_capture_time:.1f}ms/frame")
            
            # Small delay to prevent maxing CPU
            time.sleep(0.01)
        
        elapsed = time.time() - start_time
        
        results = {
            'frames_captured': frames_captured,
            'elapsed_time': elapsed,
            'average_fps': frames_captured / elapsed,
            'average_capture_time': np.mean(capture_times) * 1000,
            'min_capture_time': min(capture_times) * 1000,
            'max_capture_time': max(capture_times) * 1000
        }
        
        return results

def detect_nfl_graphics(frame: np.ndarray) -> dict:
    """Simple detection of NFL-like graphics"""
    
    height, width = frame.shape[:2]
    
    # Convert to HSV for better color detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)
    
    # Look for typical NFL field colors (green)
    green_lower = np.array([35, 40, 40])
    green_upper = np.array([85, 255, 255])
    green_mask = cv2.inRange(hsv, green_lower, green_upper)
    
    # Look for white (yard lines, uniforms)
    white_lower = np.array([0, 0, 200])
    white_upper = np.array([180, 30, 255])
    white_mask = cv2.inRange(hsv, white_lower, white_upper)
    
    # Look for typical scoreboard areas (top and bottom bars)
    top_region = frame[:int(height*0.15), :]
    bottom_region = frame[int(height*0.85):, :]
    
    # Simple text detection (look for high contrast areas)
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    
    # Calculate some basic stats
    green_percentage = (cv2.countNonZero(green_mask) / (height * width)) * 100
    white_percentage = (cv2.countNonZero(white_mask) / (height * width)) * 100
    
    # Look for horizontal lines (yard markers)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100, minLineLength=100, maxLineGap=10)
    
    horizontal_lines = 0
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # Check if line is roughly horizontal
            if abs(y2 - y1) < 20 and abs(x2 - x1) > 50:
                horizontal_lines += 1
    
    return {
        'green_percentage': green_percentage,
        'white_percentage': white_percentage,
        'horizontal_lines': horizontal_lines,
        'likely_football_field': green_percentage > 20 and horizontal_lines > 5,
        'has_scoreboard_area': True  # Always true for now
    }

def main():
    """Main test function"""
    
    parser = argparse.ArgumentParser(description='Test Screen Capture for NFL Analysis')
    parser.add_argument('--monitor', type=int, default=1, help='Monitor number to capture')
    parser.add_argument('--region', type=str, help='Capture region as "x1,y1,x2,y2"')
    parser.add_argument('--show-preview', action='store_true', help='Show live preview window')
    parser.add_argument('--test-duration', type=int, default=10, help='Test duration in seconds')
    parser.add_argument('--detect-nfl', action='store_true', help='Try to detect NFL graphics')
    
    args = parser.parse_args()
    
    print("🏈 NFL Screen Capture Test")
    print("=" * 40)
    
    if not SCREEN_CAPTURE_AVAILABLE:
        return
    
    # Parse region if provided
    region_coords = None
    if args.region:
        try:
            coords = [int(x) for x in args.region.split(',')]
            if len(coords) == 4:
                region_coords = tuple(coords)
                print(f"📏 Using custom region: {region_coords}")
            else:
                print("❌ Invalid region format. Use: x1,y1,x2,y2")
                return
        except:
            print("❌ Could not parse region coordinates")
            return
    
    try:
        # Initialize capture
        capture = SimpleScreenCapture(args.monitor, region_coords)
        
        # Test basic capture
        print(f"\n🧪 Testing basic screen capture...")
        test_frame = capture.capture_frame()
        
        if test_frame is None:
            print("❌ Could not capture frame")
            return
        
        print(f"✅ Successfully captured frame: {test_frame.shape}")
        
        # Test capture rate
        print(f"\n⚡ Testing capture performance...")
        perf_results = capture.test_capture_rate(args.test_duration)
        
        print(f"\n📊 PERFORMANCE RESULTS:")
        print(f"  Frames captured: {perf_results['frames_captured']}")
        print(f"  Average FPS: {perf_results['average_fps']:.1f}")
        print(f"  Average capture time: {perf_results['average_capture_time']:.1f}ms")
        print(f"  Min capture time: {perf_results['min_capture_time']:.1f}ms")
        print(f"  Max capture time: {perf_results['max_capture_time']:.1f}ms")
        
        # NFL graphics detection
        if args.detect_nfl:
            print(f"\n🏈 Testing NFL graphics detection...")
            nfl_results = detect_nfl_graphics(test_frame)
            
            print(f"📊 NFL DETECTION RESULTS:")
            print(f"  Green field percentage: {nfl_results['green_percentage']:.1f}%")
            print(f"  White elements percentage: {nfl_results['white_percentage']:.1f}%")
            print(f"  Horizontal lines detected: {nfl_results['horizontal_lines']}")
            print(f"  Likely football field: {'YES' if nfl_results['likely_football_field'] else 'NO'}")
        
        # Live preview
        if args.show_preview:
            print(f"\n🎥 Starting live preview... (Press 'q' to quit)")
            
            fps_counter = 0
            fps_start = time.time()
            
            try:
                while True:
                    frame = capture.capture_frame()
                    
                    if frame is not None:
                        # Convert RGB to BGR for OpenCV display
                        display_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        
                        # Resize if too large
                        height, width = display_frame.shape[:2]
                        if width > 1200:
                            scale = 1200 / width
                            new_width = 1200
                            new_height = int(height * scale)
                            display_frame = cv2.resize(display_frame, (new_width, new_height))
                        
                        # Add FPS overlay
                        fps_counter += 1
                        current_time = time.time()
                        if current_time - fps_start >= 1.0:
                            fps = fps_counter / (current_time - fps_start)
                            fps_counter = 0
                            fps_start = current_time
                        else:
                            fps = 0
                        
                        if fps > 0:
                            cv2.putText(display_frame, f"FPS: {fps:.1f}", (10, 30), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                        
                        # Show preview
                        cv2.imshow('NFL Screen Capture Preview', display_frame)
                        
                        # Check for quit
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    
                    time.sleep(0.033)  # ~30 FPS
            
            except KeyboardInterrupt:
                print("\n⏹️  Preview stopped by user")
            finally:
                cv2.destroyAllWindows()
        
        print(f"\n✅ Screen capture test completed successfully!")
        print(f"\n🎯 Ready for live NFL analysis!")
        print(f"   Run: python3.11 live_nfl_analyzer.py --monitor {args.monitor}")
        if region_coords:
            print(f"   With region: --region \"{args.region}\"")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()