#!/usr/bin/env python3

"""
MLX Vision Test Runner
Automated test pipeline for the complete system

Usage:
python3.11 run_tests.py --all
python3.11 run_tests.py --core
python3.11 run_tests.py --nfl  
python3.11 run_tests.py --screen
python3.11 run_tests.py --live --monitor 1
"""

import subprocess
import sys
import time
import argparse
from pathlib import Path
import os

class Colors:
    """Terminal colors for better output"""
    HEADER = '\033[95m'
    OKBLUE = '\033[94m' 
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'

class TestRunner:
    """MLX Vision Test Pipeline Runner"""
    
    def __init__(self):
        self.test_results = []
        self.failed_tests = []
        self.start_time = time.time()
        
        # Test configurations
        self.tests = {
            'core': [
                ('Core Operations', 'python3.11 simple_test.py'),
                ('Model Architecture', 'python3.11 test_models.py'),
                ('Debug Operations', 'python3.11 debug_test.py')
            ],
            'nfl': [
                ('NFL Models', 'python3.11 test_nfl.py'),
                ('NFL Demo System', 'python3.11 examples/nfl_demo.py')
            ],
            'screen': [
                ('Screen Capture Basic', 'python3.11 test_screen_capture.py --monitor 1 --test-duration 3'),
                ('NFL Detection', 'python3.11 test_screen_capture.py --monitor 1 --detect-nfl --test-duration 2')
            ]
        }
    
    def print_header(self, text: str):
        """Print colored header"""
        print(f"\n{Colors.BOLD}{Colors.HEADER}{'='*60}")
        print(f"🏈 {text}")
        print(f"{'='*60}{Colors.ENDC}")
    
    def print_success(self, text: str):
        """Print success message"""
        print(f"{Colors.OKGREEN}✅ {text}{Colors.ENDC}")
    
    def print_error(self, text: str):
        """Print error message"""
        print(f"{Colors.FAIL}❌ {text}{Colors.ENDC}")
    
    def print_warning(self, text: str):
        """Print warning message"""
        print(f"{Colors.WARNING}⚠️  {text}{Colors.ENDC}")
    
    def print_info(self, text: str):
        """Print info message"""
        print(f"{Colors.OKCYAN}ℹ️  {text}{Colors.ENDC}")
    
    def run_command(self, command: str, timeout: int = 60) -> tuple:
        """Run a command and return success status and output"""
        try:
            print(f"{Colors.OKBLUE}Running: {command}{Colors.ENDC}")
            
            # Run command with timeout
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            
            success = result.returncode == 0
            output = result.stdout if success else result.stderr
            
            return success, output, result.returncode
            
        except subprocess.TimeoutExpired:
            return False, f"Command timed out after {timeout} seconds", -1
        except Exception as e:
            return False, f"Command failed with exception: {e}", -1
    
    def run_test_category(self, category: str) -> bool:
        """Run all tests in a category"""
        
        if category not in self.tests:
            self.print_error(f"Unknown test category: {category}")
            return False
        
        self.print_header(f"{category.upper()} TESTS")
        
        category_success = True
        
        for test_name, command in self.tests[category]:
            print(f"\n{Colors.BOLD}🧪 Testing: {test_name}{Colors.ENDC}")
            
            start_time = time.time()
            success, output, return_code = self.run_command(command)
            duration = time.time() - start_time
            
            if success:
                self.print_success(f"{test_name} passed ({duration:.1f}s)")
                self.test_results.append((test_name, True, duration))
            else:
                self.print_error(f"{test_name} failed ({duration:.1f}s)")
                self.print_error(f"Return code: {return_code}")
                if output:
                    print(f"{Colors.FAIL}Error output:{Colors.ENDC}")
                    print(output[:500] + "..." if len(output) > 500 else output)
                
                self.test_results.append((test_name, False, duration))
                self.failed_tests.append((test_name, command, output))
                category_success = False
        
        return category_success
    
    def check_dependencies(self):
        """Check that required dependencies are available"""
        
        self.print_header("DEPENDENCY CHECK")
        
        dependencies = [
            ('MLX', 'python3.11 -c "import mlx.core as mx; print(f\'MLX {mx.__version__}\')"'),
            ('Screen Capture', 'python3.11 -c "import mss, cv2, PIL; print(\'Screen capture OK\')"'),
            ('NumPy', 'python3.11 -c "import numpy; print(f\'NumPy {numpy.__version__}\')"')
        ]
        
        all_deps_ok = True
        
        for dep_name, check_command in dependencies:
            success, output, _ = self.run_command(check_command)
            if success:
                self.print_success(f"{dep_name}: {output.strip()}")
            else:
                self.print_error(f"{dep_name}: Not available")
                all_deps_ok = False
        
        return all_deps_ok
    
    def check_environment(self):
        """Check the test environment"""
        
        self.print_header("ENVIRONMENT CHECK")
        
        # Check if we're in the right directory
        if not Path('simple_test.py').exists():
            self.print_error("Not in MLX Vision directory - missing test files")
            return False
        
        # Check Python version
        python_version = sys.version_info
        if python_version.major != 3 or python_version.minor < 9:
            self.print_error(f"Python {python_version.major}.{python_version.minor} detected, need Python 3.9+")
            return False
        
        self.print_success(f"Python {python_version.major}.{python_version.minor}.{python_version.micro}")
        self.print_success(f"Working directory: {os.getcwd()}")
        self.print_success(f"Test files found")
        
        return True
    
    def run_live_test(self, monitor: int = 1):
        """Run live analysis test"""
        
        self.print_header("LIVE ANALYSIS TEST")
        
        self.print_info("This test requires:")
        self.print_info("1. Screen recording permissions (macOS)")
        self.print_info("2. NFL game visible on specified monitor")
        self.print_info("3. Clean game feed (minimal overlays)")
        
        response = input(f"\n{Colors.BOLD}Continue with live test on monitor {monitor}? (y/n): {Colors.ENDC}")
        if response.lower() != 'y':
            self.print_warning("Live test skipped by user")
            return True
        
        # Test screen capture first
        self.print_info("Testing screen capture...")
        success, output, _ = self.run_command(f'python3.11 test_screen_capture.py --monitor {monitor} --test-duration 2')
        
        if not success:
            self.print_error("Screen capture test failed - cannot run live analysis")
            return False
        
        self.print_success("Screen capture working")
        
        # Run live analysis for short duration
        self.print_info("Starting live analysis (will run for 10 seconds)...")
        self.print_info("Press Ctrl+C to stop early")
        
        try:
            # Use timeout to limit test duration
            success, output, _ = self.run_command(f'timeout 10s python3.11 live_nfl_analyzer.py --monitor {monitor}', timeout=15)
            
            # Timeout is expected, so treat it as success
            if "timeout" in str(output).lower() or success:
                self.print_success("Live analysis test completed")
                return True
            else:
                self.print_error("Live analysis failed to start")
                return False
                
        except KeyboardInterrupt:
            self.print_success("Live analysis stopped by user")
            return True
    
    def print_summary(self):
        """Print test summary"""
        
        duration = time.time() - self.start_time
        
        self.print_header("TEST SUMMARY")
        
        passed = sum(1 for _, success, _ in self.test_results if success)
        total = len(self.test_results)
        
        print(f"\n{Colors.BOLD}Results:{Colors.ENDC}")
        print(f"  Total tests: {total}")
        print(f"  Passed: {Colors.OKGREEN}{passed}{Colors.ENDC}")
        print(f"  Failed: {Colors.FAIL}{total - passed}{Colors.ENDC}")
        print(f"  Duration: {duration:.1f}s")
        
        if self.test_results:
            print(f"\n{Colors.BOLD}Individual Results:{Colors.ENDC}")
            for test_name, success, test_duration in self.test_results:
                status = f"{Colors.OKGREEN}✅ PASS" if success else f"{Colors.FAIL}❌ FAIL"
                print(f"  {status}{Colors.ENDC} {test_name} ({test_duration:.1f}s)")
        
        if self.failed_tests:
            print(f"\n{Colors.BOLD}{Colors.FAIL}Failed Tests:{Colors.ENDC}")
            for test_name, command, error in self.failed_tests:
                print(f"\n{Colors.FAIL}❌ {test_name}{Colors.ENDC}")
                print(f"   Command: {command}")
                if error:
                    print(f"   Error: {error[:200]}...")
        
        # Overall status
        if passed == total and total > 0:
            self.print_success(f"All {total} tests passed! 🎉")
            print(f"\n{Colors.OKGREEN}{Colors.BOLD}🏈 MLX Vision NFL system is ready!{Colors.ENDC}")
        elif total == 0:
            self.print_warning("No tests were run")
        else:
            self.print_error(f"{total - passed} tests failed")
            print(f"\n{Colors.FAIL}{Colors.BOLD}❌ System not ready - fix failed tests{Colors.ENDC}")

def main():
    """Main test runner"""
    
    parser = argparse.ArgumentParser(description='MLX Vision Test Pipeline')
    parser.add_argument('--all', action='store_true', help='Run all tests')
    parser.add_argument('--core', action='store_true', help='Run core functionality tests')
    parser.add_argument('--nfl', action='store_true', help='Run NFL model tests')
    parser.add_argument('--screen', action='store_true', help='Run screen capture tests')
    parser.add_argument('--live', action='store_true', help='Run live analysis test')
    parser.add_argument('--monitor', type=int, default=1, help='Monitor for screen capture tests')
    parser.add_argument('--skip-deps', action='store_true', help='Skip dependency check')
    parser.add_argument('--skip-env', action='store_true', help='Skip environment check')
    
    args = parser.parse_args()
    
    # Default to all tests if no specific category selected
    if not any([args.all, args.core, args.nfl, args.screen, args.live]):
        args.all = True
    
    runner = TestRunner()
    
    print(f"{Colors.BOLD}{Colors.HEADER}🏈 MLX VISION NFL TEST PIPELINE 🏈{Colors.ENDC}")
    print(f"{Colors.OKCYAN}Testing complete NFL analysis system...{Colors.ENDC}")
    
    # Environment checks
    if not args.skip_env:
        if not runner.check_environment():
            print(f"\n{Colors.FAIL}❌ Environment check failed{Colors.ENDC}")
            return 1
    
    # Dependency checks  
    if not args.skip_deps:
        if not runner.check_dependencies():
            print(f"\n{Colors.FAIL}❌ Dependency check failed{Colors.ENDC}")
            return 1
    
    # Run selected test categories
    overall_success = True
    
    if args.all or args.core:
        if not runner.run_test_category('core'):
            overall_success = False
    
    if args.all or args.nfl:
        if not runner.run_test_category('nfl'):
            overall_success = False
    
    if args.all or args.screen:
        if not runner.run_test_category('screen'):
            overall_success = False
    
    if args.live:
        if not runner.run_live_test(args.monitor):
            overall_success = False
    
    # Print summary
    runner.print_summary()
    
    return 0 if overall_success else 1

if __name__ == "__main__":
    sys.exit(main())