# 1.2.0

## Fixed
- Fixed nearby objects being dropped: boxes are now passed to non-maximum suppression in the format OpenCV expects, for all model types
- Fixed `run_mac.sh` running on CPU only instead of CoreML

## Changed
- Updated ONNX Runtime to 1.32 for faster CoreML inference
- Faster post-processing for YOLO models with multiple outputs
- ONNX Runtime telemetry is now disabled however the detector is started

# 1.1.0

## Fixed
- Fixed macOS app double-click launch issue - now uses `.command` file approach instead of AppleScript to avoid automation permission errors
- Improved error handling in app launch script
- Fixed xattr command to work on all macOS versions

# 1.0.0

Initial Commits
