# OpenCV DNN Face Detector

A real-time face detection application built with C++ and OpenCV DNN using a pre-trained Caffe SSD model.

## Overview

- Uses a webcam feed for real-time video input.
- Uses OpenCV DNN for face detection.
- Uses a pre-trained Caffe SSD face detection model.
- Displays bounding boxes and confidence scores on detected faces.

## Demo

![Real-time face detection demo](assets/face-detection-demo.png)

## Features

- Real-time webcam capture
- Face detection using OpenCV DNN
- Pre-trained Caffe SSD model
- Bounding-box visualization
- Detection confidence display
- Screenshot capture

## Technology Stack

- C++17
- OpenCV 4
- OpenCV DNN
- Caffe SSD
- CMake

## Requirements

- C++17-compatible compiler
- CMake
- OpenCV 4.x with Caffe importer support
- Webcam

## Compatibility

This project uses the original preserved Caffe SSD model from the capstone submission. OpenCV 5 has removed the Caffe importer, so this repository is intended for OpenCV 4.x and does not claim OpenCV 5 support.

## Build on macOS

```bash
brew install cmake opencv@4

cmake -S . -B build \
  -DOpenCV_DIR="$(brew --prefix opencv@4)/lib/cmake/opencv4"

cmake --build build
```

## Run

Automatic model discovery:

```bash
./build/bin/OpenCV_DNN_Face_Detector
```

Explicit model paths:

```bash
./build/bin/OpenCV_DNN_Face_Detector \
  models/deploy.prototxt \
  models/res10_300x300_ssd_iter_140000.caffemodel
```

## Controls

- `Esc` - exit the application
- `+` or `s` - save the current frame as `photo_*.png` in the current working directory

## Project Background

This repository originates from a 2021–2022 university capstone project. The original concept aimed to improve eye contact in video calls, but the preserved implementation is limited to real-time face detection using OpenCV DNN.

The original submission is preserved under the `capstone-submission-2022` tag. The current `portfolio-refactor` branch reorganizes the repository structure, updates the build setup, and documents the implementation for portfolio presentation.

## My Contribution

- Researched available face-detection implementations
- Integrated the OpenCV DNN and Caffe SSD pipeline
- Helped complete the working prototype for project delivery
- Reorganized and documented the repository for portfolio presentation

## Verified Environment

- macOS
- CMake configuration passed
- C++ build passed
- OpenCV 4
- Caffe model loading passed
- Webcam capture passed
- Real-time face detection passed
- Bounding-box and confidence visualization passed

## Limitations

- Requires OpenCV 4.x because OpenCV 5 removed the Caffe importer
- Detection performance may vary with lighting, head pose, and occlusion
- No eye detection
- No identity recognition
- No gaze estimation
- No gaze redirection

## Project Structure

- `src/` - C++ source code
- `models/` - pre-trained Caffe model and deployment prototxt
- `assets/` - demo image assets
- `docs/` - documentation and project notes
- `visual-studio/` - Visual Studio project files (included but unverified)
- `CMakeLists.txt` - cross-platform build script
- `.gitignore` - ignored files for build artifacts and IDE files
- `README.md` - project documentation
- `THIRD_PARTY_NOTICES.md` - third-party attribution and licensing notes

## Notes

The repository does not include a license file. Verify third-party component licensing before redistribution.

