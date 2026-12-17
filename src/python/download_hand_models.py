#!/usr/bin/env python3
"""
Download OpenCV Zoo MediaPipe Palm Detection and Hand Pose Estimation ONNX models
for use with ecn_manip's hand_pose_node (cv::dnn 21-keypoint backend).
"""

import argparse
import os
import urllib.request

MODELS = {
    'palm_detection_mediapipe_2023feb.onnx': (
        'https://github.com/opencv/opencv_zoo/raw/main/models/'
        'palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx'
    ),
    'handpose_estimation_mediapipe_2023feb.onnx': (
        'https://github.com/opencv/opencv_zoo/raw/main/models/'
        'handpose_estimation_mediapipe/handpose_estimation_mediapipe_2023feb.onnx'
    ),
}


def main():
    parser = argparse.ArgumentParser(description='Download MediaPipe ONNX models for hand_pose_node')
    parser.add_argument('--out-dir', default='models', help='Output directory for ONNX files')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for filename, url in MODELS.items():
        dst = os.path.join(args.out_dir, filename)
        if os.path.exists(dst):
            print(f'Already exists: {dst}')
            continue
        print(f'Downloading {filename} ...')
        urllib.request.urlretrieve(url, dst)
        print(f'Saved to {dst}')

    palm_path = os.path.abspath(os.path.join(args.out_dir, 'palm_detection_mediapipe_2023feb.onnx'))
    lm_path = os.path.abspath(os.path.join(args.out_dir, 'handpose_estimation_mediapipe_2023feb.onnx'))
    print('\nLaunch with ONNX 21-keypoint backend:')
    print(
        f'  ros2 launch ecn_manip kr16_hand_launch.py '
        f'backend:=onnx palm_model_path:={palm_path} landmark_model_path:={lm_path}'
    )


if __name__ == '__main__':
    main()
