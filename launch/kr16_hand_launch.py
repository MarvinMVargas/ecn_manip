import os
from ament_index_python.packages import get_package_share_directory
from simple_launch import SimpleLauncher

sl = SimpleLauncher()

_pkg_share = get_package_share_directory('ecn_manip')
_default_palm = os.path.join(_pkg_share, 'models', 'palm_detection_mediapipe_2023feb.onnx')
_default_lm = os.path.join(_pkg_share, 'models', 'handpose_estimation_mediapipe_2023feb.onnx')
if not os.path.exists(_default_palm):
    _default_palm = ''
if not os.path.exists(_default_lm):
    _default_lm = ''

sl.declare_arg('rviz', default_value=True, description='Launch RViz2 visualization')
sl.declare_arg('camera_index', default_value=0, description='Webcam device index (/dev/videoN)')
sl.declare_arg('video_source', default_value='', description='Optional video file path, /dev/videoN, or "synthetic"')
sl.declare_arg('synthetic_pattern', default_value='circle', description='Synthetic test pattern (static, step, circle, figure8, occlusion, limits)')
sl.declare_arg('backend', default_value='auto', description='Hand detection backend (auto, onnx, skin)')
sl.declare_arg('palm_model_path', default_value=_default_palm, description='Path to MediaPipe palm detection ONNX model')
sl.declare_arg('landmark_model_path', default_value=_default_lm, description='Path to MediaPipe hand landmarker ONNX model')
sl.declare_arg('clutch_gesture', default_value='open_hand', description='Clutch gesture (open_hand, pinch, fist, always, auto)')
sl.declare_arg('show_gui', default_value=True, description='Show OpenCV debug window with overlays')
sl.declare_arg('mirror_image', default_value=True, description='Mirror webcam feed horizontally')
sl.declare_arg('fps', default_value=30.0, description='Vision processing target FPS')
sl.declare_arg('ema_alpha', default_value=0.25, description='EMA smoothing factor (0.15 - 0.35)')
sl.declare_arg('deadzone_pos', default_value=0.005, description='Position deadzone [m]')
sl.declare_arg('deadzone_rot', default_value=0.02, description='Orientation deadzone [rad]')
sl.declare_arg('tracking_timeout_ms', default_value=500.0, description='Loss-of-tracking timeout [ms]')
sl.declare_arg('lambda_lin', default_value=2.5, description='Proportional linear control gain')
sl.declare_arg('lambda_rot', default_value=2.0, description='Proportional angular control gain')
sl.declare_arg('enable_orientation', default_value=True, description='Enable 6-DOF orientation tracking')
sl.declare_arg('relative_mode', default_value=True, description='Use clutch-relative (mouse-indexing) position/orientation control')
sl.declare_arg('relative_pos_gain', default_value=1.8, description='Position sensitivity gain in clutch-relative mode')
sl.declare_arg('launch_vision', default_value=True, description='Launch the OpenCV hand_pose_node')


def launch_setup():
    sl.robot_state_publisher('ecn_manip', 'kr16.urdf', 'robots')

    if sl.arg('rviz'):
        sl.rviz(sl.find('ecn_manip', 'kr16.rviz', 'launch'))

    sl.node('ecn_manip', 'arm_bridge.py', 'simulation')

    sl.node(
        'ecn_manip',
        'kr16_hand_control',
        'kr16_hand_control',
        parameters={
            'lambda_lin': float(sl.arg('lambda_lin')),
            'lambda_rot': float(sl.arg('lambda_rot')),
            'enable_orientation': bool(sl.arg('enable_orientation')),
            'command_timeout_ms': float(sl.arg('tracking_timeout_ms')),
            'x_min': 0.8,
            'x_max': 1.4,
            'y_min': -0.5,
            'y_max': 0.5,
            'z_min': 0.6,
            'z_max': 1.4,
        },
    )

    if sl.arg('launch_vision'):
        sl.node(
            'ecn_manip',
            'hand_pose_node',
            'hand_pose_node',
            parameters={
                'camera_index': int(sl.arg('camera_index')),
                'video_source': str(sl.arg('video_source')),
                'synthetic_pattern': str(sl.arg('synthetic_pattern')),
                'backend': str(sl.arg('backend')),
                'palm_model_path': str(sl.arg('palm_model_path')),
                'landmark_model_path': str(sl.arg('landmark_model_path')),
                'clutch_gesture': str(sl.arg('clutch_gesture')),
                'show_gui': bool(sl.arg('show_gui')),
                'mirror_image': bool(sl.arg('mirror_image')),
                'fps': float(sl.arg('fps')),
                'ema_alpha': float(sl.arg('ema_alpha')),
                'deadzone_pos': float(sl.arg('deadzone_pos')),
                'deadzone_rot': float(sl.arg('deadzone_rot')),
                'tracking_timeout_ms': float(sl.arg('tracking_timeout_ms')),
                'enable_orientation': bool(sl.arg('enable_orientation')),
                'relative_mode': bool(sl.arg('relative_mode')),
                'relative_pos_gain': float(sl.arg('relative_pos_gain')),
                'x_min': 0.8,
                'x_max': 1.4,
                'y_min': -0.5,
                'y_max': 0.5,
                'z_min': 0.6,
                'z_max': 1.4,
            },
        )

    return sl.launch_description()


generate_launch_description = sl.launch_description(launch_setup)
