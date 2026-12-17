import os
from ament_index_python.packages import get_package_share_directory
from simple_launch import SimpleLauncher

sl = SimpleLauncher()

_pkg_share = get_package_share_directory('ecn_manip')
_default_pose_model = os.path.join(_pkg_share, 'models', 'movenet_lightning_cv45.onnx')
if not os.path.exists(_default_pose_model):
    _default_pose_model = os.path.join(_pkg_share, 'models', 'pose_estimation_mediapipe_2023mar.onnx')
if not os.path.exists(_default_pose_model):
    _default_pose_model = ''

sl.declare_arg('rviz', default_value=True, description='Launch RViz2 visualization')
sl.declare_arg('camera_index', default_value=0, description='Webcam device index (/dev/videoN)')
sl.declare_arg('video_source', default_value='', description='Optional video file path or /dev/videoN')
sl.declare_arg('pose_model_path', default_value=_default_pose_model, description='Path to BlazePose ONNX model')
sl.declare_arg('arm_side', default_value='right', description='Arm to mirror (right or left)')
sl.declare_arg('clutch_mode', default_value='always', description='Clutch mode (always or other_hand_up)')
sl.declare_arg('show_gui', default_value=True, description='Show OpenCV skeleton overlay window')
sl.declare_arg('mirror_image', default_value=True, description='Mirror webcam feed horizontally')
sl.declare_arg('fps', default_value=30.0, description='Vision processing target FPS')
sl.declare_arg('one_euro_min_cutoff', default_value=1.0, description='One-Euro filter min cutoff [Hz] for static jitter suppression')
sl.declare_arg('one_euro_beta', default_value=0.35, description='One-Euro filter speed slope for low-lag motion')
sl.declare_arg('deadzone_rad', default_value=0.025, description='Joint-angle deadzone [rad]')
sl.declare_arg('jump_threshold_rad', default_value=0.35, description='Per-joint jump threshold [rad] requiring multi-frame confirmation')
sl.declare_arg('jump_confirm_frames', default_value=3, description='Consecutive frames required to confirm a big jump')
sl.declare_arg('big_jump_traj_rad', default_value=0.25, description='Joint delta [rad] triggering 5th-degree polynomial trajectory')
sl.declare_arg('kp_joint', default_value=4.0, description='Joint-space proportional velocity gain')
sl.declare_arg('tracking_timeout_ms', default_value=500.0, description='Loss-of-tracking timeout [ms]')


def launch_setup():
    sl.robot_state_publisher('ecn_manip', 'kr16.urdf', 'robots')

    if sl.arg('rviz'):
        sl.rviz(sl.find('ecn_manip', 'kr16.rviz', 'launch'))

    sl.node('ecn_manip', 'arm_bridge.py', 'simulation')

    sl.node(
        'ecn_manip',
        'kr16_arm_control',
        'kr16_arm_control',
        parameters={
            'kp_joint': float(sl.arg('kp_joint')),
            'command_timeout_ms': float(sl.arg('tracking_timeout_ms')),
            'big_jump_traj_rad': float(sl.arg('big_jump_traj_rad')),
        },
    )

    sl.node(
        'ecn_manip',
        'arm_pose_node',
        'arm_pose_node',
        parameters={
            'camera_index': int(sl.arg('camera_index')),
            'video_source': str(sl.arg('video_source')),
            'pose_model_path': str(sl.arg('pose_model_path')),
            'arm_side': str(sl.arg('arm_side')),
            'clutch_mode': str(sl.arg('clutch_mode')),
            'show_gui': bool(sl.arg('show_gui')),
            'mirror_image': bool(sl.arg('mirror_image')),
            'fps': float(sl.arg('fps')),
            'one_euro_min_cutoff': float(sl.arg('one_euro_min_cutoff')),
            'one_euro_beta': float(sl.arg('one_euro_beta')),
            'deadzone_rad': float(sl.arg('deadzone_rad')),
            'jump_threshold_rad': float(sl.arg('jump_threshold_rad')),
            'jump_confirm_frames': int(sl.arg('jump_confirm_frames')),
            'tracking_timeout_ms': float(sl.arg('tracking_timeout_ms')),
        },
    )

    return sl.launch_description()


generate_launch_description = sl.launch_description(launch_setup)
