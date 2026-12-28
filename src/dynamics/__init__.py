"""
3D Temporal Dynamics & Kinematics module for DriveGuard 3D.
Maintains rolling 3D trajectory histories and computes closing/lateral velocities.
"""
from .tracker_3d import Tracker3D, TrackedKinematics

__all__ = ["Tracker3D", "TrackedKinematics"]
