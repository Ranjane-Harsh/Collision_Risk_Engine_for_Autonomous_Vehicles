from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Any
import cv2
import numpy as np

@dataclass
class FramePacket:
    #defining variable type for each camera frame packet
    frame_idx: int
    timestamp_ms: float
    image_bgr: np.ndarray #resized bgr image for forward pass
    image_raw_shape: Tuple[int, int] #Orginal height and width of each image
    K: np.ndarray #intrinsic matrix for camera (3,3)
    inv_K: np.ndarray #inverse intrinsic matrix (3,3)
    ego_pose: Optional[Dict[str, Any]] = None
    sample_token: str = ""

class NuScenesLoader:
    #Loader for NuScences camera data

    def __init__(
            self, 
            data_root: str = "data/nuscenes",
            version: str = "v1.0-mini",
            channel: str = "CAM_FRONT",
            resize_dim: Tuple[int, int] = (800, 450),
            fallback_intrinsics: Optional[Dict[str, float]] = None
    ):
        root = Path(data_root)
        if not root.is_absolute():
            cwd_root = (Path.cwd() / root).resolve()
            project_root = Path(__file__).resolve().parents[2] / root
            if (cwd_root / version).exists():
                root = cwd_root
            elif (project_root / version).exists():
                root = project_root.resolve()
            else:
                root = cwd_root
        self.data_root = root
        self.version = version
        self.channel = channel
        self.target_w, self.target_h = resize_dim
        self.nusc = None
        self.is_dev_available = False
        self.backend_error: Optional[str] = None

        self.default_intrinsics = fallback_intrinsics or {
            "fx": 1266.4, "fy": 1266.4,
            "cx": 816.2, "cy": 491.5,
            "orig_w": 1600, "orig_h": 900
        }

        self._init_backend()

    def _init_backend(self) -> None:
        #fallback to devkit loader

        try:
            from nuscenes.nuscenes import NuScenes
            if self.data_root.exists() and (self.data_root / self.version).exists():
                self.nusc = NuScenes(version=self.version, dataroot=str(self.data_root), verbose=False)
                self.is_dev_available = True
        except ImportError as exc:
            self.is_dev_available = False
            self.backend_error = f"nuscenes-devkit is not installed or could not be imported: {exc}"
        except Exception as exc:
            self.is_dev_available = False
            self.backend_error = f"nuScenes devkit failed to load '{self.data_root}': {exc}"

    def scale_intrinsics(self, K_original: np.ndarray, orig_w: int, orig_h: int) -> Tuple[np.ndarray, np.ndarray]:
        #Scaling the intrinsic matrix K for when the image is resize

        scale_x = self.target_w / float(orig_w)
        scale_y = self.target_h / float(orig_h)

        K_scaled = K_original.copy().astype(np.float32)
        K_scaled[0,0] *= scale_x #fx
        K_scaled[0,2] *= scale_x #cx
        K_scaled[1,1] *= scale_y #fy
        K_scaled[1,2] *= scale_y #cy

        inv_k = np.linalg.inv(K_scaled.astype(np.float64)).astype(np.float32)

        return K_scaled, inv_k

    def stream_scene(self, scene_idx: int = 0, max_frames: Optional[int] = None) -> Iterator[FramePacket]:
        #Streams frames and calibarated camera matrices for each NuScence.

        if not self.is_dev_available:
            detail = self.backend_error or (
                f"dataset or devkit metadata was not found at '{self.data_root}' "
                f"(expected '{self.data_root / self.version}')"
            )
            raise RuntimeError(
                f"{detail}. Ensure nuScenes {self.version} is downloaded, or pass a raw image/video "
                "source to --source instead of 'nuscenes'."
            )

        scenes = self.nusc.scene
        if scene_idx  >= len(scenes):
            raise IndexError(f"Scene index {scene_idx} out of range (total: {len(scenes)})")

        target_scene = scenes[scene_idx]
        first_sample_token = target_scene["first_sample_token"]
        curr_sample = self.nusc.get("sample", first_sample_token)

        frame_idx = 0
        while curr_sample:
            if max_frames and frame_idx >= max_frames:
                break

            cam_data = self.nusc.get("sample_data", curr_sample["data"][self.channel])
            img_path = self.data_root / cam_data["filename"]

            calib = self.nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])
            K_orig = np.array(calib["camera_intrinsic"], dtype=np.float32)

            ego_pose = self.nusc.get("ego_pose", cam_data["ego_pose_token"])

            img_raw = cv2.imread(str(img_path))
            if img_raw is not None:
                orig_h, orig_w = img_raw.shape[:2]
                img_resized = cv2.resize(img_raw, (self.target_w, self.target_h), interpolation=cv2.INTER_LINEAR) #scaled image size using cv2
                K_scaled, inv_K = self.scale_intrinsics(K_orig, orig_w, orig_h) #scaled camera intrinsics using cv2

                yield FramePacket(
                    frame_idx=frame_idx,
                    timestamp_ms=float(cam_data["timestamp"] / 1000.0),
                    image_bgr=img_resized,
                    image_raw_shape=(orig_h, orig_w),
                    K=K_scaled,
                    inv_K=inv_K,
                    ego_pose=ego_pose,
                    sample_token=curr_sample["token"]
                )
                frame_idx += 1

            if not curr_sample["next"]:
                break
            curr_sample = self.nusc.get("sample", curr_sample["next"])

    def stream_folder(self, folder_path: str, max_frames: Optional[int] = None) -> Iterator[FramePacket]:
        p = Path(folder_path)
        img_files = sorted(list(p.glob("*.jpg")) + list(p.glob("*.png")) + list(p.glob("*.jpeg")))

        if not img_files:
            raise FileNotFoundError(f"No Image files found in {folder_path}")

        K_orig = np.array([
            [self.default_intrinsics["fx"], 0.0, self.default_intrinsics["cx"]],
            [0.0, self.default_intrinsics["fy"], self.default_intrinsics["cy"]],
            [0.0, 0.0, 1.0]
        ], dtype = np.float32)

        total = min(len(img_files), max_frames) if max_frames else len(img_files)

        for idx in range(total):
            img_raw = cv2.imread(str(img_files[idx]))

            if img_raw is None:
                continue

            orig_h, orig_w = img_raw.shape[:2]
            img_resized = cv2.resize(img_raw, (self.target_w, self.target_h), interpolation=cv2.INTER_LINEAR)
            K_scaled, inv_K = self.scale_intrinsics(K_orig, orig_w, orig_h)

            yield FramePacket(
                frame_idx=idx,
                timestamp_ms=float(idx * 100.0),  # 10 FPS assumption
                image_bgr=img_resized,
                image_raw_shape=(orig_h, orig_w),
                K=K_scaled,
                inv_K=inv_K,
                ego_pose=None,
                sample_token=f"folder_frame_{idx}"
            )





    