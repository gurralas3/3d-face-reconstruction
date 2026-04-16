"""
3D face reconstruction utilities using facial landmark detection
and UV texture fitting to generate a mesh approximation.
"""
import numpy as np
from typing import Optional, Tuple, List

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except ImportError:
    MP_AVAILABLE = False


class FaceMesh:
    """
    Extracts 468 3D facial landmarks using MediaPipe Face Mesh.
    Used as the basis for UV texture fitting and mesh generation.
    """

    def __init__(self):
        if not MP_AVAILABLE:
            raise RuntimeError("mediapipe not installed. Run: pip install mediapipe")
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
        )

    def extract_landmarks(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract 468 3D landmarks from a face image.

        Args:
            image: BGR numpy array.

        Returns:
            Array of shape (468, 3) with (x, y, z) normalized coords, or None.
        """
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return None
        lm = results.multi_face_landmarks[0]
        return np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)

    def close(self):
        self.face_mesh.close()


def landmarks_to_3d_points(
    landmarks: np.ndarray,
    img_w: int,
    img_h: int,
    depth_scale: float = 50.0,
) -> np.ndarray:
    """
    Convert normalized MediaPipe landmarks to pixel-space 3D coordinates.

    Args:
        landmarks: (N, 3) normalized coords from MediaPipe.
        img_w, img_h: Image dimensions.
        depth_scale: Scale factor for the z dimension.

    Returns:
        (N, 3) array in pixel coordinates.
    """
    pts = landmarks.copy()
    pts[:, 0] *= img_w
    pts[:, 1] *= img_h
    pts[:, 2] *= depth_scale
    return pts


def fit_uv_texture(
    image: np.ndarray,
    landmarks: np.ndarray,
    output_size: Tuple[int, int] = (256, 256),
) -> np.ndarray:
    """
    Simple UV texture fitting: warp face region into a canonical UV map.

    Args:
        image: Source BGR image.
        landmarks: (468, 3) normalized landmarks.
        output_size: Size of the output UV texture map.

    Returns:
        Texture map as a BGR numpy array.
    """
    h, w = image.shape[:2]
    pts_2d = landmarks[:, :2].copy()
    pts_2d[:, 0] *= w
    pts_2d[:, 1] *= h

    # Use the bounding box of landmarks as the face region
    x_min, y_min = pts_2d.min(axis=0).astype(int)
    x_max, y_max = pts_2d.max(axis=0).astype(int)
    x_min, y_min = max(0, x_min), max(0, y_min)
    x_max, y_max = min(w, x_max), min(h, y_max)

    face_crop = image[y_min:y_max, x_min:x_max]
    if face_crop.size == 0:
        return np.zeros((*output_size, 3), dtype=np.uint8)

    texture = cv2.resize(face_crop, output_size)
    return texture


def generate_depth_map(landmarks: np.ndarray, img_size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """
    Generate a rough depth map from 3D landmarks using interpolation.

    Args:
        landmarks: (468, 3) normalized landmarks.
        img_size: Output depth map size (H, W).

    Returns:
        Grayscale depth map as a float32 array.
    """
    h, w = img_size
    depth_map = np.zeros((h, w), dtype=np.float32)

    pts_x = (landmarks[:, 0] * w).astype(int).clip(0, w - 1)
    pts_y = (landmarks[:, 1] * h).astype(int).clip(0, h - 1)
    z_vals = landmarks[:, 2]

    # Normalize z to [0, 1]
    z_min, z_max = z_vals.min(), z_vals.max()
    if z_max > z_min:
        z_norm = (z_vals - z_min) / (z_max - z_min)
    else:
        z_norm = np.zeros_like(z_vals)

    for x, y, z in zip(pts_x, pts_y, z_norm):
        depth_map[y, x] = z

    # Smooth the sparse depth map
    depth_map = cv2.GaussianBlur(depth_map, (15, 15), 0)
    return depth_map
