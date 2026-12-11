import os
import numpy as np
import torch
from ultralytics import YOLO

COCO_KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

class PoseModel:
    CONFIDENCE_THRESHOLD = 0.5
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
    _model = None

    def __init__(self, model="yolo26n-pose.pt"):
        PoseModel._model = YOLO(os.path.join(os.path.dirname(os.path.abspath(__file__)), model))
        print(f"PoseModel running on: {'GPU' if PoseModel.DEVICE == 0 else 'CPU'}")
        # The first inference is slow (CUDA setup), so do it now instead of on the first real frame.
        PoseModel.estimate_joints(np.zeros((480, 640, 3), dtype=np.uint8))

    @staticmethod
    def estimate_joints(image):
        return PoseModel.estimate_joints_batch([image])[0]

    @staticmethod
    def estimate_joints_batch(images):
        # One YOLO call for all cameras: on the T1000 a batch of 3 costs about twice a single image.
        # Stay in fp32. With quantize=16 (fp16) a batch of 2+ images returns no detections at all
        # (ultralytics 8.4.160, yolo26n-pose) -- and fp16 was slower here anyway, 28.8 vs 15.5 ms.
        results = PoseModel._model(
            images,
            verbose=False,
            device=PoseModel.DEVICE,
        )
        return [PoseModel.to_joints(result) for result in results]

    @staticmethod
    def to_joints(result):
        keypoints = result.keypoints
        if keypoints is None or len(keypoints.xy) == 0:
            return {}
        xy = keypoints.xy[0].tolist()
        confidence = keypoints.conf[0].tolist()

        joints = {}
        for name, (x, y), conf in zip(COCO_KEYPOINT_NAMES, xy, confidence):
            if conf < PoseModel.CONFIDENCE_THRESHOLD:
                continue
            joints[name] = (x, y, conf)
        return joints
