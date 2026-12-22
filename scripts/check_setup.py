"""Local smoke test. No model downloads or workout footage required."""
import sqlite3
import sys

import cv2
import numpy as np
import torch
import torchvision
import ultralytics


def main() -> None:
    print("Python", sys.version.split()[0], sys.executable)
    print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda)
    print("Torchvision", torchvision.__version__, "Ultralytics", ultralytics.__version__)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.circle(frame, (320, 180), 12, (0, 128, 255), -1)
    ok, encoded = cv2.imencode(".png", frame)
    if not ok or not np.array_equal(cv2.imdecode(encoded, 1), frame):
        raise RuntimeError("OpenCV image round trip failed")
    print("OpenCV", cv2.__version__, "image test passed")
    with sqlite3.connect(":memory:") as db:
        result = db.execute("SELECT SUM(made) FROM (SELECT 1 made UNION ALL SELECT 0)")
        if result.fetchone() != (1,):
            raise RuntimeError("SQLite test failed")
    db.close()
    print("SQLite test passed")
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot use CUDA. Check the driver and torch build.")
    boxes = torch.tensor([[0, 0, 10, 10], [0, 0, 10, 10]], device="cuda", dtype=torch.float32)
    scores = torch.tensor([0.9, 0.6], device="cuda")
    if torchvision.ops.nms(boxes, scores, 0.5).tolist() != [0]:
        raise RuntimeError("GPU box filtering failed")
    print("GPU test passed", torch.cuda.get_device_name(0))


if __name__ == "__main__":
    main()
