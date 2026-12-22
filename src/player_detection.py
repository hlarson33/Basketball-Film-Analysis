import cv2
from ultralytics import YOLO

# Loads lightweight pretrained neural networks
model = YOLO("yolo11n.pt")

# Load video file
video_path = "data/raw/shooting_drill.mp4"
video = cv2.VideoCapture(video_path)

# If video is not opened, raise an error
if not video.isOpened():
    raise FileNotFoundError("Could not open video")

success, frame = video.read()

# If success is True, the frame is read and the model performs inference on the frame
if success:
    results = model(frame, imgsz=1280, conf=0.25, classes=[0, 32], verbose=False)

    # YOLO class 32 is "sports ball", which we treat as the basketball here.
    for box in results[0].boxes:
        class_id = int(box.cls.item())
        if class_id != 32:
            continue

        confidence = float(box.conf.item())
        coordinates: list[float] = box.xyxy[0].tolist()
        x1, y1, x2, y2 = coordinates
        width = x2 - x1
        height = y2 - y1

        # The center is halfway between the top-left and bottom-right corners.
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        print("Class:", model.names[class_id])
        print("Confidence:", round(confidence, 3))
        print(f"Coordinates (px): x1={x1:.2f}, y1={y1:.2f}, x2={x2:.2f}, y2={y2:.2f}")
        print(f"Width: {width:.2f} px, Height: {height:.2f} px")
        print(f"Center (px): x={center_x:.2f}, y={center_y:.2f}")
        print("-------------------")

    # Receives the annotated frame with bounding boxes and labels drawn on it
    annotated_frame = results[0].plot()

    # Displays the image with the bounding boxes and labels drawn on it
    cv2.imshow("YOLO Detection", annotated_frame)
    cv2.waitKey(0)

# Releases the video capture object and closes all OpenCV windows
video.release()
cv2.destroyAllWindows()
