"""Annotate up to 300 shooting drill frames. Press Q to finish early."""

from pathlib import Path

import cv2
from ultralytics import YOLO


def main() -> None:
    # Load the trained detector once so we can reuse it for every frame.
    model = YOLO("yolo11n.pt")

    # The reader gets images (frames) from the original video.
    # The writer will combine the marked-up frames into a new video.
    video = cv2.VideoCapture("data/raw/shooting_drill.mp4")
    writer = cv2.VideoWriter()

    # Count all processed frames and the subset where YOLO found a ball.
    frame_count = 0
    ball_detected_frames = 0

    try:
        if not video.isOpened():
            raise FileNotFoundError("Could not open shooting_drill.mp4")

        # FPS tells us how many frames play each second. OpenCV gives us
        # decimal numbers, so convert the pixel dimensions to whole numbers.
        fps = video.get(cv2.CAP_PROP_FPS)
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Video: {width} x {height} at {fps:g} FPS")

        # Create the outputs folder if it doesn't already exist.
        output_path = Path("outputs/shooting_drill_annotated.mp4")
        output_path.parent.mkdir(exist_ok=True)

        # A codec tells OpenCV how to compress the frames for the MP4 file.
        # Keep the original playback speed and picture size.
        codec = cv2.VideoWriter_fourcc(*"mp4v")
        if not writer.open(str(output_path), codec, fps, (width, height)):
            raise OSError(f"Could not open video writer for {output_path}")

        while frame_count < 300:
            # Read one frame at a time. Stop if the video ends or a read fails.
            success, frame = video.read()
            if not success:
                break

            frame_count += 1

            # Ask YOLO to find people (0) and sports balls (32) in this frame.
            # imgsz sets the target image size for detection. conf filters
            # out predictions with a confidence score below 0.25.
            results = model(frame, imgsz=1280, conf=0.25, classes=[0, 32], verbose=False)

            # We sent one image, so its result is the first one (index 0).
            # plot() draws boxes, labels and confidence scores on a copy.
            annotated_frame = results[0].plot()

            # Start fresh each frame. A ball seen earlier might be gone now.
            ball_detected = False
            for box in results[0].boxes:
                # YOLO class 32 is "sports ball", treated as a basketball here.
                # Skip people here so only balls get red dots.
                if int(box.cls.item()) != 32:
                    continue

                ball_detected = True

                # The box runs from the top-left corner (x1, y1) to the
                # bottom-right corner (x2, y2). These distances are in pixels.
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                box_width = x2 - x1
                box_height = y2 - y1

                # Move halfway right and halfway down from the top-left corner.
                # Round to the nearest pixel so OpenCV can draw the dot.
                center_x = round(x1 + box_width / 2)
                center_y = round(y1 + box_height / 2)

                # OpenCV uses blue, green, red order, so (0, 0, 255) is red.
                # The radius is 5 pixels and -1 fills the circle.
                cv2.circle(annotated_frame, (center_x, center_y), 5, (0, 0, 255), -1)

            # Count once after checking every box, even if we drew several dots.
            if ball_detected:
                ball_detected_frames += 1

            # Draw the frame number near the top left before saving and showing it.
            cv2.putText(
                annotated_frame, f"Frame: {frame_count}", (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA,
            )
            writer.write(annotated_frame)
            cv2.imshow("YOLO Detection", annotated_frame)

            # Give the preview time to refresh and check for a key press.
            # & 0xFF keeps the part of the key code we compare with q or Q.
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                break
    finally:
        # This runs even if we quit early or hit an error. Releasing the
        # writer finishes saving the MP4 so a video player can open it.
        video.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"Frames processed: {frame_count}")
    print(f"Frames with a detected ball: {ball_detected_frames}")
    # Only divide if we processed at least one frame. Coverage tells us how
    # often YOLO reported a ball. We'd need manual labels to check accuracy.
    if frame_count:
        coverage = ball_detected_frames / frame_count * 100
        print(f"Detection coverage: {coverage:.2f}%")
    else:
        print("Detection coverage: N/A (no frames processed)")


# Start processing only when we run this file directly.
if __name__ == "__main__":
    main()
