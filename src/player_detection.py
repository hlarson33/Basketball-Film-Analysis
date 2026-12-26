"""Annotate up to 1200 game frames. Press Q to finish early."""
import math
from pathlib import Path

import cv2
from ultralytics import YOLO


def main() -> None:
    # Load the trained detector once so we can reuse it for every frame.
    model = YOLO("yolo11n.pt")

    # The reader gets images (frames) from the original video.
    # The writer will combine the marked-up frames into a new video.
    video = cv2.VideoCapture("data/raw/game_edited.mp4")
    writer = cv2.VideoWriter()

    # Count all frames and those with at least one ball that passes our filter.
    frame_count = 0
    ball_detected_frames = 0

    try:
        if not video.isOpened():
            raise FileNotFoundError("Could not open game_edited.mp4")

        # FPS tells us how many frames play each second. OpenCV gives us
        # decimal numbers, so convert the pixel dimensions to whole numbers.
        fps = video.get(cv2.CAP_PROP_FPS)
        width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Video: {width} x {height} at {fps:g} FPS")

        # Create the outputs folder if it doesn't already exist.
        output_path = Path("outputs/game_nearest_neighbor.mp4")
        output_path.parent.mkdir(exist_ok=True)

        # A codec tells OpenCV how to compress the frames for the MP4 file.
        # Keep the original playback speed and picture size.
        codec = cv2.VideoWriter_fourcc(*"mp4v")
        if not writer.open(str(output_path), codec, fps, (width, height)):
            raise OSError(f"Could not open video writer for {output_path}")

        # Keep the last selected center even when a frame has no candidates.
        previous_ball: tuple[int, int] | None = None
        while frame_count < 1200:
            # Read one frame at a time. Stop if the video ends or a read fails.
            success, frame = video.read()
            if not success:
                break

            frame_count += 1

            # Detect people (0) and sports balls (32) in this frame.
            results = model(
                frame,
                imgsz=1280,
                conf=0.10,
                classes=[0, 32],
                verbose=False,
            )

            # Keep YOLO's boxes visible while we collect candidates.
            annotated_frame = results[0].plot()

            # Start fresh each frame. A ball seen earlier might be gone now.
            ball_candidates: list[tuple[int, int, float]] = []
            for box in results[0].boxes:
                # YOLO class 32 is "sports ball", treated as a basketball here.
                if int(box.cls.item()) != 32:
                    continue

                # The box runs from the top-left corner (x1, y1) to the
                # bottom-right corner (x2, y2). These distances are in pixels.
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                box_width = x2 - x1
                box_height = y2 - y1

                # Skip invalid boxes before dividing by their height.
                if box_height <= 0:
                    continue

                # A round ball should fit in a roughly square box (ratio 1).
                # Skip boxes that are too narrow or too wide.
                aspect_ratio = box_width / box_height
                if not 0.6 <= aspect_ratio <= 1.5:
                    continue

                # Move halfway right and halfway down from the top-left corner.
                center_x = round(x1 + box_width / 2)
                center_y = round(y1 + box_height / 2)
                confidence = float(box.conf.item())
                ball_candidates.append((center_x, center_y, confidence))

            best_ball = None
            if ball_candidates:
                if previous_ball is None:
                    best_ball = max(ball_candidates, key=lambda ball: ball[2])
                else:
                    # Compare straight-line distances in pixels from the last center.
                    prev_x, prev_y = previous_ball
                    best_ball = min(
                        ball_candidates,
                        key=lambda ball: math.hypot(ball[0] - prev_x, ball[1] - prev_y),
                    )

            if best_ball is not None:
                center_x, center_y, confidence = best_ball
                previous_ball = (center_x, center_y)
                cv2.circle(annotated_frame, previous_ball, 5, (0, 0, 255), -1)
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
    # often a ball passed our filter. We'd need manual labels to check accuracy.
    if frame_count:
        coverage = ball_detected_frames / frame_count * 100
        print(f"Detection coverage: {coverage:.2f}%")
    else:
        print("Detection coverage: N/A (no frames processed)")


# Start processing only when we run this file directly.
if __name__ == "__main__":
    main()
