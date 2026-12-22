"""Print video metadata and preview up to 300 frames of a shooting drill.

Run from the project root so the relative video path resolves correctly.
Press q in the preview window to stop early.
"""

import cv2

video_path = "data/raw/shooting_drill.mp4"

video = cv2.VideoCapture(video_path)

if not video.isOpened():
    raise FileNotFoundError("Could not open video")

# OpenCV returns floats even for whole-pixel dimensions and frame counts.
fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

# Estimate the full clip's duration in seconds using its reported frames per second.
video_duration = total_frames / fps

print("Width:", width)
print("Height:", height)
print("FPS:", fps)
print("Total frames:", total_frames)
print("Video duration:", video_duration, "seconds")

frame_count = 0

while frame_count < 300:
    success, frame = video.read()

    # A failed read can mean the clip ended or OpenCV couldn't decode a frame.
    if not success:
        break

    frame_count += 1

    cv2.imshow("Basketball Film", frame)

    # Wait about one frame interval in milliseconds so the window can refresh.
    # The mask keeps the lowest 8 bits of the key code for comparison with q.
    if cv2.waitKey(round(1000 / fps)) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()

print("Frames processed:", frame_count)
