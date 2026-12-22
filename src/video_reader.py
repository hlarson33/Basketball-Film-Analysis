import cv2

video_path = "data/raw/shooting_drill.mp4"

video = cv2.VideoCapture(video_path)

if not video.isOpened():
    raise FileNotFoundError("Could not open video")

fps = video.get(cv2.CAP_PROP_FPS)
width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

video_duration = total_frames / fps

print("Width:", width)
print("Height:", height)
print("FPS:", fps)
print("Total frames:", total_frames)
print("Video duration:", video_duration, "seconds")

frame_count = 0

while frame_count < 300:
    success, frame = video.read()

    if not success:
        break

    frame_count += 1

    cv2.imshow("Basketball Film", frame)

    if cv2.waitKey(round(1000 / fps)) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()

print("Frames processed:", frame_count)