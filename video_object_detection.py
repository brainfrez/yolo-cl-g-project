import cv2
from cap_from_youtube import cap_from_youtube
from yolov8 import YOLOv8

# Initialize video
videoUrl = 'https://www.youtube.com/watch?v=CftLBPI1Ga4'

# Try to capture the video with a fallback for resolution
try:
    cap = cap_from_youtube(videoUrl, resolution='480p')
except ValueError:
    print("Resolution 480p not available, trying 360p...")
    cap = cap_from_youtube(videoUrl, resolution='360p')

start_time = 5  # skip first {start_time} seconds
cap.set(cv2.CAP_PROP_POS_FRAMES, start_time * cap.get(cv2.CAP_PROP_FPS))

# Initialize YOLOv8 model
model_path = "C:\\Users\\Lenovo\\yolov8m.onnx"
yolov8_detector = YOLOv8(model_path, conf_thres=0.5, iou_thres=0.5)

cv2.namedWindow("Detected Objects", cv2.WINDOW_NORMAL)
while cap.isOpened():
    # Press key q to stop
    if cv2.waitKey(1) == ord('q'):
        break

    try:
        # Read frame from the video
        ret, frame = cap.read()
        if not ret:
            break
    except Exception as e:
        print(e)
        continue

    # Update object localizer
    boxes, scores, class_ids = yolov8_detector(frame)

    combined_img = yolov8_detector.draw_detections(frame)
    cv2.imshow("Detected Objects", combined_img)

# Release the video capture object
cap.release()
cv2.destroyAllWindows()