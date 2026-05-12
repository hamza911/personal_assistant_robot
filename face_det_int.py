import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_FILE = 'detector.tflite'
REAL_FACE_WIDTH = 14.0
KNOWN_DISTANCE = 60.0
KNOWN_PXL_WIDTH = 180.0
FOCAL_LENGTH = (KNOWN_PXL_WIDTH * KNOWN_DISTANCE) / REAL_FACE_WIDTH

base_options = python.BaseOptions(model_asset_path=MODEL_FILE)
options = vision.FaceDetectorOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    min_detection_confidence=0.7,
    min_suppression_threshold=0.5
)

print("Loading detector...")
detector = vision.FaceDetector.create_from_options(options)
print("Detector loaded.")

cap = cv2.VideoCapture(0)
print("Camera opened:", cap.isOpened())

start_time = time.time()

while cap.isOpened():
    success, frame = cap.read()
    print("Frame read success:", success)  # <-- key debug line
    if not success:
        print("Failed to read frame, exiting.")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    current_timestamp_ms = int((time.time() - start_time) * 1000)
    detection_result = detector.detect_for_video(mp_image, current_timestamp_ms)

    face_found = False

    if detection_result.detections:
        for detection in detection_result.detections:
            if len(detection.keypoints) < 6:
                continue
            bbox = detection.bounding_box
            aspect_ratio = bbox.width / bbox.height
            if not (0.6 < aspect_ratio < 1.4):
                continue
            pixel_width = bbox.width
            if pixel_width > 0:
                distance = (REAL_FACE_WIDTH * FOCAL_LENGTH) / pixel_width
                print(f"Distance: {round(distance, 1)} cm")
                face_found = True

    if not face_found:
        print("No face detected")

    time.sleep(0.1)

cap.release()
print("Done.")
