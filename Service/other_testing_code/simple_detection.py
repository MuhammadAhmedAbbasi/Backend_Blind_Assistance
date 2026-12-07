import cv2
import time
from ultralytics import YOLO

# ==========================
# 1. Paths
# ==========================
video_path = r"D:\backend_algorithm_blind_person_guidance\tianshui_video.mp4"

model_path = r"D:\backend_algorithm_blind_person_guidance\Models\detection_models\yolo11x.pt"

output_path = r"D:\backend_algorithm_blind_person_guidance\tianshui_detected_output.mp4"

# ==========================
# 2. Detection Classes
# ==========================
CLASS_NAMES = {
    0: "Person",
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}

# All bounding boxes BLUE (BGR format)
BOX_COLOR = (0, 255, 0)
BOX_THICKNESS = 2

# ==========================
# 3. Load YOLO Model
# ==========================
model = YOLO(model_path)

# ==========================
# 4. Open Video
# ==========================
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video!")
    exit()

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30.0

print(f"Video Resolution: {width}x{height}")
print(f"Video FPS: {fps}")

# ==========================
# 5. Video Writer
# ==========================
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    output_path,
    fourcc,
    fps,
    (width, height)
)

if not out.isOpened():
    print("Error: Could not create output video!")
    cap.release()
    exit()

# ==========================
# 6. Process Frames
# ==========================
frame_count = 0

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("\nVideo processing completed!")
            break

        start_time = time.time()

        # Detect selected objects
        results = model.predict(
            source=frame,
            classes=list(CLASS_NAMES.keys()),
            conf=0.4,
            verbose=False
        )

        object_count = 0

        for result in results:
            for box in result.boxes:

                # Get bounding box coordinates
                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                object_count += 1

                # Draw ONLY blue bounding box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    BOX_COLOR,
                    BOX_THICKNESS
                )

        # Calculate processing FPS (terminal only)
        elapsed_time = time.time() - start_time
        processing_fps = (
            1 / elapsed_time if elapsed_time > 0 else 0
        )

        # Save frame with blue boxes only
        out.write(frame)

        # Display frame
        cv2.imshow(
            "YOLO11 Blue Bounding Boxes",
            frame
        )

        frame_count += 1

        # Print statistics in terminal only
        print(
            f"Frame: {frame_count} | "
            f"Objects: {object_count} | "
            f"FPS: {processing_fps:.1f}",
            end="\r",
            flush=True
        )

        # Press Q to stop
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("\nStopped by user.")
            break

finally:
    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"\nTotal Frames Processed: {frame_count}")
    print(f"Output Video Saved At:\n{output_path}")