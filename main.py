import cv2
from ultralytics import YOLO

MODEL_PATH = "yolo11n.pt"
VIDEO_SOURCE = "/dev/video0"
CONFIDENCE = 0.5


def main():
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"Error: Cannot open video source {VIDEO_SOURCE}")
        return

    print("Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame.")
            break

        results = model(frame, conf=CONFIDENCE, verbose=False)
        annotated = results[0].plot()

        cv2.imshow("YOLOv11 Live Detection", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
