from ultralytics import YOLO
import cv2

model = YOLO("yolo11n-seg.pt")

def fit_to_screen(img, max_w=1280, max_h=720):
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img

def segment_image(image_path):
    result = model(image_path)[0].plot()
    cv2.imwrite("output.jpg", result)
    print("Saved: output.jpg")
    cv2.imshow("Segmentation", fit_to_screen(result))
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def segment_video(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Could not open video")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    out = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        annotated = model(frame, verbose=False, conf=0.5)[0].plot()
        out.write(annotated)
        cv2.imshow("Segmentation", fit_to_screen(annotated))

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("Saved: output.mp4")

def main():
    while True:
        print("\n=== IMAGE SEGMENTATION ===")
        print("1. Segment image")
        print("2. Segment video")
        print("3. Exit")

        choice = input("Choice: ")

        if choice == "1":
            segment_image(input("Image path: "))
        elif choice == "2":
            segment_video(input("Video path: "))
        elif choice == "3":
            print("Exiting")
            break
        else:
            print("Invalid choice")

if __name__ == "__main__":
    main()