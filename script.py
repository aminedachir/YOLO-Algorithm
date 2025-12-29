from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

# IP Webcam URL
stream_url = "http://100.90.96.152:8080/video"
cap = cv2.VideoCapture(stream_url)

if not cap.isOpened():
    print("Failed to open camera stream.")
    exit()

frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# save the vedio
fourcc = cv2.VideoWriter_fourcc(*'XVID') 
out = cv2.VideoWriter('yolo_output2.avi', fourcc, 20.0, (frame_width, frame_height))

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame. Check stream URL.")
        break

    results = model(frame)
    annotated = results[0].plot()

    out.write(annotated)

    cv2.imshow("YOLO Phone Camera", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()


