from ultralytics import YOLO

model = YOLO("runs/detect/train3/weights/best.pt")

results = model("data/images/val/IMG_2509.jpg")

for result in results:
    result.show()
