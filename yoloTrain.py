from ultralytics import YOLO
import os
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

model = YOLO("yolo26n-seg.pt")

results = model.train(data = "data/data.yaml")
print(results)

