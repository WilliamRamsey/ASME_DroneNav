import os
import shutil

for i in range(2509, 2541):
    imagePath = f"data/IMG_{i}.jpg"
    annotationPath = f"data/labels/train/IMG_{i}.txt"


    # Move file to train (annotations already in train)
    try:
        if i % 5 != 0:
            imageDestination = f"data/images/train/IMG_{i}.jpg"
            shutil.move(imagePath, imageDestination)
        
        # move file to val
        else:
            imageDestination = f"data/images/val/IMG_{i}.jpg"
            shutil.move(imagePath, imageDestination)
            annotationDestination = f"data/labels/val/IMG_{i}.txt"
            shutil.move(annotationPath, annotationDestination)
    except:
        pass


