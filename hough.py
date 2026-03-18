import cv2
import numpy as np
import itertools

# -----------------------
# Load image
# -----------------------
img = cv2.imread("data/images/train/IMG_2491.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# -----------------------
# 1. Adaptive threshold
# -----------------------
th = cv2.adaptiveThreshold(
    gray,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    31,   # block size
    5     # C
)

# Ensure white = 255, black = 0
binary = th.copy()

# -----------------------
# 2. Morphological cleanup
# -----------------------
kernel = np.ones((3,3), np.uint8)
binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

# -----------------------
# 3. Extract black/white boundary
# -----------------------
white = (binary == 255).astype(np.uint8)
black = (binary == 0).astype(np.uint8)

# Dilate both
white_d = cv2.dilate(white, kernel)
black_d = cv2.dilate(black, kernel)

# Boundary = touching pixels
boundary = np.logical_and(white_d, black_d).astype(np.uint8) * 255

# -----------------------
# 4. Hough line detection
# -----------------------
lines = cv2.HoughLinesP(
    boundary,
    rho=1,
    theta=np.pi / 180,
    threshold=120,
    minLineLength=80,
    maxLineGap=10
)

line_img = img.copy()
valid_lines = []

if lines is not None:
    for l in lines:
        x1,y1,x2,y2 = l[0]
        length = np.hypot(x2-x1, y2-y1)
        if length > 100:
            valid_lines.append((x1,y1,x2,y2))
            cv2.line(line_img, (x1,y1), (x2,y2), (0,255,0), 2)

# -----------------------
# Display
# -----------------------
cv2.imshow("binary", binary)
cv2.imshow("boundary", boundary)
cv2.imshow("lines", line_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
