import cv2
import numpy as np
import time

def shi_tomasi_corner_detection(image, threshold):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=100, qualityLevel=0.01, minDistance=10)
    corners = np.int0(corners)
    for corner in corners:
        x, y = corner.ravel()
        cv2.circle(image, (x, y), 3, (0, 255, 0), -1)
    return image

def harris_corner_detection(image, alpha):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dst = cv2.cornerHarris(gray, 2, 3, 0.04)
    dst_norm = np.empty(dst.shape, dtype=np.float32)
    cv2.normalize(dst, dst_norm, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    dst_norm_scaled = cv2.convertScaleAbs(dst_norm)
    image[dst_norm_scaled > 150] = [0, 0, 255]
    return image

# Load images
image_paths = ['C:\\Goruntu Islemeye Giris\\programlama4\\chessboard.png', 
               'C:\\Goruntu Islemeye Giris\\programlama4\\cubes.png']

for image_path in image_paths:
    # Load image
    image = cv2.imread(image_path)
    
    # Check if the image is loaded successfully
    if image is None:
        print(f"Error: Unable to load image {image_path}")
        continue
    
    start_time = time.time()
    # Shi-Tomasi Corner Detection
    shi_tomasi_result = shi_tomasi_corner_detection(image.copy(), threshold=100)
    print(f"Shi-Tomasi Corner Detection for {image_path}: {time.time() - start_time} seconds")

    start_time = time.time()
    # Harris Corner Detection
    harris_result = harris_corner_detection(image.copy(), alpha=1/25)
    print(f"Harris Corner Detection for {image_path}: {time.time() - start_time} seconds")

    cv2.imshow(f"Shi-Tomasi Corner Detection - {image_path}", shi_tomasi_result)
    cv2.imshow(f"Harris Corner Detection - {image_path}", harris_result)

cv2.waitKey(0)
cv2.destroyAllWindows()
