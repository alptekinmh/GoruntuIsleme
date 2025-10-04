import cv2

# Birinci görüntü
image1_path = "C:/Goruntu Islemeye Giris/programlama5/face1.png"
image1 = cv2.imread(image1_path)
gray_image1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)

# İkinci görüntü
image2_path = "C:/Goruntu Islemeye Giris/programlama5/face2.jpg"
image2 = cv2.imread(image2_path)
gray_image2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

# SIFT algoritması
sift = cv2.SIFT_create()

# Keypoint'leri ve descriptor'ları bulma
keypoints1, descriptors1 = sift.detectAndCompute(gray_image1, None)
keypoints2, descriptors2 = sift.detectAndCompute(gray_image2, None)

# Brute Force matcher
bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)

# Keypoint'leri eşleştirme
matches = bf.match(descriptors1, descriptors2)

# Eşleşen keypoint'leri küçükten büyüğe doğru sıralama
matches = sorted(matches, key=lambda x: x.distance)

# İlk 10 eşleşmeyi çizme
matching_result = cv2.drawMatches(image1, keypoints1, image2, keypoints2, matches[:10], None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

# Eşleşme sonucunu gösterme
cv2.imshow("Matching Result", matching_result)
cv2.waitKey(0)
cv2.destroyAllWindows()
