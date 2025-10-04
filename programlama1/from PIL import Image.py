import cv2
import numpy as np

image = cv2.imread(r"C:\Goruntu Islemeye Giris\colored-vintage-photos-russia-13.jpg")

red_channel = image[:,:,2] 
green_channel = image[:,:,1]  
blue_channel = image[:,:,0]  

cv2.imwrite('kirmizi.jpg', red_channel)
cv2.imwrite('yesil.jpg', green_channel)
cv2.imwrite('mavi.jpg', blue_channel)

blue_channel, green_channel, red_channel = cv2.split(image)

aligned_blue_channel = cv2.equalizeHist(blue_channel)

aligned_image = cv2.merge((aligned_blue_channel, green_channel, red_channel))

cv2.imwrite('aligned_image.jpg', aligned_image)
