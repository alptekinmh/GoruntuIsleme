import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Resmin okundugu kisim 
image_path = "C:\Goruntu Islemeye Giris\programlama2\mono.png" 

image = Image.open(image_path)

# Resmin kaydedildigi kisim 
save_path = "path/to/save/your/image/mono_copy.png"  # Kaydedilecek dosya yolu ve adı
image.save(save_path)

# plot ile gosterdim
plt.imshow(image)
plt.axis('off')  # Eksenleri kapat
plt.title('Original Image')
plt.show()

# NumPy dizisi
image_np = np.array(image)

# R, G, B kanallari
red_channel = image_np[:,:,0]
green_channel = image_np[:,:,1]
blue_channel = image_np[:,:,2]

#ayrı ayrı cizdirdim
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(red_channel, cmap='Reds')
plt.title('Red Channel')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(green_channel, cmap='Greens')
plt.title('Green Channel')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(blue_channel, cmap='Blues')
plt.title('Blue Channel')
plt.axis('off')

plt.show()

# Aritmetik işlemler
# 2 ile carptim 
multiplied_image = image_np * 2
multiplied_image = np.clip(multiplied_image, 0, 255).astype(np.uint8)  # 0-255 arasına sığdır
multiplied_image = Image.fromarray(multiplied_image)

# carpilmis hali plotla gosterdim
plt.imshow(multiplied_image)
plt.axis('off')
plt.title('Multiplied Image')
plt.show()

# gistogrami olusturdum
histogram = {}
for i in range(3):  # R, G, B için histogramları hesapla
    histogram[i] = np.histogram(image_np[:,:,i], bins=256, range=(0, 256))[0]

# Histogramla
