import cv2
import matplotlib.pyplot as plt
import  numpy as np
image=cv2.imread("C:\\Users\\PC\\Desktop\\dsa\\crop_images\\Potato___healthy\\image (95).jpg")

gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
gray = np.float32(gray)
orb = cv2.ORB_create()
keypoints, descriptors = orb.detectAndCompute(gray, None)

img_with_kp = cv2.drawKeypoints(image, keypoints, None, color=(0,255,0), flags=0)

plt.imshow(cv2.cvtColor(img_with_kp, cv2.COLOR_BGR2RGB))
plt.title("ORB Keypoints")
plt.axis("off")
plt.show()