import cv2
import numpy as np

mask = cv2.imread("dataset/train/train/masks/cc0000012.png")
mask = cv2.cvtColor(mask, cv2.COLOR_BGR2RGB)

colors = np.unique(mask.reshape(-1, 3), axis=0)
print(colors)
