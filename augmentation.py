
import cv2
import numpy as np
from math import sin, cos, pi
import config

def aug_rotation(X, Y):
    """
    Augment data by rotating images and adjusting keypoints.
    """
    rotation_angles = [10, 20, 30]
    
    rotated_images = []
    rotated_keypoints = []
    
    for angle in rotation_angles:
        for angle in [angle, -angle]:
            rot = cv2.getRotationMatrix2D((48, 48), angle, 1.)
            angle_rad = -angle * pi / 180.
            
            for image in X:
                rotated_image = cv2.warpAffine(image, rot, (96, 96), flags=cv2.INTER_CUBIC)
                rotated_images.append(rotated_image)
            
            for keypoint in Y:
                rotated_keypoint = keypoint - 48.
                
                # Create a copy to avoid modifying the original array if it's reused
                new_keypoint = np.copy(rotated_keypoint)
                
                for idx in range(0, len(new_keypoint), 2):
                    new_keypoint[idx] = rotated_keypoint[idx] * cos(angle_rad) - rotated_keypoint[idx+1] * sin(angle_rad)
                    new_keypoint[idx+1] = rotated_keypoint[idx] * sin(angle_rad) + rotated_keypoint[idx+1] * cos(angle_rad)
                
                new_keypoint += 48.   
                rotated_keypoints.append(new_keypoint)
            
    return np.reshape(rotated_images, (-1, 96, 96, 1)), np.array(rotated_keypoints)
