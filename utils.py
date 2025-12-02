
import matplotlib.pyplot as plt
import numpy as np

def plot_sample(images, keypoints, index=0):
    """
    Plot a single image with keypoints.
    """
    plt.figure(figsize=(4,4))
    plt.imshow(images[index].reshape(96,96), cmap='gray')
    plt.scatter(keypoints[index][0::2], keypoints[index][1::2], c='r', marker='*')
    plt.show()

def plot_grid(images, keypoints, num_images=16):
    """
    Plot a grid of images with keypoints.
    """
    fig = plt.figure(figsize=(8,8))
    for i in range(min(num_images, len(images))):
        ax = fig.add_subplot(4, 4, i+1, xticks=[], yticks=[])
        ax.imshow(images[i].reshape(96,96), cmap='gray')
        ax.plot(keypoints[i][0::2], keypoints[i][1::2], 'r*')
    plt.show()
