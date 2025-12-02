
import os

# Data Paths
BASE_DIR = 'd:/Data/Keypointdetection'
TRAIN_PATH = os.path.join(BASE_DIR, 'training.csv')
TEST_PATH = os.path.join(BASE_DIR, 'test.csv')
SUBMISSION_PATH = os.path.join(BASE_DIR, 'submission.csv')

# Image Parameters
IMG_SIZE = 96
CHANNELS = 1

# Training Hyperparameters
BATCH_SIZE = 256
EPOCHS = 50
VAL_SPLIT = 0.2
LEARNING_RATE = 0.001 # Default for Adam
