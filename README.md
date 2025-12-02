
# Facial Keypoint Detection

This project implements a facial keypoint detection system using a ResNet50-based Convolutional Neural Network (CNN). The goal is to predict the coordinates of 15 facial keypoints (30 values: x and y for each) on facial images.

## Dataset

The dataset consists of facial images and their corresponding keypoint coordinates.
- **Training Data**: Contains images and 30 keypoint coordinates.
- **Test Data**: Contains images for which keypoints need to be predicted.

## Project Structure

- `config.py`: Configuration parameters (paths, hyperparameters).
- `dataset.py`: Functions for loading and preprocessing data.
- `augmentation.py`: Data augmentation techniques (rotation).
- `model.py`: Definition of the ResNet50-based model.
- `train.py`: Script to train the model.
- `predict.py`: Script to generate predictions on test data.
- `utils.py`: Utility functions for visualization.

## Setup

1.  Ensure you have the required libraries installed:
    ```bash
    pip install numpy pandas matplotlib opencv-python tensorflow
    ```
2.  Place the data files (`training.csv`, `test.csv`) in the `d:/Data/Keypointdetection/` directory.

## Usage

### Training

To train the model, run:

```bash
python train.py
```

This will:
1.  Load the training data.
2.  Apply data augmentation (rotation).
3.  Train the ResNet50 model.
4.  Save the trained model to `model.h5`.

### Prediction

To generate predictions on the test set, run:

```bash
python predict.py
```

This will load the trained model and save the predictions to `submission.csv`.

## Results Visualization

### Keypoints on Training Data
Here is an example of facial keypoints plotted on training images:

![Keypoints](keypoints.png)

### Augmented Data
Data augmentation (rotation) helps the model generalize better:

![Augmented Keypoints](augmented_keypoints.png)

### Predictions
Here are the predicted keypoints on the test images:

![Predicted Keypoints](pred_keypoints.png)
