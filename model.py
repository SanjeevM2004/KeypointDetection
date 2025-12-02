
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import Conv2D, LeakyReLU, GlobalAveragePooling2D, Dropout, Dense
from tensorflow.keras.models import Sequential
import config

def build_resnet50_model(input_shape=(96, 96, 1), num_classes=30):
    """
    Build a ResNet50 based model for keypoint detection.
    """
    model = Sequential()
    
    # ResNet50 expects 3 channels, so we add a Conv2D layer to convert 1 channel to 3
    pretrained_model = ResNet50(input_shape=(96, 96, 3), include_top=False, weights='imagenet')
    pretrained_model.trainable = True
    
    model.add(Conv2D(3, (1, 1), padding='same', input_shape=input_shape))
    model.add(LeakyReLU(alpha=0.1))
    model.add(pretrained_model)
    model.add(GlobalAveragePooling2D())
    model.add(Dropout(0.1))
    model.add(Dense(num_classes))
    
    return model
