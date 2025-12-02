
import pandas as pd
import numpy as np
import config

def load_data(path):
    """
    Load data from CSV file.
    """
    df = pd.read_csv(path)
    return df

def preprocess_data(df, is_train=True):
    """
    Preprocess the dataframe: handle missing values, reshape images, and extract keypoints.
    """
    # Handle missing values for training data
    if is_train:
        # Custom logic from original notebook
        for i in range(len(df)):
            if pd.isna(df['mouth_center_bottom_lip_x'].iloc[i]):
                df['mouth_center_bottom_lip_x'].iloc[i] = df['mouth_center_top_lip_x'].iloc[i]
        
        df.fillna(method='bfill', inplace=True)
        df.reset_index(drop=True, inplace=True)

    # Process images
    imag = []
    for i in range(len(df['Image'])):
        img = df['Image'][i].split(' ')
        img = ['0' if x == '' else x for x in img]
        imag.append(img)
    
    image_list = np.array(imag, dtype='float')
    X = image_list.reshape(-1, config.IMG_SIZE, config.IMG_SIZE, config.CHANNELS)
    
    if is_train:
        # Process keypoints
        training = df.drop('Image', axis=1)
        y = []
        for i in range(len(training)):
            keypoints = training.iloc[i, :]
            y.append(keypoints)
        y = np.array(y, dtype='float')
        return X, y
    else:
        return X
