
import numpy as np
import config
import dataset
import augmentation
import model
import tensorflow as tf
import os

def train():
    # Load data
    print("Loading data...")
    df_train = dataset.load_data(config.TRAIN_PATH)
    X_train, y_train = dataset.preprocess_data(df_train, is_train=True)
    
    # Augmentation
    print("Augmenting data...")
    X_aug, y_aug = augmentation.aug_rotation(X_train, y_train)
    
    # Concatenate original and augmented data
    X_final = np.concatenate((X_train, X_aug))
    y_final = np.concatenate((y_train, y_aug))
    
    print(f"Training data shape: {X_final.shape}")
    print(f"Labels shape: {y_final.shape}")
    
    # Build model
    print("Building model...")
    resnet_model = model.build_resnet50_model(input_shape=(config.IMG_SIZE, config.IMG_SIZE, config.CHANNELS))
    
    # Compile model
    resnet_model.compile(optimizer='adam', 
                  loss='mean_squared_error',
                  metrics=['accuracy'])
    
    # Train model
    print("Starting training...")
    history = resnet_model.fit(X_final, y_final, 
                               epochs=config.EPOCHS, 
                               batch_size=config.BATCH_SIZE, 
                               validation_split=config.VAL_SPLIT)
    
    # Save model
    model_save_path = os.path.join(config.BASE_DIR, 'model.h5')
    resnet_model.save(model_save_path)
    print(f"Model saved to {model_save_path}")

if __name__ == '__main__':
    train()
