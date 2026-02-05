import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from multimodal_loader import MultimodalDataLoader
from multimodal_model import MultimodalModel
import matplotlib.pyplot as plt

class MultimodalTrainer:
    def __init__(self, excel_path, image_root_dir, model_save_dir="models/multimodal"):
        self.loader = MultimodalDataLoader(excel_path, image_root_dir)
        self.model_save_dir = model_save_dir
        if not os.path.exists(model_save_dir):
            os.makedirs(model_save_dir)
            
    def train(self, epochs=20, batch_size=16):
        print("Preparing data...")
        X_img, X_tab, y, classes = self.loader.get_data()
        
        # Save artifacts
        print(f"Classes: {classes}")
        joblib.dump(self.loader.scaler, os.path.join(self.model_save_dir, 'mm_scaler.pkl'))
        joblib.dump(self.loader.label_encoder, os.path.join(self.model_save_dir, 'mm_encoder.pkl'))
        joblib.dump(self.loader.feature_columns, os.path.join(self.model_save_dir, 'mm_features.pkl'))
        
        # Split
        X_img_train, X_img_val, X_tab_train, X_tab_val, y_train, y_val = train_test_split(
            X_img, X_tab, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training on {len(X_img_train)} samples, validating on {len(X_img_val)} samples.")
        
        # Build Model
        mm = MultimodalModel(
            img_shape=X_img.shape[1:],
            num_tabular_features=X_tab.shape[1],
            num_classes=y.shape[1]
        )
        model = mm.model
        
        # Train
        history = model.fit(
            [X_img_train, X_tab_train], y_train,
            validation_data=([X_img_val, X_tab_val], y_val),
            epochs=epochs,
            batch_size=batch_size
        )
        
        # Save Model
        model.save(os.path.join(self.model_save_dir, 'multimodal_model.keras'))
        print("Model saved.")
        
        # Plot history
        self.plot_history(history)
        
    def plot_history(self, history):
        acc = history.history['accuracy']
        val_acc = history.history['val_accuracy']
        loss = history.history['loss']
        val_loss = history.history['val_loss']
        epochs = range(1, len(acc) + 1)
        
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(epochs, acc, 'bo', label='Training acc')
        plt.plot(epochs, val_acc, 'b', label='Validation acc')
        plt.title('Training and validation accuracy')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(epochs, loss, 'bo', label='Training loss')
        plt.plot(epochs, val_loss, 'b', label='Validation loss')
        plt.title('Training and validation loss')
        plt.legend()
        
        plt.savefig(os.path.join(self.model_save_dir, 'training_history.png'))
        print("History plot saved.")

if __name__ == "__main__":
    trainer = MultimodalTrainer(
        r"c:\Users\shiak\Desktop\osteoporosis risk prediction\Osteoporosis Knee X-ray\Osteoporosis Knee X-ray\patient details.xlsx",
        r"c:\Users\shiak\Desktop\osteoporosis risk prediction\Osteoporosis Knee X-ray\Osteoporosis Knee X-ray"
    )
    trainer.train(epochs=20)
