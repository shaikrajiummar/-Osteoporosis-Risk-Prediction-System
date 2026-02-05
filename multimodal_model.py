import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Conv2D, MaxPooling2D, Flatten, Concatenate, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam

class MultimodalModel:
    def __init__(self, img_shape=(128, 128, 3), num_tabular_features=10, num_classes=3):
        self.img_shape = img_shape
        self.num_tabular_features = num_tabular_features
        self.num_classes = num_classes
        self.model = self.build_model()
        
    def build_cnn_branch(self):
        """Image feature extraction branch."""
        img_input = Input(shape=self.img_shape, name='image_input')
        
        x = Conv2D(32, (3, 3), activation='relu', padding='same')(img_input)
        x = MaxPooling2D((2, 2))(x)
        x = BatchNormalization()(x)
        
        x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = MaxPooling2D((2, 2))(x)
        x = BatchNormalization()(x)
        
        x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = MaxPooling2D((2, 2))(x)
        
        x = Flatten()(x)
        x = Dense(64, activation='relu')(x)
        x = Dropout(0.5)(x)
        
        return img_input, x
    
    def build_tabular_branch(self):
        """Tabular data processing branch."""
        tab_input = Input(shape=(self.num_tabular_features,), name='tabular_input')
        
        x = Dense(32, activation='relu')(tab_input)
        x = BatchNormalization()(x)
        x = Dense(16, activation='relu')(x)
        
        return tab_input, x
    
    def build_model(self):
        """Fuses branches."""
        img_in, img_feat = self.build_cnn_branch()
        tab_in, tab_feat = self.build_tabular_branch()
        
        # Fuse
        combined = Concatenate()([img_feat, tab_feat])
        
        z = Dense(32, activation='relu')(combined)
        z = Dropout(0.3)(z)
        output = Dense(self.num_classes, activation='softmax', name='prediction')(z)
        
        model = Model(inputs=[img_in, tab_in], outputs=output)
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        return model

if __name__ == "__main__":
    mm_model = MultimodalModel(num_tabular_features=25) 
    mm_model.model.summary()
