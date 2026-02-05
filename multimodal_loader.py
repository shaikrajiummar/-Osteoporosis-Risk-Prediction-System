import pandas as pd
import numpy as np
import os
import cv2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.utils import to_categorical

class MultimodalDataLoader:
    def __init__(self, excel_path, image_root_dir, img_size=(128, 128)):
        self.excel_path = excel_path
        self.image_root_dir = image_root_dir
        self.img_size = img_size
        self.df = None
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.feature_columns = []
        
    def load_data(self):
        """Loads excel and matches with images."""
        print("Loading Excel data...")
        self.df = pd.read_excel(self.excel_path)
        
        # Clean 'Diagnosis' column if needed
        self.df['Diagnosis'] = self.df['Diagnosis'].str.strip().str.lower()
        
        # Find images
        image_paths = []
        valid_indices = []
        
        # We need to scan folders to handle extensions (.jpg, .JPEG, .png)
        # Map: filename_no_ext -> full_path
        filename_map = {}
        for class_name in ['normal', 'osteopenia', 'osteoporosis']:
            class_dir = os.path.join(self.image_root_dir, class_name)
            if not os.path.exists(class_dir):
                continue
                
            for fname in os.listdir(class_dir):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                    name_no_ext = os.path.splitext(fname)[0]
                    filename_map[name_no_ext] = os.path.join(class_dir, fname)
        
        print(f"Found {len(filename_map)} images in total.")
        
        # Match with Patient Id
        for idx, row in self.df.iterrows():
            pid = str(row['Patient Id']).strip()
            
            # Direct match
            if pid in filename_map:
                image_paths.append(filename_map[pid])
                valid_indices.append(idx)
            else:
                # print(f"Warning: Image not found for Patient ID: {pid}")
                pass
                
        # Filter dataframe
        self.df = self.df.loc[valid_indices].reset_index(drop=True)
        self.df['image_path'] = image_paths
        print(f"Matched {len(self.df)} records with images.")
        
        return self.df

    def preprocess_tabular_data(self):
        """Encodes and scales tabular data."""
        # Identify features
        # Based on excel columns: S.No, Patient Id, Joint Pain:, Obesity, Diagnosis, etc.
        # We should drop S.No, Patient Id, Site?
        
        # Let's inspect columns from df
        # Based on previous run: Index(['S.No', 'Patient Id', 'Joint Pain:', 'BMI: ', 'Site', 'Obesity', 'Diagnosis', ...?])
        
        # Assuming we keep numeric/categorical columns relevant to health
        # Identifying columns dynamically or filtering specific common ones
        exclude_cols = ['S.No', 'Patient Id', 'Diagnosis', 'image_path', 'Site'] # Site might be useful but redundant if all Knee?
        
        feature_df = self.df.drop(columns=[c for c in exclude_cols if c in self.df.columns])
        
        # Handle string encoding for categorical columns
        for col in feature_df.select_dtypes(include=['object']).columns:
            target_col = feature_df[col]
            # Simple encoding: factorize or get dummies? 
            # For simplicity in this demo, let's use Label Encoding for binary/simple cats
            le = LabelEncoder()
            feature_df[col] = le.fit_transform(target_col.astype(str))
            
        # Handle outliers/missing in numeric
        feature_df = feature_df.fillna(0) # Basic imputation
        
        self.feature_columns = feature_df.columns
        
        X_tab = self.scaler.fit_transform(feature_df)
        return X_tab

    def preprocess_images(self, image_paths):
        """Loads and processes images."""
        images = []
        for path in image_paths:
            try:
                img = cv2.imread(path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, self.img_size)
                images.append(img)
            except Exception as e:
                print(f"Error loading image {path}: {e}")
                # Append a black image to keep alignment or handle error?
                # Better to fail loud or skipping was already handled in filtering
                images.append(np.zeros((self.img_size[0], self.img_size[1], 3)))
                
        X_img = np.array(images) / 255.0 # Normalize
        return X_img

    def get_data(self):
        """Returns tuple of (X_img, X_tab, y) and class mapping."""
        self.load_data()
        
        y_text = self.df['Diagnosis'].values
        y_encoded = self.label_encoder.fit_transform(y_text)
        y_categorical = to_categorical(y_encoded)
        
        X_tab = self.preprocess_tabular_data()
        X_img = self.preprocess_images(self.df['image_path'].values)
        
        return X_img, X_tab, y_categorical, self.label_encoder.classes_

if __name__ == "__main__":
    loader = MultimodalDataLoader(
        r"c:\Users\shiak\Desktop\osteoporosis risk prediction\Osteoporosis Knee X-ray\Osteoporosis Knee X-ray\patient details.xlsx",
        r"c:\Users\shiak\Desktop\osteoporosis risk prediction\Osteoporosis Knee X-ray\Osteoporosis Knee X-ray"
    )
    X_img, X_tab, y, classes = loader.get_data()
    print(f"Images shape: {X_img.shape}")
    print(f"Tabular shape: {X_tab.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Classes: {classes}")
