import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import os

class DataProcessor:
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='mean')
        
    def load_data(self):
        """Loads data from the CSV file."""
        if not os.path.exists(self.file_path):
            raise FileNotFoundError(f"File not found: {self.file_path}")
        self.df = pd.read_csv(self.file_path)
        return self.df
    
    def clean_data(self):
        """Handles missing values and drops unnecessary columns."""
        # Drop ID-like columns if they exist
        if 'id' in self.df.columns:
            self.df = self.df.drop(columns=['id'])
            
        # Drop first column if it looks like an index (often unnamed)
        if self.df.columns[0] == 'Unnamed: 0':
             self.df = self.df.iloc[:, 1:]

        # Handle missing values
        # Separate numeric and categorical columns
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        categorical_cols = self.df.select_dtypes(include=['object']).columns

        # Impute numeric
        self.df[numeric_cols] = self.imputer.fit_transform(self.df[numeric_cols])
        
        # For categorical, fill with mode
        for col in categorical_cols:
            self.df[col] = self.df[col].fillna(self.df[col].mode()[0])
            
        return self.df

    def encode_categorical(self):
        """Encodes categorical variables."""
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        for col in categorical_cols:
            le = LabelEncoder()
            self.df[col] = le.fit_transform(self.df[col])
            self.label_encoders[col] = le
            
        return self.df

    def scale_features(self, target_column='target'):
        """Scales numerical features."""
        X = self.df.drop(columns=[target_column])
        y = self.df[target_column]
        
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
        
        return X_scaled, y

    def get_processed_data(self, target_column='target'):
        """Runs the full pipeline and returns split data."""
        self.load_data()
        self.clean_data()
        self.encode_categorical()
        
        # Ensure target column is handled if currently encoded as object (already done in encode_categorical)
        
        X, y = self.scale_features(target_column=target_column)
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Test execution
    processor = DataProcessor(r"14259374 (1)/osseus_dataset.csv")
    try:
        X_train, X_test, y_train, y_test = processor.get_processed_data()
        print("Data processing successful.")
        print(f"Training shape: {X_train.shape}")
        print(f"Testing shape: {X_test.shape}")
    except Exception as e:
        print(f"Error: {e}")
