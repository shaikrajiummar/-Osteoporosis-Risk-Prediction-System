import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib
import os
from data_processor import DataProcessor

class ModelTrainer:
    def __init__(self, data_path):
        self.processor = DataProcessor(data_path)
        self.models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(n_estimators=100),
            "SVM": SVC(probability=True),
            "KNN": KNeighborsClassifier(),
            "Neural Network": MLPClassifier(max_iter=1000)
        }
        self.best_model = None
        self.best_model_name = ""
        self.results = {}
        
    def train_and_evaluate(self):
        """Trains all models and evaluates them."""
        print("Processing data...")
        X_train, X_test, y_train, y_test = self.processor.get_processed_data()
        
        best_acc = 0
        
        print("Training models...")
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            acc = accuracy_score(y_test, preds)
            
            self.results[name] = {
                "accuracy": acc,
                "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
                "report": classification_report(y_test, preds, output_dict=True)
            }
            
            print(f"{name} Accuracy: {acc:.4f}")
            
            if acc > best_acc:
                best_acc = acc
                self.best_model = model
                self.best_model_name = name
                
        print(f"\nBest Model: {self.best_model_name} with Accuracy: {best_acc:.4f}")
        return self.results
    
    def save_models(self, directory="models"):
        """Saves the best model, artifacts, and evaluation results."""
        if not os.path.exists(directory):
            os.makedirs(directory)
            
        # Save best model
        joblib.dump(self.best_model, os.path.join(directory, "best_model.pkl"))
        
        # Save scaler and encoders from processor
        joblib.dump(self.processor.scaler, os.path.join(directory, "scaler.pkl"))
        joblib.dump(self.processor.label_encoders, os.path.join(directory, "encoders.pkl"))
        
        # Save results
        import json
        with open(os.path.join(directory, "results.json"), "w") as f:
            json.dump(self.results, f, indent=4)
            
        print(f"Model and artifacts saved to {directory}/")

if __name__ == "__main__":
    trainer = ModelTrainer(r"14259374 (1)/osseus_dataset.csv")
    try:
        trainer.train_and_evaluate()
        trainer.save_models()
    except Exception as e:
        print(f"Error: {e}")
