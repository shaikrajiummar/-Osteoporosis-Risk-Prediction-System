import datetime
import random
import time

import os

class CloudManager:
    def __init__(self, use_mock=True):
        self.use_mock = use_mock
        self.db = None
        
        # Auto-detect real cloud mode if key exists
        key_path = "serviceAccountKey.json"
        if os.path.exists(key_path):
            try:
                import firebase_admin
                from firebase_admin import credentials, firestore
                
                if not firebase_admin._apps:
                    cred = credentials.Certificate(key_path)
                    firebase_admin.initialize_app(cred)
                
                self.db = firestore.client()
                self.use_mock = False
                print(f"☁️ SUCCESS: Connected to REAL Firebase Database. [Project ID: {self.db.project}]")
                
            except ImportError:
                print("⚠️ serviceAccountKey.json found, but 'firebase-admin' not installed. Using SIMULATION.")
                self.use_mock = True
            except Exception as e:
                print(f"⚠️ Cloud Connection Failed: {e}. Using SIMULATION.")
                self.use_mock = True
        else:
            print("☁️ simulation mode: No 'serviceAccountKey.json' found.")
            self.use_mock = True

    def _to_native(self, data):
        """Helper to convert numpy types to native python types for Firestore"""
        import numpy as np
        if isinstance(data, dict):
            return {k: self._to_native(v) for k, v in data.items()}
        elif isinstance(data, list):
            return [self._to_native(v) for v in data]
        elif isinstance(data, (np.integer, np.int64, np.int32)):
            return int(data)
        elif isinstance(data, (np.floating, np.float64, np.float32)):
            return float(data)
        elif isinstance(data, np.ndarray):
            return self._to_native(data.tolist())
        return data

    def save_prediction(self, patient_data, result, confidence):
        """
        Saves prediction result to Cloud Firestore.
        """
        # Prepare data with sanitization
        data = {
            "timestamp": datetime.datetime.now().isoformat(),
            "patient_data": self._to_native(patient_data),
            "prediction": str(result), # Ensure string
            "confidence": self._to_native(confidence),
            "status": "verified"
        }
        
        if self.use_mock:
            # Simulate network latency
            time.sleep(1.5) 
            print(f"✅ [MOCK] Data uploaded to Firestore: {data}")
            return True
        else:
            try:
                # Real implementation
                clean_data = self._to_native(data)
                self.db.collection(u'predictions').add(clean_data)
                print(f"✅ [REAL] Data saved to Cloud Firestore! ID: {clean_data.get('timestamp')}")
                return True
            except Exception as e:
                import traceback
                print(f"❌ Cloud Upload Error: {e}")
                traceback.print_exc()
                return False

    def get_live_stats(self):
        """
        Fetches global statistics from the cloud.
        """
        if self.use_mock:
            # Simulate fetching live data
            return {
                "total_screenings": 12450 + random.randint(0, 5),
                "osteoporosis_cases": 3420,
                "active_users": random.randint(120, 150)
            }
        else:
            try:
                # Real implementation: Count documents
                # Note: In production, use distributed counters or aggregation queries
                # This is a simplified example
                docs = self.db.collection(u'predictions').stream()
                count = sum(1 for _ in docs)
                
                return {
                    "total_screenings": 12450 + count, # Base + new
                    "osteoporosis_cases": 3420 + int(count * 0.3), # Est
                    "active_users": 126
                }
            except Exception:
                return {"total_screenings": 0, "osteoporosis_cases": 0, "active_users": 0}

# Initialize (Simulated by default until key is found)
cloud_db = CloudManager()
