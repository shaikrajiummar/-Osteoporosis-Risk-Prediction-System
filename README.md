# Osteoporosis Risk Prediction System 🦴

An advanced AI-powered application for early detection of osteoporosis using Machine Learning, Deep Learning (CNN), and Multimodal Data Fusion.

## 🚀 Features

### 1. Basic Prediction (Tabular Data)
*   **Method**: Uses traditional Machine Learning (Random Forest) on patient health records.
*   **Inputs**: 20+ factors including Age, Weight, Lifestyle (Smoking, Alcohol), and Medical History.
*   **Output**: Risk Level (Low, Medium, High) with confidence score.

### 2. Multimodal Analysis (X-ray + Data) 🧠🩻
*   **Method**: A Hybrid Fusion Model combining:
    *   **Vision**: CNN (Convolutional Neural Network) for analyzing Knee X-ray images.
    *   **Data**: MLP (Multi-Layer Perceptron) for patient demographics.
*   **Capabilities**: Detects Osteoporosis/Osteopenia patterns in bone structure.

### 3. Dr. Bone AI Assistant 🤖
*   **Function**: Interactive Medical Chatbot.
*   **Knowledge Base**: Answers questions about symptoms, prevention, T-scores, diet, and treatments.

---

## 🛠️ Installation

1.  **Prerequisites**: Python 3.8+ installed.
2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```
    *Required libraries: streamlit, pandas, numpy, scikit-learn, tensorflow, opencv-python-headless, plotly, openpyxl*

---

## ▶️ How to Run

1.  Open your terminal/command prompt.
2.  Navigate to the project directory.
3.  Run the application:
    ```bash
    streamlit run main.py
    ```
4.  The app will open in your browser at `http://localhost:8501`.

---

## 📖 Usage Guide

### Mode 1: Basic Prediction
1.  Select **"Basic Prediction (Tabular)"** from the sidebar.
2.  Adjust the sliders and dropdowns for Age, BMI, Smoking status, etc.
3.  Click **"Predict Risk (Basic)"**.
4.  View the Risk Level and Confidence Score.

### Mode 2: Multimodal Analysis
1.  Select **"Multimodal Analysis (X-ray + Data)"** from the sidebar.
2.  **Upload Image**: Drag & drop a knee X-ray (JPG/PNG).
3.  **Patient Details**: Enter specific details like Age, BMI, and T-Score/Z-Score if available.
4.  Click **"Analyze (Multimodal)"**.
5.  View the AI Diagnosis (Normal/Osteopenia/Osteoporosis) and specific **Medical Recommendations**.

### Mode 3: Ask Dr. Bone AI
1.  Select **"Ask Dr. Bone AI"** from the sidebar.
2.  Type a question (e.g., *"What exercises are good for bones?"*).
3.  Get an instant response based on medical guidelines.

---

## 📂 Project Structure

*   `main.py`: The main Streamlit web application.
*   `model_trainer.py`: Script to train the Basic tabular Random Forest model.
*   `multimodal_trainer.py`: Script to train the Hybrid CNN+MLP model.
*   `multimodal_model.py`: Neural Network architecture definition.
*   `ai_assistant.py`: Logic and knowledge base for the Chatbot.
*   `data_processor.py`: Handles data cleaning and preprocessing.
*   `models/`: Stores trained models (`best_model.pkl`, `multimodal_model.keras`).

---

## ⚠️ Disclaimer
This system is an Artificial Intelligence tool for screening and educational purposes. It is **not** a substitute for professional medical diagnosis. Always consult a doctor for clinical advice.
