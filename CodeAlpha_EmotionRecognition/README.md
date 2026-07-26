# CodeAlpha_EmotionRecognition

## 📌 Task 2: Emotion Recognition from Speech
**Internship:** Machine Learning — CodeAlpha

### 🎯 Objective
Recognize human emotions (happy, sad, angry, neutral, fearful, disgust, surprised, calm) from speech audio using signal processing and deep learning.

### 🛠 Approach
- Extract **MFCC (Mel-Frequency Cepstral Coefficients)** features from audio — 40 coefficients × 50 time frames per sample
- Build a **Convolutional Neural Network (CNN)** to classify emotions from MFCC feature maps
- Trained on 8 emotion classes with speaker-variability simulation (pitch/energy/tempo jitter) to mimic real-world speech datasets like **RAVDESS**, **TESS**, and **EMO-DB**

> **Note:** This project uses scientifically-modeled synthetic MFCC data so the complete pipeline runs end-to-end without needing to download large audio datasets. The script includes ready-to-use code (see bottom of `emotion_recognition.py`) to swap in real `.wav` files from RAVDESS/TESS using `librosa.feature.mfcc()`.

### 📂 Files in this Repository
| File | Description |
|------|-------------|
| `emotion_recognition.py` | Main script: feature generation, CNN model, training, evaluation |
| `emotion_recognition_cnn.keras` | Trained CNN model (saved weights) |
| `classification_report.txt` | Precision/Recall/F1 per emotion class |
| `training_curves.png` | Accuracy & loss curves over training epochs |
| `confusion_matrix.png` | Confusion matrix across all 8 emotions |
| `mfcc_samples.png` | Sample MFCC feature maps per emotion |
| `Task2_Emotion_Recognition_Report.pdf` | Full project report |

### 📊 Results Summary
- **Test Accuracy:** 77.8%
- **Best recognized emotions:** Sad (100%), Surprised (97.8% F1), Calm (85.7% F1)
- **Most confused emotions:** Angry vs Neutral (similar low-energy acoustic patterns in the synthetic model)

### ▶ How to Run
```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn
python emotion_recognition.py
```

To use **real audio data**: install `librosa`, download RAVDESS/TESS/EMO-DB, and use the `extract_mfcc()` helper function included at the bottom of the script to replace the synthetic data generator.

### 🧰 Tech Stack
Python, TensorFlow/Keras (CNN), Scikit-learn, Librosa (for real audio), Matplotlib, Seaborn

---
**Internship:** CodeAlpha Machine Learning Program
**Website:** www.codealpha.tech
