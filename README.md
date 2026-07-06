# Hair Vision AI

<p align="center">

AI-powered Hair Disease Detection and Hair Analysis using Deep Learning, TensorFlow, Computer Vision, and Streamlit.

</p>

---

## Overview

Hair Vision AI is an intelligent web application that analyzes scalp and hair images using Deep Learning models. The system predicts common hair diseases from uploaded images, generates confidence scores, visualizes important image regions using Grad-CAM, and provides personalized treatment recommendations.

The project demonstrates the practical application of Computer Vision, Convolutional Neural Networks (CNNs), Explainable AI (Grad-CAM), and Streamlit deployment.

---

## Features

- Hair Disease Classification
- Hair Health Analysis
- Hair Type Classification
- Upload Hair/Scalp Images
- Deep Learning CNN Models
- Grad-CAM Heatmap Visualization
- Confidence Score Prediction
- Treatment & Care Recommendations
- Model Evaluation
- Streamlit Interactive Dashboard

---

## Technology Stack

| Category | Technologies |
|-----------|-------------|
| Programming | Python |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV |
| Machine Learning | Scikit-learn |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Deployment | Streamlit |
| Version Control | Git & GitHub |

---

## Project Structure

```
Hair_Vision_AI
│
├── AI_Models
│   ├── Disease_Classification
│   ├── Hairfall_Prediction
│   ├── Stage_Classification
│   └── Type_Classification
│
├── StreamlitApp
│   ├── Home.py
│   ├── Disease.py
│   ├── Hairfall.py
│   ├── Stage.py
│   ├── Evaluation.py
│   ├── gradcam_utils.py
│   └── assets
│
├── requirements.txt
├── README.md
├── LICENSE
└── SECURITY.md
```

---

## Dataset

The project uses publicly available hair disease datasets for training and evaluation.

Hair Disease Classes

- Alopecia Areata
- Male Pattern Baldness
- Psoriasis
- Seborrheic Dermatitis
- Tinea Capitis
- Telogen Effluvium
- Folliculitis
- Contact Dermatitis
- Head Lice
- Lichen Planus

---

## Deep Learning Models

The project utilizes multiple AI models for:

- Hair Disease Classification
- Hair Type Classification
- Hair Health Prediction

The CNN models are trained using TensorFlow/Keras and integrated into an interactive Streamlit application.

---

## Explainable AI

The project incorporates Grad-CAM visualization to highlight image regions that contribute most to the prediction, improving model interpretability.

---

## How to Run

Clone Repository

```bash
git clone https://github.com/Rahul22-AI/Hair_Vision_AI.git
```

Install Requirements

```bash
pip install -r requirements.txt
```

Run Streamlit

```bash
cd StreamlitApp

streamlit run Home.py
```

---

## Results

The application provides

- Predicted Hair Disease
- Confidence Score
- Grad-CAM Heatmap
- Hair Health Analysis
- Treatment Recommendations

---

## Future Improvements

- Improve Hair Loss Stage Classification using a larger Norwood stage dataset.
- Deploy application to the cloud.
- Add user authentication.
- Improve prediction accuracy.
- Mobile-friendly interface.

---

## Screenshots

### Home Page

(Add Screenshot)

### Disease Prediction

(Add Screenshot)

### Grad-CAM Visualization

(Add Screenshot)

### Evaluation Dashboard

(Add Screenshot)

---

## Applications

- Healthcare
- Dermatology
- Hair Care Clinics
- AI Assisted Diagnosis
- Educational Research

---

## Author

**Rahul R**

Artificial Intelligence • Machine Learning • Deep Learning • Computer Vision

---

## License

This project is released under the MIT License.
