# Explainable AI for Amyotrophic Lateral Sclerosis Prediction

**Author:** Vighnesh Gaya  
**Degree:** BSc (Hons) Computer Science (Systems Engineering)  
**Institution:** Middlesex University Mauritius  
**Supervisor:** Dr. Adityarajsingh Santokhee  
**Academic Year:** 2022–2025  

## About

This repository contains my undergraduate dissertation project, *The Use of Explainable Artificial Intelligence in the Prediction of Amyotrophic Lateral Sclerosis*.

The project explored whether deep learning could distinguish ALS-related patterns from EMG data while using Explainable Artificial Intelligence (XAI) to better understand what influenced model predictions.

The aim was to explore AI as an assistive tool rather than a replacement for clinical judgement.

## Models

Two approaches were explored:

- **LSTM** for sequential EMG voltage data
- **2D CNN** for graphical EMG representations

The project also explored several XAI methods, including:

- SHAP
- Integrated Gradients
- Attention
- Permutation Feature Importance
- DiCE
- Grad-CAM and Grad-CAM++
- Guided Grad-CAM
- Guided Backpropagation

A **Streamlit application with MongoDB Atlas integration** was also developed to display predictions and explanations.

## Results

| Model | Accuracy | Precision | Recall | AUC |
|---|---:|---:|---:|---:|
| LSTM | 0.90 | 0.87 | 0.926 | 0.969 |
| CNN | 0.70 | 0.77 | 0.57 | 0.74 |

The LSTM performed better on the available sequential EMG data. The CNN was more limited by the quality and availability of suitable graphical EMG data.

The project also showed me that explainability does not necessarily mean clinical interpretability. XAI can identify which parts of the input influenced a model, but this does not by itself establish biological or clinical significance.

## Datasets

Public EMG datasets used:

- [Processed EMGLab Dataset for ALS Detection](https://www.kaggle.com/datasets/naimulhassan/processed-emglab-dataset-for-als-detection/data)
- [EMGLab VM](https://www.kaggle.com/datasets/mariatoubal/emglab-vm)
- [EMGLab](https://www.kaggle.com/datasets/lydialoubar/emglab)

The original datasets are not included in this repository.

## Limitations

The main limitations were the small amount of suitable ALS EMG data, variability between recordings, downsampling of sequential data, and the difficulty of determining whether XAI-highlighted features have clinical significance.

These models are experimental undergraduate research models and are **not diagnostic systems**.

## Repository Contents

- `app.py` — project application
- `dissertation/` — undergraduate dissertation
- `presentation/` — viva presentation
- `README.md` — project overview

## Further Work

This dissertation increased my interest in moving from predicting ALS towards understanding its underlying biology through bioinformatics and computational biology.

My related transcriptomics project can be found here:

**[ALS & TDP-43 Transcriptomics Analysis](https://github.com/VighneshGaya/ALS-transcriptomics-analysis)**
