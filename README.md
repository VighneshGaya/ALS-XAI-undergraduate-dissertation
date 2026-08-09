\# The Use of Explainable Artificial Intelligence in the Prediction of Amyotrophic Lateral Sclerosis



\*\*Author:\*\* Vighnesh Gaya  

\*\*Degree:\*\* BSc (Hons) Computer Science (Systems Engineering)  

\*\*Institution:\*\* Middlesex University Mauritius  

\*\*Supervisor:\*\* Adityarajsingh Santokhee  

\*\*Academic Year:\*\* 2024–2025  



\## Overview



This undergraduate dissertation investigated the use of \*\*deep learning and Explainable Artificial Intelligence (XAI)\*\* to classify Amyotrophic Lateral Sclerosis (ALS) from electromyography (EMG) data. The central motivation was not only to determine whether AI could identify ALS-associated patterns, but also to address the \*\*black-box problem of medical AI\*\* by investigating which features, timesteps, voltages and image regions influenced model predictions.



The project treated AI as a potential \*\*assistive tool for healthcare professionals rather than a replacement for clinical judgement\*\*, with emphasis on interpretability, transparency and the limitations of the available biomedical datasets.



\## Methodology



Two complementary deep-learning approaches were developed:



\- \*\*LSTM:\*\* analysed sequential EMG voltage measurements as time-series data.

\- \*\*2D CNN:\*\* analysed graphical representations of EMG signals.



The original sequential EMG recordings contained approximately \*\*23,437 timesteps per segment\*\*. For computational efficiency, these were downsampled to \*\*1,000 timesteps\*\* and structured approximately as:



`(samples, 1000, 1)`



The LSTM therefore investigated \*\*temporal relationships between EMG voltages\*\*, while the CNN investigated \*\*spatial patterns within EMG signal graphs\*\*.



The dissertation describes approximately \*\*302 recordings (151 ALS and 151 Normal)\*\*, segmented into approximately \*\*3,322 one-second windows\*\* for the sequential workflow.



\## Datasets



Public EMG datasets used in the project:



\*\*Processed EMGLab Dataset for ALS Detection\*\*  

https://www.kaggle.com/datasets/naimulhassan/processed-emglab-dataset-for-als-detection/data



\*\*EMGLab VM\*\*  

https://www.kaggle.com/datasets/mariatoubal/emglab-vm



\*\*EMGLab\*\*  

https://www.kaggle.com/datasets/lydialoubar/emglab



Related Kaggle implementations examined during the research:



https://www.kaggle.com/code/maaghia/subject-independent-als-normal-smote-l-2



https://www.kaggle.com/code/mariatoubal/train-test-split-als-normal



The original datasets are not duplicated in this repository; the public source links are provided for provenance and reproducibility.



\## Explainable Artificial Intelligence



The project incorporated several XAI approaches to investigate model behaviour.



\*\*LSTM XAI:\*\*

\- Integrated Gradients

\- Attention mechanisms

\- Fused Integrated Gradients + Attention

\- Permutation Feature Importance

\- DiCE Counterfactual Explanations

\- SHAP



These approaches were used to investigate the \*\*timesteps and voltage values\*\* contributing most strongly to LSTM predictions.



\*\*CNN XAI:\*\*

\- Grad-CAM

\- Grad-CAM++

\- Guided Grad-CAM

\- Guided Backpropagation

\- SHAP



These methods generated attribution maps and heatmaps identifying \*\*regions of EMG signal graphs\*\* that influenced CNN predictions.



Using several XAI approaches also enabled comparison between explanation methods. Agreement between multiple methods could indicate that particular portions of the signal were consistently important to the model, although such model importance does not by itself establish clinical significance.



\## Application



A \*\*Streamlit application\*\* was developed with \*\*MongoDB Atlas\*\* integration to present model predictions and XAI outputs. The interface was designed as a research prototype for viewing predictions, analysis results and explanations in a more accessible form.



\## Findings



The \*\*LSTM produced the strongest predictive performance\*\* in the project:



| Metric | Result |

|---|---:|

| Accuracy | 0.900 |

| Precision | 0.870 |

| Recall / Sensitivity | 0.926 |

| AUC | 0.969 |

| F1 Score | 0.897 |



The CNN produced more moderate results:



| Metric | Result |

|---|---:|

| Accuracy | 0.70 |

| Precision | 0.77 |

| Recall | 0.57 |

| AUC | 0.74 |



The LSTM therefore showed stronger performance for sequential EMG analysis, while the CNN was more substantially constrained by the available graphical dataset.



The XAI methods provided additional information concerning \*\*influential timesteps, voltages and image regions\*\*, allowing predictions to be examined beyond a simple ALS/Healthy classification.



\## Limitations



Important limitations included:



\- limited availability of suitable ALS EMG datasets;

\- small dataset size;

\- variability between subjects and recordings;

\- reduced CNN performance due to dataset quality;

\- downsampling from approximately 23,437 to 1,000 timesteps, which may remove information;

\- variation between runs where fixed random seeding was not applied;

\- difficulty validating whether XAI-highlighted features are clinically meaningful;

\- absence of prospective clinical validation.



The models are therefore \*\*experimental undergraduate research models and not diagnostic systems\*\*.



\## Conclusion



The project demonstrated that deep learning can be applied to ALS-related EMG analysis and that XAI can provide useful insight into how predictive models reach their outputs.



The LSTM performed substantially better than the CNN within the available datasets, while the explainability methods helped identify the temporal and graphical information influencing model predictions.



The principal lesson of the dissertation was that \*\*predictive accuracy alone is insufficient in medical AI\*\*. A useful biomedical AI system must also be transparent, interpretable, carefully validated and assessed alongside domain expertise.



This project subsequently strengthened my interest in moving beyond prediction toward understanding the biological mechanisms underlying neurodegenerative disease through \*\*bioinformatics and computational biology\*\*.



Related ongoing project:



\*\*ALS \& TDP-43 Transcriptomics Analysis\*\*  

https://github.com/VighneshGaya/ALS-transcriptomics-analysis



\## Repository Contents



\- `README.md` — project overview and documentation

\- `app.py` — project implementation/application

\- `dissertation/` — undergraduate dissertation

\- `presentation/` — undergraduate viva presentation



\## Disclaimer



This repository documents an undergraduate academic research project. The models, predictions and XAI outputs are intended solely for \*\*research and educational purposes\*\* and must not be used for diagnosis, treatment decisions or medical advice.



\## Author



\*\*Vighnesh Gaya\*\*  

BSc (Hons) Computer Science (Systems Engineering)  

Middlesex University Mauritius  



GitHub:  

https://github.com/VighneshGaya

