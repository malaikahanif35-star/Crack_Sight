# ☀️ CrackSight --- AI-Based Solar Cell Defect Detection

**An AI-powered computer vision system for classifying solar-cell
electroluminescence (EL) images as Good or Defective.**

CrackSight is an academic project developed for the **Programming for AI
(PAI)** course. It uses transfer learning with a pretrained **ResNet18**
model to identify potentially defective solar cells from EL images.

## Table of Contents

-   [Project Overview](#-project-overview)
-   [Objectives](#-project-objectives)
-   [Dataset](#-dataset)
-   [Methodology](#-methodology)
-   [Model Architecture](#-model-architecture)
-   [Evaluation](#-evaluation)
-   [Streamlit Application](#-streamlit-application)
-   [Repository Structure](#-repository-structure)
-   [Technology Stack](#-technology-stack)
-   [Installation and Execution](#-installation-and-execution)
-   [Team and Responsibilities](#-team-and-responsibilities)
-   [Limitations](#-limitations)
-   [Academic Information](#-academic-information)

## 📌 Project Overview

Solar-cell defects can reduce photovoltaic performance. Some internal
cracks and abnormalities are difficult to identify through ordinary
visual inspection.

CrackSight explores an automated approach using **Electroluminescence
(EL) imaging** and deep learning. It analyses an image of an individual
solar cell and predicts whether it belongs to the Good or Defective
class.

### Main capabilities

-   Automated binary classification of solar-cell EL images.
-   Good or Defective prediction.
-   Prediction confidence displayed by the application.
-   Image upload through an interactive Streamlit interface.
-   Grad-CAM visualizations to help interpret model predictions.

## 🎯 Project Objectives

1.  Develop an AI-based solar-cell defect classification system.
2.  Apply transfer learning using pretrained ResNet18.
3.  Prepare and preprocess the ELPV image dataset.
4.  Explore hyperparameters using Optuna.
5.  Track experiments and metrics using MLflow.
6.  Evaluate performance using accuracy, precision, recall, and
    F1-score.
7.  Provide an interactive Streamlit prediction interface.
8.  Use Grad-CAM to visualize regions influencing model predictions.

## 📂 Dataset

CrackSight uses the publicly available [ELPV
Dataset](https://github.com/zae-bayern/elpv-dataset), which contains
**2,624 grayscale electroluminescence images** of individual solar
cells. Defect-probability annotations are used to create binary labels.

### Classification labels

    Label Class       Rule
  ------- ----------- ---------------------------
      `0` Good        Defect probability ≤ 0.5
      `1` Defective   Defect probability \> 0.5

### Dataset split

  Split             Images
  ------------ -----------
  Training           1,836
  Validation           394
  Testing              394
  **Total**      **2,624**

The dataset uses a fixed stratified **70/15/15** train/validation/test
split.

## ⚙️ Methodology

1.  **Data preparation:** Load image paths and labels from CSV files and
    organize the ELPV images.
2.  **Preprocessing:** Resize images to **224 × 224** pixels, normalize
    them, and apply flipping augmentation to training images.
3.  **Dataset splitting:** Use the fixed stratified 70/15/15 split.
4.  **Model development:** Fine-tune ImageNet-pretrained **ResNet18**
    for binary classification. Class weights may be considered if
    defective-class recall needs improvement.
5.  **Hyperparameter optimization:** Use **Optuna** to explore training
    configurations.
6.  **Experiment tracking:** Use **MLflow** to record experiment
    parameters and metrics.
7.  **Model evaluation:** Select the model using validation performance,
    then evaluate the selected model on the held-out test set.
8.  **Web application:** Integrate the trained model into Streamlit for
    image upload and prediction.
9.  **Explainability:** Use **Grad-CAM** heatmaps to highlight image
    regions that influence predictions.

## 🧠 Model Architecture

  Component            Description
  -------------------- -----------------------------
  Architecture         ResNet18
  Learning approach    Transfer learning
  Pretrained weights   ImageNet
  Input resolution     224 × 224 pixels
  Task                 Binary image classification
  Output classes       Good / Defective
  Model selection      Best validation performance
  Explainability       Grad-CAM

The final epoch count and model-weight precision should be added only
after they are confirmed from the actual training configuration.

## 📊 Evaluation

  -----------------------------------------------------------------------
  Metric                              Meaning
  ----------------------------------- -----------------------------------
  Accuracy                            Overall proportion of correct
                                      predictions

  Precision                           Of the images predicted Defective,
                                      how many are actually Defective

  Recall                              Of all actual Defective images, how
                                      many are correctly identified

  F1-score                            Harmonic balance between precision
                                      and recall
  -----------------------------------------------------------------------

Recall is important because failing to identify a defective cell may
allow a potential problem to go unnoticed.

### Current reported result

  ------------------------------------------------------------------------
  Evaluation stage      Metric                                      Result
  --------------------- --------------------- ----------------------------
  Validation            F1-score                                 **0.806**

  Final test evaluation Accuracy, precision,                   To be added
                        recall, F1-score      
  ------------------------------------------------------------------------

**Note:** 0.806 is the reported validation F1-score, not a test-set
result. Add final test metrics after evaluating the selected model on
the held-out test set.

## 🖥️ Streamlit Application

The planned Streamlit application provides this workflow:

1.  Upload an electroluminescence image of an individual solar cell.
2.  Apply the same preprocessing used during model development.
3.  Run the trained ResNet18 model.
4.  Display the predicted class: Good or Defective.
5.  Show a confidence score.
6.  Optionally display a Grad-CAM visualization to help explain the
    prediction.

**Deployment platform:** Streamlit Community Cloud\
**Application URL:** To be added after deployment.

## 🗂️ Repository Structure

``` text
Crack_Sight/
├── data.py                  # Dataset loading and preprocessing
├── train.py                 # Model training pipeline
├── app.py                   # Streamlit application
├── grad_cam.py              # Grad-CAM explainability
├── train.csv                # Training split metadata
├── val.csv                  # Validation split metadata
├── test.csv                 # Testing split metadata
├── model.pth                # Trained model weights
├── requirements.txt         # Application/project dependencies
├── requirements-train.txt   # Training dependencies
└── README.md                # Project documentation
```

The ELPV image dataset is downloaded separately. Ensure its directory
matches the image path configured in `data.py`.

## 🛠️ Technology Stack

  Technology       Purpose
  ---------------- --------------------------------------------
  Python           Core programming language
  PyTorch          Deep-learning model development
  Torchvision      ResNet18 and image transformations
  ResNet18         Image classification
  Pandas           CSV and tabular data handling
  NumPy            Numerical operations
  Pillow (PIL)     Image loading and processing
  Optuna           Hyperparameter optimization
  MLflow           Experiment tracking
  Streamlit        Interactive web application
  Grad-CAM         Model explainability
  Google Colab     Cloud-based model development and training
  Git and GitHub   Version control and collaboration

## 🚀 Installation and Execution

### 1. Clone the repository

``` bash
git clone https://github.com/malaikahanif35-star/Crack_Sight.git
cd Crack_Sight
```

### 2. Install dependencies

For the project/application environment:

``` bash
pip install -r requirements.txt
```

For model training and optimization:

``` bash
pip install -r requirements-train.txt
```

### 3. Prepare the dataset

Download the [ELPV Dataset](https://github.com/zae-bayern/elpv-dataset).
Ensure the image directory matches the path configured in `data.py`, and
that the CSV files are available in the project directory.

### 4. Launch the Streamlit application

Once `app.py`, the trained checkpoint, and required dependencies are
available:

``` bash
streamlit run app.py
```

The application will open in a browser.

> These commands describe the intended workflow. The application
> requires the completed `app.py` file and a compatible model checkpoint
> before it can run successfully.

## 👥 Team and Responsibilities

  -----------------------------------------------------------------------
  Team member             Role                    Responsibility
  ----------------------- ----------------------- -----------------------
  **Ayma**                Data Preparation        Load the ELPV dataset,
                                                  create Good/Defective
                                                  labels, resize images
                                                  to 224 × 224, and
                                                  prepare the fixed
                                                  stratified
                                                  train/validation/test
                                                  split.

  **Abiha Younas**        Model Training          Fine-tune ResNet18
                                                  using the Colab GPU,
                                                  save the best model as
                                                  `model.pth`, and
                                                  consider class weights
                                                  if defective-cell
                                                  recall is low.

  **Malaika Hanif**       MLflow & Optuna         Add MLflow tracking,
                                                  run Optuna trials,
                                                  compare training
                                                  configurations, report
                                                  final test metrics, and
                                                  collect experiment
                                                  evidence.

  **Eman Asghar**         Web Application         Develop the Streamlit
                                                  application with image
                                                  upload, prediction
                                                  output, and confidence
                                                  score; deploy it on
                                                  Streamlit Community
                                                  Cloud.

  **Areeba Nasir**        Grad-CAM & GitHub       Implement Grad-CAM,
                                                  organize the
                                                  repository, prepare
                                                  dependency files and
                                                  documentation, and
                                                  submit final project
                                                  links.
  -----------------------------------------------------------------------

## 🤝 Collaboration Conventions

-   **Image size:** 224 × 224 pixels
-   **Class labels:** `0 = Good`, `1 = Defective`
-   **Model checkpoint filename:** `model.pth`
-   **Preprocessing:** The application must use the same resize and
    normalization procedure as model training.
-   **Model selection:** Use validation performance to select the best
    checkpoint.
-   **Final evaluation:** Use the held-out test set for final reporting
    after model selection.

All team members should understand the complete data-to-prediction
workflow for the project demonstration and viva.

## ⚠️ Limitations

-   CrackSight is designed for electroluminescence (EL) images of
    individual solar cells.
-   It is not intended to analyse ordinary mobile-phone photographs of
    complete solar panels.
-   Predictions depend on patterns learned from the ELPV dataset and may
    not generalize to every real-world imaging condition.
-   Predictions are decision-support information, not a replacement for
    professional inspection.
-   Final defect assessments should be confirmed by a qualified
    technician.

## 🌱 Expected Impact

CrackSight demonstrates how deep learning and computer vision can
support solar-cell inspection. By automating an initial
image-classification step, the project aims to help users identify
potentially defective cells more efficiently and consistently.

## 🎓 Academic Information

  Field           Details
  --------------- -----------------------------
  Course          Programming for AI (PAI)
  Degree          BS Artificial Intelligence
  Project title   Solar Cell Defect Detection
  Project name    CrackSight

------------------------------------------------------------------------

**CrackSight --- Making Solar Cell Inspection Smarter with AI. ☀️**

