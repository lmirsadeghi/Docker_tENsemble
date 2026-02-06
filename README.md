# tENsemble: A Reproducible Computational Pipeline for Identifying Driver Genes in Prostate Cancer

**tENsemble**: A Reproducible Docker-based Ensemble Learning Pipeline

## Project Repository
[https://github.com/lmirsadeghi/Docker_tENsemble](https://github.com/lmirsadeghi/Docker_tENsemble)

---
## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Core Concept and Innovation](#2-core-concept-and-innovation)
3. [Why Docker?](#3-why-docker)
4. [Project Structure](#4-project-structure)
5. [Prerequisites](#5-prerequisites)
6. [Building the Docker Image](#6-building-the-docker-image)
7. [Running the Pipeline (Container Execution)](#7-running-the-pipeline-container-execution)
8. [Key Parameters](#8-key-parameters)
9. [Outputs](#9-outputs)
10. [Reproducibility and Portability](#10-reproducibility-and-portability)
11. [Conclusion](#11-conclusion)
12. [Notes](#11-Notes)

---


## 1. Project Overview
In recent years, the advancement of **Next-Generation Sequencing (NGS)** technologies has led to a dramatic increase in both the volume and complexity of omics data, particularly genomic and transcriptomic datasets. Effective analysis of such data, especially in complex diseases like cancer, requires the simultaneous use of bioinformatics tools and advanced **machine learning** algorithms.

However, the dispersion of tools, environment-specific dependencies, and lack of integrated frameworks have posed challenges to **reproducibility and portability** of results.

This repository provides a **fully integrated, reproducible, and portable computational pipeline** specifically designed for prostate cancer research, leveraging **Docker** and **Ensemble Learning** techniques. The main goal of this pipeline is to **predict and rank driver genes in prostate cancer** in a standardized, robust, and repeatable manner.

---

## 2. Core Concept and Innovation
The computational core of this project is an **Ensemble model** named **tENsemble**, which integrates the outputs of ten machine learning algorithms:

- Gradient Boosting
- XGBoost
- CatBoost
- Random Forest
- Artificial Neural Network (ANN)
- Support Vector Machine (SVM)
- Logistic Regression
- Decision Tree
- K-Nearest Neighbors (KNN)
- Naïve Bayes

This model is designed to predict driver and passenger genes in prostate cancer; however, it is generalizable to other cancer types, provided that the corresponding feature sets are available and derived from the input data of those cancers.

**Advantages:**

- Reduction of variance and increased model stability
- Improved generalization to unseen data
- Validation using **Repeated Cross-Validation** to minimize random effects

---

## 3. Why Docker?
To address challenges related to **reproducibility and computational environment inconsistencies**, the entire pipeline is implemented within a **Docker Container**:

- No need to install Python or machine learning libraries on the user’s system
- Versions of all dependencies and libraries are pre-defined
- The pipeline can run on **Windows, Linux, and macOS** without modifications
- Results are fully **reproducible**
- Users can execute the pipeline with only a few simple commands

---

## 4. Project Structure

```
DockerProject/
├── Dockerfile
├── tENsemble.py
├── Final_Features.csv
├── gene_list_positive_Training-Data.txt
├── gene_list_negative_Training-Data.txt
├── Homo_sapiens.gene_info-Testing-Data.txt
├── run_pipeline_command.md/
├── README.md
├── Results/
```

Initially, a central folder for the project (for example, named DockerProject) is created, which includes the main Python script (such as tENsemble.py), input data files (features, train, and test), the Dockerfile, the README.md file, and auxiliary files and supplementary documentation.

The main Python script (with the .py extension, for example tENsemble.py) constitutes the computational core (Core Logic) of the project and represents the main model logic. All processing and analysis steps are performed based on this script, and it implements the computational workflows of the project.

The input data files include feature files that are extracted from mutation and gene expression datasets related to prostate cancer.

The training and test dataset files (train and test) are used for model training and evaluation.

The Dockerfile defines the execution environment and software dependencies of the project and enables reproducible execution independent of the operating system.

---

## 5. Prerequisites

- **Operating System:** Windows, macOS, or Linux  
- **Docker Desktop:** Required  
  - https://www.docker.com/products/docker-desktop  

Verify Docker installation:

```bash
docker version
```

Ensure Docker daemon is running.

---

## 6. Building the Docker Image

Navigate to the main project folder (DockerProject) and run:

```bash
docker build -t tensemble:1.0 .
```
Ensure Docker daemon is running.

The Docker image, named Docker Image_tENsemble_v1.0.tar, is available at the following link: https://drive.google.com/drive/folders/1P6DV-OGnNaDNySHGt6Bx9lpk8LaWdWpH?usp=sharing

---

## 7. Running the Pipeline (Container Execution)

Execute the full pipeline:

```bash
docker run --rm -it \
-v /path/to/DockerProject:/app \
tensemble:1.0 \
python /app/tensemble.py \
--features_file /app/Final_Features.csv \
--train_neg /app/gene_list_negative_Training-Data.txt \
--train_pos /app/gene_list_positive_Training-Data.txt \
--test /app/Homo_sapiens.gene_info-Testing-Data.txt \
--output_file /app/Results \
--scaler MinMax \
--metric f1 \
--cv 3 \
--cv_repeats 16

```
Note: Replace <PATH_TO_PROJECT_ROOT> with the absolute path to your project folder.

---

## 8. Key Parameters

Parameter	Description
cv = 3	Number of Cross-Validation folds
cv_repeats = 16	Number of independent repeated validations
Total runs per classifier	3 × 16 = 48 (~50 runs)

Using 3 folds (instead of the more common 5 or 10) reduces computational cost considering the limited number of labeled samples. Repeating Cross-Validation compensates for variance reduction.

---

## 9. Outputs

After execution, output CSV files will be saved in the DockerProject/ folder, including:

Training and testing results for each classifier

Repeated Cross-Validation results

Final ensemble model outputs

---

## 10. Reproducibility

This project, using Docker:

Runs consistently across different operating systems

Can be easily shared and archived

Enables scientific reproducibility, further development, and publication

Docker images can be saved as .tar files and deployed on other systems

---


## 11. Conclusion

This pipeline provides a practical, standardized, and reproducible framework for analyzing prostate cancer data and identifying driver genes. The combination of Ensemble Learning, robust statistical validation, and Docker containerization makes this project a reliable tool for bioinformatics and biomedical researchers.

---

## 12. Notes

All dependencies are pre-installed in the Docker image.
