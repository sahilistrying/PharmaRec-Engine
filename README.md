# 💊 PharmaRec-Engine: Weighted Similarity Recommendation System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Gensim](https://img.shields.io/badge/Gensim-Word2Vec-orange?style=for-the-badge)](https://radimrehurek.com/gensim/)
[![Scikit-Learn](https://img.shields.io/badge/sklearn-Similarity-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

> *"A robust recommendation engine that solves the Cold Start problem in pharmaceutical matching."*

---

## 🔗 Project Context
This repository serves as the **algorithmic testbed** for my larger healthcare ecosystem. 

While building **[VitalSense-AI](https://github.com/sahilistrying/VitalSense-AI)**, I realized that standard filtering wasn't accurate enough for generic medicine matching. I created **PharmaRec** as a standalone research project to isolate and perfect the **Word2Vec + Weighted Cosine Similarity** logic before integrating similar concepts into the main application.

---

## 👨‍💻 Developer's Note
I designed **PharmaRec** to solve the "Zero-Shot" problem. By engineering a weighted similarity algorithm, the system prioritizes chemical composition (Salt) over brand names, ensuring that cheaper, generic alternatives are recommended accurately.

---

## ⚙️ How It Works (The Algorithm)
1.  **Vectorization:** Uses Word2Vec to convert medical terms into 100-dimensional vector spaces.
2.  **Weighted Fusion:** Assigns domain-specific weights (Salt > Dosage > Brand).
3.  **Inference:** Calculates similarity scores to rank alternatives.

## 🚀 Usage

    git clone https://github.com/sahilistrying/PharmaRec-Engine.git
    pip install -r requirements.txt

Run `notebooks/demo.py` to see the recommendation logic in action.

---
<p align="center"><i>Built by Sahil. The recommendation logic behind the VitalSense ecosystem.</i></p>
