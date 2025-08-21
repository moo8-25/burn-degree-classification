# Burn Degree Classification

This project classifies burn injuries into three categories: **1st-degree, 2nd-degree, and 3rd-degree burns** using deep learning.  
It uses transfer learning with a pretrained **Xception** model and a dataset of burn images.

---

## 📂 Project Structure
```
burn-degree-classification/
├── notebooks/
│   └── burn_degree_classification.ipynb   # Jupyter notebook with training & evaluation
├── src/
│   └── burn_classifier.py                           # Model code
├── data/
│   └── burn_dataset/                      # Dataset (not included in repo)
├── requirements.txt                       # Dependencies
├── .gitignore
└── README.md
```

---

## 🚀 Features
- Burn classification into 3 categories (1st, 2nd, 3rd degree).  
- Pretrained **Xception** model with fine-tuning.  
- End-to-end pipeline: data preprocessing, training, and evaluation.  

---

## ⚙️ Installation
Clone the repository:
```bash
git clone https://github.com/moo8-25/burn-degree-classification.git
cd burn-degree-classification
```

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## ▶️ Usage
1. Place dataset inside the `data/` folder. Expected format:
   ```
   data/burn_dataset/
   ├── 1st_degree/
   ├── 2nd_degree/
   └── 3rd_degree/
   ```

2. Run the notebook:
   ```bash
   jupyter notebook notebooks/burn_degree_classification.ipynb
   ```

3. Or train from script:
   ```bash
   python src/model.py
   ```

---

## 📊 Results
- Accuracy: *to be updated after training*  
- Evaluation metrics and plots are available in the notebook.  


