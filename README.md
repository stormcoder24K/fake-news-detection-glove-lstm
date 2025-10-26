# 📌 Fake News Detection using GloVe Embeddings with CNN-LSTM Hybrid Model

## 📄 Abstract / Overview

This project implements a deep learning model for fake news classification using a **hybrid CNN + LSTM architecture**. We leverage **GloVe pre-trained word embeddings** to represent news titles, capturing both semantic meaning and word order.

Unlike classical machine learning approaches, this model combines convolutional layers (for local feature extraction) and recurrent layers (LSTM) (for temporal sequence modeling), achieving robust performance on text classification tasks.

---

## 🏗 Methodology

### Dataset
- News dataset (`news.csv`) with titles, text, and labels (True/False)

### Preprocessing
- Removed irrelevant columns (`Unnamed: 0`)
- Label encoding (True = 1, Fake = 0)
- Tokenization + padding of sequences
- Integrated GloVe embeddings (50d) as fixed word vectors

### Model Architecture
- Embedding layer initialized with GloVe matrix
- 1D Convolution + MaxPooling
- LSTM (64 units) for sequence learning
- Dense layer with sigmoid activation

### Training
- 50 epochs with binary cross-entropy loss
- Optimizer: Adam
- Early stopping via validation set

### Evaluation
- Accuracy + manual predictions

---

## 📊 Results

- Achieved **~90–92% accuracy** on validation data (depending on split)
- Model successfully distinguishes between true and fake news titles

### Example Prediction
```python
Input: "Karry to go to France in gesture of sympathy"
Output: Prediction score = 0.78 → This news is True
```

---

## 🔬 Reproducibility

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/fake-news-detection-glove-lstm.git
cd fake-news-detection-glove-lstm
```

### 2. Create Environment & Install Dependencies
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate    # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt
```

#### Dependencies (`requirements.txt`)
```text
numpy
pandas
scikit-learn
tensorflow
tqdm
requests
```

### 3. Run Training
```bash
python main.py
```

---

## 📈 Visualizations

- Accuracy & loss curves over 50 epochs
- Confusion matrix for validation predictions
- Embedding layer analysis (optional extension)

---

## 🚀 Future Work

- Extend to full text (not just titles) with hierarchical models
- Use transformer-based embeddings (BERT, DistilBERT) instead of GloVe
- Experiment with attention mechanisms
- Deploy as a web demo with Streamlit or FastAPI

---

## 📂 Project Structure
```text
fake-news-detection-glove-lstm/
├── data/
│   └── news.csv
├── models/
│   └── saved_model/
├── notebooks/
│   └── exploration.ipynb
├── main.py
├── requirements.txt
└── README.md
```

---

## 👤 Author

[Aarush C V]  
[aarushinc1@gmail.com]

## 🙏 Acknowledgments

- GloVe embeddings by Stanford NLP
- Dataset source: [https://drive.google.com/drive/folders/1izYmkSa8Tam9kfHLo3qdLIZZVCCQqVU_?usp=drive_link]
