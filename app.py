# ====================================================
# Import Libraries
# ====================================================
import os
import requests
import zipfile
import numpy as np
import pandas as pd
import tensorflow as tf
from tqdm import tqdm  # progress bar for downloads
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ====================================================
# Load Dataset
# ====================================================
data = pd.read_csv("news.csv")
print(data.head())  # Show first 5 rows

# Drop unnecessary column
data = data.drop(["Unnamed: 0"], axis=1)
print(data.head(5))


# ====================================================
# Encode Labels
# ====================================================
le = preprocessing.LabelEncoder()
le.fit(data['label'])
data['label'] = le.transform(data['label'])


# ====================================================
# Define Parameters
# ====================================================
embedding_dim = 50       # Dimension of GloVe embeddings
max_length = 54          # Max sequence length
padding_type = 'post'    # Padding style
trunc_type = 'post'      # Truncation style
oov_tok = "<OOV>"        # Out-of-vocabulary token
training_size = 3000     # Number of samples to use for training
test_portion = 0.1       # Portion of data for testing


# ====================================================
# Prepare Data (Titles & Labels)
# ====================================================
title, text, labels = [], [], []

for x in range(training_size):
    title.append(data['title'][x])
    text.append(data['text'][x])
    labels.append(data['label'][x])

# Tokenize titles
tokenizer1 = Tokenizer()
tokenizer1.fit_on_texts(title)
word_index1 = tokenizer1.word_index
vocab_size1 = len(word_index1)

# Convert titles to sequences & pad them
sequences1 = tokenizer1.texts_to_sequences(title)
padded1 = pad_sequences(sequences1, padding=padding_type, truncating=trunc_type)

# Train-test split
split = int(test_portion * training_size)
training_sequences1 = np.array(padded1[split:training_size])
test_sequences1 = np.array(padded1[0:split])
training_labels = labels[split:training_size]
test_labels = labels[0:split]


# ====================================================
# Download & Extract GloVe Embeddings
# ====================================================
url = "https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip"
local_filename = "glove.6B.zip"

print("Downloading GloVe embeddings...")

response = requests.get(url, stream=True)
total_size = int(response.headers.get('content-length', 0))
block_size = 1024  # 1 KB

# Download with progress bar
with open(local_filename, "wb") as file, tqdm(
    desc=local_filename,
    total=total_size,
    unit='iB',
    unit_scale=True,
    unit_divisor=1024,
) as bar:
    for data_chunk in response.iter_content(block_size):
        file.write(data_chunk)
        bar.update(len(data_chunk))

print("Download completed!")

# Extract the zip
print("Unzipping the file...")
with zipfile.ZipFile(local_filename, "r") as zip_ref:
    zip_ref.extractall(".")
print("Unzip completed!")


# ====================================================
# Prepare Embedding Matrix
# ====================================================
embedding_index = {}
with open('glove.6B.50d.txt', 'r', encoding='utf-8') as f:
    for line in f:
        values = line.split()
        word = values[0]
        coefs = np.asarray(values[1:], dtype='float32')
        embedding_index[word] = coefs

embedding_matrix = np.zeros((vocab_size1 + 1, embedding_dim))

for word, i in word_index1.items():
    if i < vocab_size1:
        embedding_vector = embedding_index.get(word)
        if embedding_vector is not None:
            embedding_matrix[i] = embedding_vector


# ====================================================
# Build Model
# ====================================================
model = tf.keras.Sequential([
    tf.keras.layers.Embedding(
        vocab_size1 + 1,
        embedding_dim,
        input_length=max_length,
        weights=[embedding_matrix],
        trainable=False
    ),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Conv1D(64, 5, activation='relu'),
    tf.keras.layers.MaxPooling1D(pool_size=4),
    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# Print model summary for plain Python
model.summary(print_fn=lambda x: print(x))


# ====================================================
# Train Model
# ====================================================
history = model.fit(
    training_sequences1,
    np.array(training_labels),
    epochs=50,
    validation_data=(test_sequences1, np.array(test_labels)),
    verbose=2
)

# Print training history
print("\nTraining History:")
for key in history.history:
    print(f"{key}: {history.history[key]}")


# ====================================================
# Test Prediction
# ====================================================
X = "Karry to go to France in gesture of sympathy"

# Convert text to sequence
sequences = tokenizer1.texts_to_sequences([X])
sequences = pad_sequences(sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)

# Predict and print the result
prediction = model.predict(sequences, verbose=0)[0][0]
print(f"Prediction score: {prediction:.4f}")  # Raw probability

if prediction >= 0.5:
    print("This news is True")
else:
    print("This news is False")
