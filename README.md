# 🧬 Breast Cancer Detection using Deep Neural Networks  
### *(TensorFlow + Scikit-learn Implementation in Jupyter Notebook)*  

---

## 🚀 Overview
This project demonstrates how a **Deep Learning model** can be used to predict whether a breast tumor is **Malignant** or **Benign** using the **Breast Cancer Wisconsin dataset** from Scikit-learn.  

The notebook (`Cancer.ipynb`) provides a complete end-to-end workflow — from data preprocessing and model training to visualization and prediction — using **TensorFlow (Keras)**.

---

## 🩺 Features
✅ Interactive Jupyter Notebook implementation with clear step-by-step outputs.  
✅ Loads and explores the **Scikit-learn Breast Cancer dataset**.  
✅ Performs **data normalization** using `StandardScaler`.  
✅ Builds and trains a **fully connected neural network**.  
✅ Visualizes model **accuracy and loss** for training and validation sets.  
✅ Predicts tumor type (Malignant or Benign) from **custom user input**.  

---

## 🧩 Workflow

### 1. Dataset Loading
- Loads data using `sklearn.datasets.load_breast_cancer()`.
- Creates a **DataFrame** from the dataset for easy exploration and manipulation.

### 2. Data Preprocessing
- Separates features (`x`) and labels (`y`).
- Splits the dataset into **training (80%)** and **testing (20%)** subsets using `train_test_split`.
- Standardizes the feature set using `StandardScaler` to normalize all numerical inputs.

### 3. Model Architecture
The deep learning model is built using **Keras Sequential API**:

| Layer | Type | Units | Activation | Description |
|--------|------|--------|-------------|--------------|
| 1 | Flatten | — | — | Converts 30-dimensional feature input into a 1D array |
| 2 | Dense | 20 | ReLU | Hidden layer for non-linear feature transformation |
| 3 | Dense | 2 | Sigmoid | Output layer for binary classification |

---

## ⚙️ Model Compilation

The model uses:
```python
optimizer = 'adam'
loss = 'sparse_categorical_crossentropy'
metrics = ['accuracy']
```
- Adam Optimizer: Adaptive gradient descent for stable convergence.
- Sparse Categorical Crossentropy: Appropriate for integer labels (0 = Malignant, 1 = Benign).
- Accuracy Metric: To monitor training progress.

---

## 🧠 Model Training

The model is trained using:
```python
history = model.fit(x_train_std, y_train, validation_split=0.1, epochs=10)
```
- 10 epochs for balanced learning speed and accuracy.
- Tracks training accuracy/loss and validation accuracy/loss for every epoch.

---

## 📊 Visualization

Using Matplotlib, two plots are displayed:
- Accuracy Curve: Training vs Validation accuracy over epochs.
- Loss Curve: Training vs Validation loss trends.
These plots help assess model generalization and detect overfitting.

---

## 📈 Model Evaluation

After training:
```python
loss, accuracy = model.evaluate(x_test_std, y_test)
```
- Evaluates model on unseen test data.
- Typical accuracy range: 95%–98%.

---

## 🔍 Prediction Example

### 1️⃣ Prediction on Test Set
```python
y_pred = model.predict(x_test_std)
y_pred_labels = [np.argmax(i) for i in y_pred]
```

### 2️⃣ Custom Input Prediction
Predicts tumor type for a new patient’s measurements:
```python
input_data = (11.76,21.6,74.72,427.9,0.08637,0.04966,0.01657,0.01115,0.1495,0.05888,
              0.4062,1.21,2.635,28.47,0.005857,0.009758,0.01168,0.007445,0.02406,0.001769,
              12.98,25.72,82.98,516.5,0.1085,0.08615,0.05523,0.03715,0.2433,0.06563)

input_data_std = scaler.transform(input_data_reshaped)
prediction = model.predict(input_data_std)
```

Output Example:
```bash
[[0.002, 0.998]]
Prediction Label: [1]
The tumor is Benign
```

---
## 🧰 Tech Stack

| Component                | Library            |
| ------------------------ | ------------------ |
| **Programming Language** | Python             |
| **Notebook Environment** | Jupyter Notebook   |
| **Data Handling**        | NumPy, Pandas      |
| **Machine Learning**     | Scikit-learn       |
| **Deep Learning**        | TensorFlow / Keras |
| **Visualization**        | Matplotlib         |

---

## ⚙️ Installation & Setup
### 1️⃣ Clone the Repository
```bash
git clone https://github.com/AlenKJ01/Breast-cancer-prediction.git
cd breast-cancer-prediction
```

### 2️⃣ Create a Virtual Environment
```bash
python -m venv venv
source venv/bin/activate    # Mac/Linux
venv\Scripts\activate       # Windows
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Launch Jupyter Notebook
```bash
jupyter notebook
```

Then open cancer.ipynb and run all cells.
