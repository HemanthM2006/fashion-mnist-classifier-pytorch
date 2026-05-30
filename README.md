# 👕 Fashion-MNIST Classifier using PyTorch

### My Third Deep Learning Project using PyTorch

A Deep Learning project that classifies clothing items from the **Fashion-MNIST dataset** using a **Feedforward Neural Network implemented from scratch in PyTorch**.

This project was built to strengthen my understanding of:

* Artificial Neural Networks (ANNs)
* Image Classification
* Forward Propagation
* Backpropagation
* Loss Functions
* Optimizers
* Model Evaluation
* Error Analysis
* Deep Learning Training Workflow

After completing Handwritten Digit Recognition on MNIST, I wanted to work on a more challenging image classification problem. Fashion-MNIST contains clothing images that are significantly harder to classify because many classes look visually similar.

This project helped me understand the limitations of fully connected neural networks and why more advanced architectures such as Convolutional Neural Networks (CNNs) are widely used for image-related tasks.

---

# 🚀 Project Overview

The goal of this project is to classify grayscale clothing images into one of ten categories.

```text
(28 × 28 grayscale image) → Clothing Category
```

The neural network learns patterns from pixel values and predicts the most likely clothing class.

This project emphasizes:

* Deep learning workflow using PyTorch
* Image classification using neural networks
* Training and evaluation mechanics
* Visualization and model interpretation
* Error analysis and model limitations

---

# 🧠 Deep Learning Concepts Used

This project covers:

* PyTorch Tensors
* Dataset & DataLoader
* Feedforward Neural Networks
* Linear Layers
* ReLU Activation Function
* Forward Pass
* Backpropagation
* Mini-Batch Gradient Descent
* Adam Optimizer
* CrossEntropyLoss
* Model Evaluation
* Accuracy Calculation
* Loss Visualization
* Wrong Prediction Analysis
* Model Saving

---

# 📊 Dataset

The project uses the **Fashion-MNIST dataset**.

Dataset details:

| Property        | Value                  |
| --------------- | ---------------------- |
| Training Images | 60,000                 |
| Test Images     | 10,000                 |
| Image Size      | 28 × 28                |
| Classes         | 10 Clothing Categories |
| Image Type      | Grayscale              |

The 10 classes are:

```text
T-shirt/top
Trouser
Pullover
Dress
Coat
Sandal
Shirt
Sneaker
Bag
Ankle boot
```

---

# ⚙️ Data Processing

### 🔹 Tensor Conversion

Images are converted into PyTorch tensors using:

```python
transforms.ToTensor()
```

Pixel values are normalized from:

```text
0–255 → 0–1
```

This improves training stability and learning efficiency.

---

# 🧠 Neural Network Architecture

The model architecture:

```text
784 → 256 → 128 → 64 → 10
```

Where:

| Layer | Description                   |
| ----- | ----------------------------- |
| 784   | Flattened image input (28×28) |
| 256   | Hidden layer                  |
| 128   | Hidden layer                  |
| 64    | Hidden layer                  |
| 10    | Output classes                |

The final layer produces scores (logits) for each clothing category.

The class with the highest score becomes the prediction.

---

# ⚡ Activation Function

The project uses the **ReLU activation function**:

```text
f(x) = max(0, x)
```

ReLU introduces non-linearity and allows the network to learn complex patterns from clothing images.

---

# 📉 Loss Function

The model uses:

```python
nn.CrossEntropyLoss()
```

CrossEntropyLoss is widely used for multi-class classification problems because it:

* Converts logits into probabilities internally
* Penalizes incorrect predictions
* Rewards confident correct predictions

---

# ⚙️ Optimizer

The project uses the **Adam Optimizer**:

```python
torch.optim.Adam()
```

with:

```python
learning_rate = 0.001
```

Adam updates network weights efficiently during training.

---

# 🔄 Training Process

Training pipeline:

```text
Input Images
↓
Forward Pass
↓
Loss Calculation
↓
Backpropagation
↓
Weight Update
↓
Repeat
```

The network is trained using mini-batch gradient descent.

---

# 📈 Training Results

Final training results:

```text
Epoch [1/5], Loss: 0.5533
Epoch [2/5], Loss: 0.3773
Epoch [3/5], Loss: 0.3357
Epoch [4/5], Loss: 0.3154
Epoch [5/5], Loss: 0.2938
```

Final model performance:

```text
Test Accuracy: 86.57%
Training Time: 25.98 seconds
```

The steadily decreasing loss indicates successful learning throughout training.

---

# 📊 Visualizations

The project includes:

* Training Loss Graph
* Sample Prediction Visualization
* Wrong Prediction Analysis
* Fashion Item Display

These visualizations help understand:

* Learning progress
* Model performance
* Common classification mistakes

---

# 🔍 Wrong Prediction Analysis

Incorrect predictions were collected and visualized.

Common mistakes included:

```text
Coat ↔ Pullover
Shirt ↔ Coat
Pullover ↔ Shirt
Sneaker ↔ Ankle boot
```

These categories often have similar visual features, making them difficult for a fully connected neural network to distinguish.

This analysis helped reveal the limitations of traditional ANNs for image classification tasks.

---

# 💾 Model Saving

The trained model is saved using:

```python
torch.save(model.state_dict(), "fashion_mnist_model.pth")
```

This allows the trained weights to be reused later without retraining.

---

# 📂 Project Structure

```text
fashion-mnist-classifier
│
├── train.ipynb
├── fashion_mnist_model.pth
├── README.md
└── data/
```

---

# 🎯 Key Learning Outcomes

Through this project, I learned:

* How image classification works using neural networks
* How mini-batch gradient descent is implemented in PyTorch
* How backpropagation updates model weights
* How to train and evaluate image classification models
* How to visualize training progress
* How to analyze incorrect predictions
* Why image datasets are more challenging than tabular datasets
* The limitations of fully connected neural networks for image tasks

Most importantly, this project strengthened my understanding of neural networks and prepared me for learning Convolutional Neural Networks (CNNs).

---

# 📌 Future Improvements

Possible future extensions:

* Convolutional Neural Networks (CNNs)
* Batch Normalization
* Hyperparameter Tuning
* Learning Rate Scheduling
* Data Augmentation
* GPU/CUDA Acceleration
* ANN vs CNN Performance Comparison

---

# 🌱 Continuing My Deep Learning Journey

This project represents another important step in my Deep Learning journey.

Compared to MNIST Digit Recognition, Fashion-MNIST was significantly more challenging and demonstrated the need for more advanced architectures designed specifically for image data.

My next goal is to learn and build projects using:

* Convolutional Neural Networks (CNNs)
* Computer Vision
* Transfer Learning
* Transformers
* Large Language Models (LLMs)
* Generative AI

This project is another milestone on that journey.

---

# 👨‍💻 Built By

**Hemanth M**

Computer Science Student | Machine Learning Enthusiast
