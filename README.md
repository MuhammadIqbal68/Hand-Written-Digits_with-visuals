# Handwritten Digit Neural Network

An interactive handwritten digit recognition project built with NumPy, scikit-learn, and vanilla JavaScript.

The project trains a fully connected neural network on the scikit-learn digits dataset, exports the trained weights and training snapshots, and opens an interactive visualization in the browser.

## Features

- Recognizes handwritten digits from 0 to 9
- Uses a custom NumPy neural network implementation
- Trains with mini-batch gradient descent and the Adam optimizer
- Includes ReLU hidden layers and a softmax output layer
- Augments training data by shifting images in four directions
- Provides an interactive canvas for drawing and testing digits
- Visualizes neuron activations, network connections, predictions, weights, and training loss
- Includes held-out test samples and training replay

**Current exported model:** 96.4% accuracy on 360 held-out digits

## Demo

Running `main.py` trains the model, saves the exported values to `weights.js`, and opens `index.html` in the default browser.

The browser interface lets you:

- Draw any digit from 0 to 9
- View the predicted class and confidence scores
- Inspect neuron activations and output weights
- Replay the training process by epoch
- Browse held-out test samples
- View mistakes made by the trained model

## Model Architecture

```text
Input:   64 pixels (8 x 8 image)
Hidden:  32 neurons with ReLU
Hidden:  16 neurons with ReLU
Output:  10 neurons with Softmax
```

| Component | Implementation |
|---|---|
| Dataset | scikit-learn `load_digits` |
| Training split | 80% training, 20% testing |
| Optimizer | Adam |
| Learning rate | 0.003 |
| Batch size | 64 |
| Epochs | 45 |
| Loss | Cross-entropy |

## Tech Stack

- Python
- NumPy
- scikit-learn
- HTML
- CSS
- JavaScript
- Canvas API

## Project Structure

```text
ann/
|-- main.py       # Trains the model and launches the visualization
|-- data.py       # Loads and augments the digits dataset
|-- model.py      # Defines the neural network and forward pass
|-- train.py      # Implements backpropagation and Adam training
|-- index.html    # Interactive browser visualization
|-- weights.js    # Exported model weights and test data
`-- requirements.txt
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repository>.git
cd <your-repository>
```

### 2. Create and activate a virtual environment

**Windows**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS/Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Run the Project

```bash
python main.py
```

The script prints the held-out test accuracy and saves the model data to `weights.js`. It then opens `index.html` automatically.

You can also open `index.html` directly after `weights.js` has been generated.

## How It Works

1. The digits dataset is loaded and normalized from pixel values of 0-16 to 0-1.
2. The training set is split from the held-out test set.
3. Each training image is shifted up, down, left, and right for data augmentation.
4. The network performs forward propagation using ReLU and softmax activation.
5. Cross-entropy loss is calculated and gradients are computed through backpropagation.
6. Adam updates the weights and biases for 45 epochs.
7. The weights, epoch snapshots, predictions, and test data are exported to `weights.js`.
8. The JavaScript visualization reads that data and performs predictions in the browser.

## LinkedIn Post

```text
I built an interactive handwritten digit recognition project using Python and NumPy.

The model:
- Uses a 64 → 32 → 16 → 10 neural network
- Implements forward propagation and backpropagation
- Uses Adam optimization
- Applies data augmentation
- Achieves 96.4% accuracy on a held-out test set

I also created a browser-based visualization to explore predictions, confidence scores, neuron activations, weights, training loss, and mistakes.

This project helped me understand neural networks beyond using high-level libraries.

GitHub: <add your repository URL>
```

## Future Improvements

- Add a convolutional neural network
- Export the model and predictions as reusable JSON
- Add image upload support
- Improve mobile drawing support
- Add model comparison and evaluation metrics
- Deploy the visualization on GitHub Pages

## Author

Created as a hands-on project for learning artificial neural networks and interactive machine learning visualization.
