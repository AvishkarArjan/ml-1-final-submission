import numpy as np
from base_class import BaseMLModel


class Model(BaseMLModel):

    def __init__(self, hidden_dim=128, lr=0.01, epochs=200):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.epochs = epochs
        self.fitted = False

        self.acc = []
        self.losss =[]

    def _relu(self, z):
        return np.maximum(0, z)
    
    def _sigmoid(self, x):
        return(1/(1 + np.exp(-x)))

    def _softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _init_weights(self, m, n):
        li =[]
        for i in range(m * n):
            li.append(np.random.randn())
        return(np.array(li).reshape(m, n))

    # mse
    def _mse_loss(self, out, Y, N):
        s =(np.square(out-Y))
        s = np.sum(s)/N
        return(s)

    def _cross_entropy(self, probs, y):
        eps = 1e-9
        return -np.sum(y * np.log(probs + eps))

    def _forward(self, x, w1, b1, w2, b2):
        # Hidden layer
        z1 = x.dot(w1) + b1          # (1, hidden_dim)
        a1 = self._sigmoid(z1)

        # Output layer
        z2 = a1.dot(w2) + b2         # (1, num_classes)
        a2 = self._softmax(z2)

        return a2

    def _back_prop(self, x, y, w1, b1, w2, b2, alpha):
        z1 = x.dot(w1) + b1
        a1 = self._sigmoid(z1)

        z2 = a1.dot(w2) + b2
        a2 = self._softmax(z2)

        # Softmax + Cross-Entropy
        d2 = a2 - y                  # (1, num_classes)

        # Gradients
        w2_adj = a1.T.dot(d2)        # (hidden_dim, num_classes)
        b2_adj = np.sum(d2, axis=0, keepdims=True)

        d1 = (d2.dot(w2.T)) * a1 * (1 - a1)   # (1, hidden_dim)

        w1_adj = x.T.dot(d1)          # (n_features, hidden_dim)
        b1_adj = np.sum(d1, axis=0, keepdims=True)

        w1 -= alpha * w1_adj
        b1 -= alpha * b1_adj
        w2 -= alpha * w2_adj
        b2 -= alpha * b2_adj

        return w1, b1, w2, b2

    def fit(self, X: np.ndarray, y: np.ndarray):

        if not isinstance(X, np.ndarray) or not isinstance(y, np.ndarray):
            raise TypeError("X and y must be numpy arrays")


        self.n_samples, self.n_features = X.shape
        self.num_classes = 4


        # Class weights (imbalance handling)
        # class_counts = np.bincount(y)
        # self.class_weights = class_counts.max() / class_counts

        # Initialize weights
        self.W1 = self._init_weights(self.n_features, self.hidden_dim) 
        self.b1 = np.zeros((1, self.hidden_dim))
        self.W2 = self._init_weights(self.hidden_dim, self.num_classes) 
        self.b2 = np.zeros((1, self.num_classes))

        

        # Training loop
        for j in range(self.epochs):
            l =[]
            correct = 0
            for i in range(len(X)):
                xi = X[i].reshape(1, -1)      # (1, 513)
                yi = y[i].reshape(1, -1)      # (1, num_classes)

                out = self._forward(xi, self.W1, self.b1, self.W2, self.b2)
                l.append((self._cross_entropy(out, y[i])))
                self.W1, self.b1,  self.W2, self.b2 = self._back_prop(xi, yi, self.W1, self.b1, self.W2, self.b2, self.lr)


                pred = np.argmax(out, axis=1)
                true = np.argmax(y[i])

                if pred == true:
                    correct += 1

            accuracy = correct / len(X)

            e = j+1
            if e%10 == 0:
                print("epochs:", j + 1, "======== acc:", accuracy) 
            self.acc.append(accuracy)
            self.losss.append(sum(l)/len(X))

        self.fitted = True
        return self
        
        # return(self.acc, self.losss, w1, w2)

        

    def predict(self, X: np.ndarray) -> np.ndarray:

        probs = self._forward(X, self.W1, self.b1,  self. W2, self.b2)

        return np.argmax(probs, axis=1)
