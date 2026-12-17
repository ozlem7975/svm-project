"""NumPy ile sıfırdan doğrusal SVM (hinge loss + L2 düzenlileştirme, gradyan inişi).

Amaç fonksiyonu:   J(w, b) = 1/2 ||w||^2  +  C * (1/n) * sum_i  s_i * max(0, 1 - y_i (w.x_i + b))
Burada y_i ∈ {-1, +1}, s_i sınıf ağırlığıdır (dengesiz veri için).
"""
import numpy as np


class LinearSVMScratch:
    def __init__(self, lr=0.1, C=1.0, epochs=1000):
        self.lr, self.C, self.epochs = lr, C, epochs
        self.w, self.b = None, 0.0

    def fit(self, X, y):
        y_ = np.where(np.asarray(y) <= 0, -1, 1)
        n, d = X.shape
        self.w, self.b = np.zeros(d), 0.0
        # sınıf ağırlıkları (sklearn'deki class_weight="balanced" ile aynı mantık)
        sw = np.where(y_ == 1, n / (2 * (y_ == 1).sum()), n / (2 * (y_ == -1).sum()))
        for _ in range(self.epochs):
            margin = y_ * (X @ self.w + self.b)
            m = margin < 1                        # marjini ihlal eden örnekler
            grad_w = self.w - self.C * ((sw[m] * y_[m])[:, None] * X[m]).sum(axis=0) / n
            grad_b = -self.C * (sw[m] * y_[m]).sum() / n
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
