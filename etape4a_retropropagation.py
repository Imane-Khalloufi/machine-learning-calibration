"""Étape 4a. La rétropropagation sur un réseau de 2 neurones, vérifiée par différences finies.

    z = w1 x + b1,   h = tanh(z),   y_prevu = v . h + b2,   coût = (y_prevu - y)^2
"""
import numpy as np

x, y = 2.0, 1.0
w1, b1 = np.array([0.5, -0.5]), np.array([-0.5, 0.2])
v, b2 = np.array([1.0, 0.5]), 0.1


def cout_reseau(w1, b1, v, b2):
    return (v @ np.tanh(w1 * x + b1) + b2 - y) ** 2


z = w1 * x + b1
h = np.tanh(z)
y_prevu = v @ h + b2
cout = (y_prevu - y) ** 2

# De la sortie vers l'entrée.
d_y = 2 * (y_prevu - y)
d_v, d_b2 = d_y * h, d_y
d_z = (d_y * v) * (1 - h ** 2)
d_w1, d_b1 = d_z * x, d_z

eps = 1e-5
plus, moins = w1.copy(), w1.copy()
plus[0] += eps
moins[0] -= eps
approx = (cout_reseau(plus, b1, v, b2) - cout_reseau(moins, b1, v, b2)) / (2 * eps)
print(f"d cout / d w1[0] : rétropropagation {d_w1[0]:.6f}, différence finie {approx:.6f}")

pas = 0.1
nouveau = cout_reseau(w1 - pas * d_w1, b1 - pas * d_b1, v - pas * d_v, b2 - pas * d_b2)
print(f"coût avant {cout:.4f}, après un pas {nouveau:.4f}")
