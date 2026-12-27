"""Étape 5a. Le même réseau avec scikit-learn, et une régression linéaire pour comparer."""
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from donnees import X, phi, ent, test, mY, sY, rmse

y = phi.ravel()

lineaire = LinearRegression()
lineaire.fit(X[ent], y[ent])
prevu_lineaire = lineaire.predict(X[test])

modele = MLPRegressor(hidden_layer_sizes=(16,), activation="tanh", solver="sgd", momentum=0, alpha=0,
                      learning_rate_init=0.1, batch_size=32, max_iter=200, random_state=0)
reseau = make_pipeline(StandardScaler(), modele)
reseau.fit(X[ent], (y[ent] - mY) / sY)
prevu_reseau = reseau.predict(X[test]) * sY + mY

if __name__ == "__main__":
    print(f"scikit-learn : linéaire {rmse(prevu_lineaire):.2f}°, réseau {rmse(prevu_reseau):.2f}°")
    print(f"arrêt après {modele.n_iter_} époques")
