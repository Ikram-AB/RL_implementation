"""Tests unitaires du package gradient."""
import numpy as np
import pytest

from gradient import GradientDescent


def test_alpha_negatif():
    """Un alpha <= 0 doit lever une ValueError."""
    with pytest.raises(ValueError):
        GradientDescent(alpha=-1.0)


def test_penalty_inconnue():
    """Une pénalité inconnue doit lever une ValueError."""
    with pytest.raises(ValueError):
        GradientDescent(penalty='autre')


# jeu de données jouet
FEATURES = np.array([[0.0], [1.0], [2.0], [3.0]])
LABELS = 2.0 * FEATURES


def test_biais():
    """Avec bias=True, il y a un paramètre de plus que de features."""
    model = GradientDescent(regularize=False, bias=True, alpha=0.1)
    model.fit(FEATURES, LABELS)
    assert model.parameters_.shape == (2, 1)
    np.testing.assert_allclose(model.parameters_[-1, 0], 0.0, atol=1e-2)


def test_regression_lineaire_simple():
    """Sur y = 2x, la pente estimée doit être proche de 2."""
    model = GradientDescent(regularize=False, alpha=0.1)
    model.fit(FEATURES, LABELS)
    np.testing.assert_allclose(model.parameters_, [[2.], [0.]], atol=1e-2)


def test_predict():
    """predict renvoie bien x @ theta après l'entraînement."""
    model = GradientDescent(regularize=False, alpha=0.1)
    model.fit(FEATURES, LABELS)
    np.testing.assert_allclose(model.predict(np.array([[4.]])), [[8.]], atol=1e-1)


def test_score_parfait():
    """Si les prédictions sont exactes, le R² vaut 1."""
    model = GradientDescent()
    y = np.array([3.0, 5.0, 7.0])
    assert model.score(y, y) == pytest.approx(1.0)


def test_score_exemple():
    """Exemple calculé à la main : R² = 0.9375."""
    model = GradientDescent()
    r2 = model.score(np.array([3, 5, 7]), np.array([2.5, 5, 7.5]))
    assert r2 == pytest.approx(0.9375)