#!/usr/bin/env python3
#-*- coding: utf-8 -*-

import numpy as np

class GradientDescent():
    """Descente de gradient avec régularisation optionnelle.

    Parameters
    ----------
    regularize : bool
        Si True, la régularisation L2 est utilisée.
    bias : bool
        Si True, une colonne de biais (constante 1) est ajoutée aux features.
    alpha : float > 0
        Pas d'apprentissage utilisé lors de la mise à jour des paramètres.

    Attributes
    ----------
    parameters_ : 2d sequence of float
        Paramètres estimés par fit (une colonne). Disponible uniquement après
        l'appel à fit.
    cost_history_ : list of float
        Valeur de la fonction de coût à chaque itération. Disponible
        uniquement après l'appel à fit.
    """

    def __init__(self, regularize=True, bias=True, alpha=3e-9):
        self.regularize = regularize
        self.bias = bias
        self.alpha = alpha

        # ✅ raise au lieu de print : le programme s'arrête si alpha est faux
        if self.alpha <= 0:
            raise ValueError('Alpha parameter must be > 0. Here {}.'.format(alpha))

        if regularize:
            self.epsilon = 1e-10
        else:
            self.epsilon = 1e-5

    def _add_bias(self, features):
        """Ajoute une colonne de 1 (biais) aux features.

        Parameters
        ----------
        features : 2d sequence of float
            Les variables d'entrée.

        Returns
        -------
        features : 2d sequence of float
            Les variables d'entrée avec une colonne de 1 en plus.
        """
        intercept = np.ones(features.shape[0])
        return np.column_stack([features, intercept])

    def hypothesis(self, x, theta):
        """Modèle linéaire : prédictions = x @ theta."""
        return np.dot(x, theta)

    def costFunction(self, yhat, y):
        """Fonction de coût (erreur quadratique)."""
        return np.square(yhat - y).sum() / (2 * y.shape[0])

    def regCostFunction(self, yhat, y, lmb, theta):
        """Fonction de coût régularisée."""
        return self.costFunction(yhat, y) + lmb / (2 * y.shape[0]) * np.square(theta).sum()

    def gradients(self, yhat, y, x):
        """Gradient de la fonction de coût, de dimension (x.shape[1], 1)."""
        return (((yhat - y) * x).sum(axis=0) / x.shape[0]).reshape(x.shape[1], 1)

    def regGradients(self, yhat, y, x, lmb, theta):
        """Gradient de la fonction de coût régularisée."""
        return self.gradients(yhat, y, x) + lmb / x.shape[0] * theta

    def updateParameters(self, parameters, grads, alpha):
        """Mise à jour des paramètres : theta <- theta - alpha * grads."""
        return parameters - alpha * grads

    def testCostFct(self, yhat, y, prevCostFct, epsilon):
        """Teste l'évolution de la fonction de coût.

        Returns
        -------
        test : bool
            True = continuer la descente de gradient.
        """
        return np.abs(self.costFunction(yhat, y) - prevCostFct) >= epsilon * prevCostFct

    def testRegCostFct(self, yhat, y, lmb, theta, prevCostFct, epsilon):
        """Idem testCostFct, avec la fonction de coût régularisée."""
        return np.abs(self.regCostFunction(yhat, y, lmb, theta) - prevCostFct) >= epsilon * prevCostFct

    def _classic_fit(self, features, target, parameters, predictions):
        """Boucle de descente de gradient sans régularisation.

        Parameters
        ----------
        features : 2d sequence of float
            Les variables d'entrée (biais compris).
        target : 2d sequence of float
            Les cibles associées.
        parameters : 2d sequence of float
            Estimation initiale des paramètres.
        predictions : 2d sequence of float
            Prédictions associées à parameters.

        Returns
        -------
        parameters : 2d sequence of float
            Les paramètres estimés.
        """
        costFct = 0
        count = 0
        self.cost_history_ = []

        while self.testCostFct(predictions, target, costFct, self.epsilon):
            count += 1
            costFct = self.costFunction(predictions, target)
            grads = self.gradients(predictions, target, features)
            parameters = self.updateParameters(parameters, grads, self.alpha)
            predictions = self.hypothesis(features, parameters)
            if count % 1000 == 0:
                print('%3i : cost function = {}'.format(costFct) % count)
            self.cost_history_.append(costFct)
        print("\nFinish: {} steps, cost function = {}".format(count, costFct))

        return parameters

    def _regularize_fit(self, features, target, parameters, predictions):
        """Boucle de descente de gradient avec régularisation.

        Returns
        -------
        parameters : 2d sequence of float
            Les paramètres estimés.
        """
        m = target.shape[0]
        lmb = (m * 0.2) / self.alpha
        costFct = 0
        count = 0
        self.cost_history_ = []

        while self.testRegCostFct(predictions, target, lmb, parameters, costFct, self.epsilon):
            count += 1
            costFct = self.regCostFunction(predictions, target, lmb, parameters)
            grads = self.regGradients(predictions, target, features, lmb, parameters)
            parameters = self.updateParameters(parameters, grads, self.alpha)
            predictions = self.hypothesis(features, parameters)
            if count % 10 == 0:
                print('%3i : cost function = {}'.format(costFct) % count)
            self.cost_history_.append(costFct)
        print("\nFinish: {} steps, cost function = {}".format(count, costFct))

        return parameters

    def fit(self, features, label, parameters=None):
        """Calcule les paramètres optimaux par descente de gradient.

        Parameters
        ----------
        features : 2d sequence of float
            Les variables d'entrée.
        label : 2d sequence of float
            Les cibles associées.
        parameters : 2d sequence of float, optional
            Estimation initiale des paramètres. Si None, tirage aléatoire.
        """
        if self.bias:
            features = self._add_bias(features)

        if parameters is None:
            n = features.shape[1]
            parameters = np.random.rand(n, 1)

        predictions = self.hypothesis(features, parameters)

        if self.regularize:
            self.parameters_ = self._regularize_fit(features, label, parameters, predictions)
        else:
            self.parameters_ = self._classic_fit(features, label, parameters, predictions)

    def predict(self, new_features):
        """Prédit les labels de nouvelles données.

        Parameters
        ----------
        new_features : 2d sequence of float
            Les variables d'entrée.

        Returns
        -------
        predicted_labels : 2d sequence of float
            Les labels prédits.
        """
        if self.bias:
            new_features = self._add_bias(new_features)
        return self.hypothesis(new_features, self.parameters_)