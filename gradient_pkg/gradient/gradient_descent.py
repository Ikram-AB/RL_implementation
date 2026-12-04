#!/usr/bin/env python3
#-*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt


class GradientDescent():
    """Descente de gradient avec régularisation optionnelle.

    Parameters
    ----------
    regularize : bool
        Si True, une régularisation est utilisée (choisie avec penalty).
    bias : bool
        Si True, une colonne de biais (constante 1) est ajoutée aux features.
    alpha : float > 0
        Pas d'apprentissage utilisé lors de la mise à jour des paramètres.
    penalty : {'ridge', 'lasso', 'elasticnet'}
        Type de régularisation utilisé si regularize=True.
    lmb : float >= 0 or None
        Coefficient de pénalité lambda. Si None, il est calculé comme dans
        le TP1 : lmb = 0.2 * m / alpha.
    rho : float in [0, 1]
        Mélange pour Elastic Net (alpha du cours) : rho = 1 donne Ridge,
        rho = 0 donne Lasso.
    max_iter : int > 0
        Nombre maximal d'itérations (sécurité : avec Lasso, le coût peut
        osciller et ne jamais vérifier le critère d'arrêt).
    normalize : bool
        Si True, les features sont centrées-réduites dans fit (moyenne 0,
        écart-type 1), et la même transformation est appliquée dans predict.

    Attributes
    ----------
    parameters_ : 2d sequence of float
        Paramètres estimés par fit (une colonne). Disponible uniquement après
        l'appel à fit.
    cost_history_ : list of float
        Valeur de la fonction de coût à chaque itération. Disponible
        uniquement après l'appel à fit.
    mean_ : 1d sequence of float
        Moyenne de chaque feature sur les données d'entraînement (si
        normalize=True).
    std_ : 1d sequence of float
        Écart-type de chaque feature sur les données d'entraînement (si
        normalize=True).
    """

    def __init__(self, regularize=True, bias=True, alpha=3e-9,
                 penalty='ridge', lmb=None, rho=0.5, max_iter=100000,
                 normalize=False, verbose=False):
        self.regularize = regularize
        self.bias = bias
        self.alpha = alpha
        self.penalty = penalty
        self.lmb = lmb
        self.rho = rho
        self.max_iter = max_iter
        self.normalize = normalize
        self.verbose = verbose

        # alpha doit être strictement positif
        if self.alpha <= 0:
            raise ValueError('Alpha parameter must be > 0. Here {}.'.format(alpha))

        # penalty doit être une des trois méthodes connues
        if self.penalty not in ('ridge', 'lasso', 'elasticnet'):
            raise ValueError("penalty must be 'ridge', 'lasso' or 'elasticnet'. "
                             "Here {}.".format(penalty))

        # rho doit être entre 0 et 1
        if not 0 <= self.rho <= 1:
            raise ValueError('rho must be between 0 and 1. Here {}.'.format(rho))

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

    def _normalize(self, features):
        """Centre et réduit les features avec mean_ et std_.

        Pour chaque colonne j : x_j <- (x_j - moyenne_j) / ecart_type_j
        (cours, slide 135). mean_ et std_ sont calculés dans fit, sur les
        données d'entraînement uniquement.

        Parameters
        ----------
        features : 2d sequence of float
            Les variables d'entrée.

        Returns
        -------
        features : 2d sequence of float
            Les variables d'entrée centrées-réduites.
        """
        return (features - self.mean_) / self.std_

    def hypothesis(self, x, theta):
        """Modèle linéaire : prédictions = x @ theta."""
        return np.dot(x, theta)

    def costFunction(self, yhat, y):
        """Fonction de coût (erreur quadratique)."""
        return np.square(yhat - y).sum() / (2 * y.shape[0])

    def regCostFunction(self, yhat, y, lmb, theta):
        """Fonction de coût régularisée (Ridge)."""
        return self.costFunction(yhat, y) + lmb / (2 * y.shape[0]) * np.square(theta).sum()

    def gradients(self, yhat, y, x):
        """Gradient de la fonction de coût, de dimension (x.shape[1], 1)."""
        return (((yhat - y) * x).sum(axis=0) / x.shape[0]).reshape(x.shape[1], 1)

    def regGradients(self, yhat, y, x, lmb, theta):
        """Gradient de la fonction de coût régularisée (Ridge)."""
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
        """Idem testCostFct, avec la fonction de coût régularisée (Ridge)."""
        return np.abs(self.regCostFunction(yhat, y, lmb, theta) - prevCostFct) >= epsilon * prevCostFct

    # Lasso 

    def lassoCostFunction(self, yhat, y, lmb, theta):
        """Fonction de coût Lasso : coût + lmb/(2m) * somme des |theta|."""
        return self.costFunction(yhat, y) + lmb / (2 * y.shape[0]) * np.abs(theta).sum()

    def lassoGradients(self, yhat, y, x, lmb, theta):
        """Gradient Lasso : la dérivée de |theta| est le signe de theta."""
        return self.gradients(yhat, y, x) + lmb / (2 * x.shape[0]) * np.sign(theta)

    def testLassoCostFct(self, yhat, y, lmb, theta, prevCostFct, epsilon):
        """Idem testCostFct, avec la fonction de coût Lasso."""
        return np.abs(self.lassoCostFunction(yhat, y, lmb, theta) - prevCostFct) >= epsilon * prevCostFct

    # Elastic Net 

    def elasticCostFunction(self, yhat, y, lmb, theta, rho):
        """Fonction de coût Elastic Net.

        rho correspond au alpha du cours : rho = 1 donne Ridge,
        rho = 0 donne Lasso.

        Returns
        -------
        cost : float
            Un nombre qui mesure la qualité du modèle pour les paramètres
            actuels : l'erreur de prédiction plus la pénalité sur la taille
            des coefficients. Plus il est petit, meilleur est le modèle.
            Il est utilisé dans _regularize_fit : par le critère d'arrêt
            (testElasticCostFct) et pour remplir cost_history_ (tracé par plot).

        """
        
        penalite = (1 - rho) * np.abs(theta).sum() + rho * np.square(theta).sum()
        return self.costFunction(yhat, y) + lmb / (2 * y.shape[0]) * penalite

    def elasticGradients(self, yhat, y, x, lmb, theta, rho):
        """Gradient Elastic Net : mélange des gradients Lasso et Ridge."""
        return self.gradients(yhat, y, x) + lmb / x.shape[0] * ((1 - rho) / 2 * np.sign(theta) + rho * theta)

    def testElasticCostFct(self, yhat, y, lmb, theta, rho, prevCostFct, epsilon):
        """Idem testCostFct, avec la fonction de coût Elastic Net."""
        return np.abs(self.elasticCostFunction(yhat, y, lmb, theta, rho) - prevCostFct) >= epsilon * prevCostFct

    # Choix de la pénalité 

    def _penalized_cost(self, yhat, y, lmb, theta):
        """Coût régularisé correspondant à self.penalty."""
        if self.penalty == 'ridge':
            return self.regCostFunction(yhat, y, lmb, theta)
        elif self.penalty == 'lasso':
            return self.lassoCostFunction(yhat, y, lmb, theta)
        else:
            return self.elasticCostFunction(yhat, y, lmb, theta, self.rho)

    def _penalized_gradients(self, yhat, y, x, lmb, theta):
        """Gradient régularisé correspondant à self.penalty."""
        if self.penalty == 'ridge':
            return self.regGradients(yhat, y, x, lmb, theta)
        elif self.penalty == 'lasso':
            return self.lassoGradients(yhat, y, x, lmb, theta)
        else:
            return self.elasticGradients(yhat, y, x, lmb, theta, self.rho)

    def _penalized_test(self, yhat, y, lmb, theta, prevCostFct, epsilon):
        """Critère d'arrêt correspondant à self.penalty."""
        if self.penalty == 'ridge':
            return self.testRegCostFct(yhat, y, lmb, theta, prevCostFct, epsilon)
        elif self.penalty == 'lasso':
            return self.testLassoCostFct(yhat, y, lmb, theta, prevCostFct, epsilon)
        else:
            return self.testElasticCostFct(yhat, y, lmb, theta, self.rho, prevCostFct, epsilon)

    # Boucles de descente de gradient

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

        while (self.testCostFct(predictions, target, costFct, self.epsilon)
               and count < self.max_iter):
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

        La pénalité utilisée (ridge, lasso ou elasticnet) dépend de
        self.penalty.

        Returns
        -------
        parameters : 2d sequence of float
            Les paramètres estimés.
        """
        m = target.shape[0]
        if self.lmb is None:
            lmb = (m * 0.2) / self.alpha   # valeur du TP1
        else:
            lmb = self.lmb
        costFct = 0
        count = 0
        self.cost_history_ = []

        while (self._penalized_test(predictions, target, lmb, parameters, costFct, self.epsilon)
               and count < self.max_iter):
            count += 1
            costFct = self._penalized_cost(predictions, target, lmb, parameters)
            grads = self._penalized_gradients(predictions, target, features, lmb, parameters)
            parameters = self.updateParameters(parameters, grads, self.alpha)
            predictions = self.hypothesis(features, parameters)
            # Tous les 10 tours, on affiche le coût, pour suivre la descente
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
        if self.normalize:
            features = np.asarray(features, dtype=float)
            self.mean_ = features.mean(axis=0)
            self.std_ = features.std(axis=0)
            # une colonne constante a un écart-type nul : on évite de diviser par 0
            self.std_[self.std_ == 0] = 1.0
            features = self._normalize(features)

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
        if self.normalize:
            new_features = self._normalize(np.asarray(new_features, dtype=float))
        if self.bias:
            new_features = self._add_bias(new_features)
        return self.hypothesis(new_features, self.parameters_)

    def score(self, y_true, y_pred):
        """Calcule le coefficient de détermination R².

        Parameters
        ----------
        y_true : sequence of float
            Les sorties réelles.
        y_pred : sequence of float
            Les sorties prédites par le modèle.

        Returns
        -------
        r2 : float
            Le coefficient de détermination (1 = prédiction parfaite).
        """
        y_true = np.asarray(y_true).ravel()
        y_pred = np.asarray(y_pred).ravel()
        my = np.mean(y_true)
        SS_res = np.square(y_true - y_pred).sum()
        SS_tot = np.square(y_true - my).sum()
        return 1 - SS_res / SS_tot

    def plot(self, log_scale=False):
        """Trace la courbe de convergence de la fonction de coût.

        Parameters
        ----------
        log_scale : bool, optional
            Si True, l'axe vertical est en échelle logarithmique (utile quand
            le coût diminue très fortement au début).

        Raises
        ------
        RuntimeError
            Si fit n'a pas encore été appelé.
        """
        if not hasattr(self, 'cost_history_'):
            raise RuntimeError('Appelez fit avant plot.')

        plt.figure(figsize=(8, 5))
        plt.plot(range(1, len(self.cost_history_) + 1), self.cost_history_)
        plt.xlabel('Itération')
        plt.ylabel('Fonction de coût')
        if self.regularize:
            plt.title('Convergence de la descente de gradient ({})'.format(self.penalty))
        else:
            plt.title('Convergence de la descente de gradient (sans régularisation)')
        if log_scale:
            plt.yscale('log')
        plt.grid(True, alpha=0.3)
        plt.show()

    def plot_weights(self, feature_names=None, top=None):
        """Trace le poids (coefficient) de chaque variable d'entrée.

        Le biais n'est pas affiché. Les barres sont triées de la variable la
        plus influente (plus grand coefficient en valeur absolue) à la moins
        influente. Les poids ne sont comparables entre eux que si les
        variables ont la même échelle (normalize=True).

        Parameters
        ----------
        feature_names : sequence of str, optional
            Noms des variables, dans l'ordre des colonnes. Si None, les
            variables sont appelées x0, x1, ...
        top : int, optional
            Nombre de variables à afficher (les plus influentes). Si None,
            toutes les variables sont affichées.

        Raises
        ------
        RuntimeError
            Si fit n'a pas encore été appelé.
        """
        if not hasattr(self, 'parameters_'):
            raise RuntimeError('Appelez fit avant plot_weights.')

        weights = np.asarray(self.parameters_, dtype=float).ravel()
        if self.bias:
            weights = weights[:-1]   # le biais est le dernier paramètre

        if feature_names is None:
            feature_names = ['x{}'.format(j) for j in range(len(weights))]
        feature_names = np.asarray(feature_names)

        # tri par influence décroissante
        order = np.argsort(np.abs(weights))[::-1]
        if top is not None:
            order = order[:top]
        order = order[::-1]   # la plus influente en haut du graphique

        colors = ['tab:blue' if w >= 0 else 'tab:red' for w in weights[order]]
        plt.figure(figsize=(8, max(3, 0.3 * len(order))))
        plt.barh(feature_names[order], weights[order], color=colors)
        plt.axvline(0, color='black', linewidth=0.8)
        plt.xlabel('Poids (coefficient)')
        if self.regularize:
            plt.title('Poids des variables ({})'.format(self.penalty))
        else:
            plt.title('Poids des variables (sans régularisation)')
        plt.tight_layout()
        plt.show()