Documentation du package gradient
=================================

Ce package implémente une régression linéaire par descente de gradient,
avec une régularisation optionnelle : Ridge, Lasso ou Elastic Net.

Installation
------------

.. code-block:: bash

   pip install -e gradient_pkg

Utilisation
-----------

.. code-block:: python

   from gradient import GradientDescent

   model = GradientDescent(penalty='lasso', lmb=5, alpha=0.05, normalize=True)
   model.fit(X_train, y_train)
   predictions = model.predict(X_test)
   print(model.score(y_test, predictions))

La classe GradientDescent
-------------------------

.. autoclass:: gradient.GradientDescent
   :members: