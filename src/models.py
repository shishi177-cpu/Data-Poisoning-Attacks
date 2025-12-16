"""
Machine learning model wrappers for experiments.

This module provides consistent interfaces for SVM and Logistic Regression models.
"""

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.base import BaseEstimator
from typing import Optional


class SVMModel:
    """Wrapper for Support Vector Machine model."""
    
    def __init__(
        self,
        kernel: str = 'rbf',
        C: float = 1.0,
        gamma: str = 'scale',
        random_state: Optional[int] = 42,
        **kwargs
    ):
        """
        Initialize SVM model.
        
        Args:
            kernel: Kernel type ('linear', 'rbf', 'poly', 'sigmoid')
            C: Regularization parameter
            gamma: Kernel coefficient
            random_state: Random seed
            **kwargs: Additional SVC parameters
        """
        self.model = SVC(
            kernel=kernel,
            C=C,
            gamma=gamma,
            random_state=random_state,
            probability=True,  # Enable probability estimates
            **kwargs
        )
    
    def get_model(self) -> BaseEstimator:
        """Return the underlying scikit-learn model."""
        return self.model
    
    def __repr__(self) -> str:
        return f"SVMModel(kernel={self.model.kernel}, C={self.model.C})"


class LogisticRegressionModel:
    """Wrapper for Logistic Regression model."""
    
    def __init__(
        self,
        C: float = 1.0,
        penalty: str = 'l2',
        solver: str = 'lbfgs',
        max_iter: int = 1000,
        random_state: Optional[int] = 42,
        **kwargs
    ):
        """
        Initialize Logistic Regression model.
        
        Args:
            C: Inverse of regularization strength
            penalty: Regularization type ('l1', 'l2', 'elasticnet', 'none')
            solver: Optimization algorithm
            max_iter: Maximum number of iterations
            random_state: Random seed
            **kwargs: Additional LogisticRegression parameters
        """
        self.model = LogisticRegression(
            C=C,
            penalty=penalty,
            solver=solver,
            max_iter=max_iter,
            random_state=random_state,
            **kwargs
        )
    
    def get_model(self) -> BaseEstimator:
        """Return the underlying scikit-learn model."""
        return self.model
    
    def __repr__(self) -> str:
        return f"LogisticRegressionModel(C={self.model.C}, penalty={self.model.penalty})"


def get_model(model_type: str, **kwargs) -> BaseEstimator:
    """
    Convenience function to get a model by name.
    
    Args:
        model_type: Type of model ('svm' or 'logistic_regression')
        **kwargs: Model-specific parameters
        
    Returns:
        Initialized scikit-learn model
    """
    if model_type == 'svm':
        return SVMModel(**kwargs).get_model()
    elif model_type == 'logistic_regression' or model_type == 'lr':
        return LogisticRegressionModel(**kwargs).get_model()
    else:
        raise ValueError(f"Unknown model type: {model_type}")
