"""
Defense mechanisms against data poisoning attacks.

This module implements RONI, TRIM, and PCA-based defenses.
"""

import numpy as np
from typing import Tuple, Optional
from sklearn.base import BaseEstimator, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score


class BaseDefense:
    """Base class for defense mechanisms."""
    
    def __init__(self, model: BaseEstimator):
        """
        Initialize defense.
        
        Args:
            model: Machine learning model to protect
        """
        self.model = model
        self.removed_indices = None
    
    def get_removed_indices(self) -> np.ndarray:
        """Return indices of samples removed as poisoned."""
        if self.removed_indices is None:
            raise ValueError("Defense not yet applied. Call defend() first.")
        return self.removed_indices


class TRIMDefense(BaseDefense):
    """
    TRIM (Trimmed Loss Minimization) defense.
    
    Removes samples with highest loss values during training.
    """
    
    def __init__(self, model: BaseEstimator, trim_ratio: float = 0.1):
        """
        Initialize TRIM defense.
        
        Args:
            model: ML model to protect
            trim_ratio: Fraction of highest-loss samples to remove
        """
        super().__init__(model)
        self.trim_ratio = trim_ratio
    
    def defend(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply TRIM defense to training data.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            X_clean: Cleaned feature matrix
            y_clean: Cleaned label vector
        """
        # Train model on potentially poisoned data
        model_temp = clone(self.model)
        model_temp.fit(X_train, y_train)
        
        # Calculate loss for each sample
        if hasattr(model_temp, 'predict_proba'):
            probs = model_temp.predict_proba(X_train)
            # Negative log probability as loss
            losses = -np.log(np.clip(
                probs[np.arange(len(y_train)), y_train],
                1e-10, 1.0
            ))
        else:
            # Fallback: use prediction error as loss
            predictions = model_temp.predict(X_train)
            losses = (predictions != y_train).astype(float)
        
        # Remove top k% with highest loss
        n_remove = int(self.trim_ratio * len(X_train))
        self.removed_indices = np.argsort(losses)[-n_remove:]
        
        # Return cleaned dataset
        keep_mask = np.ones(len(X_train), dtype=bool)
        keep_mask[self.removed_indices] = False
        
        return X_train[keep_mask], y_train[keep_mask]
    
    def __repr__(self) -> str:
        return f"TRIMDefense(trim_ratio={self.trim_ratio})"


class RONIDefense(BaseDefense):
    """
    RONI (Reject on Negative Impact) defense.
    
    Evaluates impact of individual samples on validation performance.
    """
    
    def __init__(
        self,
        model: BaseEstimator,
        threshold: float = 0.0,
        sample_size: Optional[int] = None
    ):
        """
        Initialize RONI defense.
        
        Args:
            model: ML model to protect
            threshold: Impact threshold for rejection
            sample_size: Number of samples to evaluate (None = all)
        """
        super().__init__(model)
        self.threshold = threshold
        self.sample_size = sample_size
    
    def defend(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply RONI defense to training data.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            
        Returns:
            X_clean: Cleaned feature matrix
            y_clean: Cleaned label vector
        """
        # Train baseline model
        baseline_model = clone(self.model)
        baseline_model.fit(X_train, y_train)
        baseline_acc = accuracy_score(y_val, baseline_model.predict(X_val))
        
        # Determine which samples to evaluate
        n_samples = len(X_train)
        if self.sample_size is not None and self.sample_size < n_samples:
            # Random sampling for efficiency
            eval_indices = np.random.choice(n_samples, self.sample_size, replace=False)
        else:
            eval_indices = np.arange(n_samples)
        
        # Evaluate impact of each sample
        impacts = []
        for idx in eval_indices:
            # Create dataset without this sample
            mask = np.ones(n_samples, dtype=bool)
            mask[idx] = False
            
            # Train without sample
            temp_model = clone(self.model)
            temp_model.fit(X_train[mask], y_train[mask])
            temp_acc = accuracy_score(y_val, temp_model.predict(X_val))
            
            # Calculate impact
            impact = temp_acc - baseline_acc
            impacts.append((idx, impact))
        
        # Identify samples to remove
        self.removed_indices = np.array([
            idx for idx, impact in impacts if impact > self.threshold
        ])
        
        # Return cleaned dataset
        keep_mask = np.ones(n_samples, dtype=bool)
        keep_mask[self.removed_indices] = False
        
        return X_train[keep_mask], y_train[keep_mask]
    
    def __repr__(self) -> str:
        return f"RONIDefense(threshold={self.threshold})"


class PCADefense(BaseDefense):
    """
    PCA with Outlier Detection defense.
    
    Uses dimensionality reduction and Isolation Forest to detect anomalies.
    """
    
    def __init__(
        self,
        model: BaseEstimator,
        variance_ratio: float = 0.95,
        contamination: float = 0.1
    ):
        """
        Initialize PCA defense.
        
        Args:
            model: ML model to protect
            variance_ratio: Variance to retain in PCA
            contamination: Expected fraction of outliers
        """
        super().__init__(model)
        self.variance_ratio = variance_ratio
        self.contamination = contamination
        self.pca = None
        self.isolation_forest = None
    
    def defend(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply PCA defense to training data.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            X_clean: Cleaned feature matrix
            y_clean: Cleaned label vector
        """
        # Apply PCA
        self.pca = PCA(n_components=self.variance_ratio)
        X_pca = self.pca.fit_transform(X_train)
        
        # Detect outliers using Isolation Forest
        self.isolation_forest = IsolationForest(
            contamination=self.contamination,
            random_state=42
        )
        outlier_labels = self.isolation_forest.fit_predict(X_pca)
        
        # Identify outliers (labeled as -1)
        self.removed_indices = np.where(outlier_labels == -1)[0]
        
        # Return cleaned dataset
        keep_mask = outlier_labels == 1
        
        return X_train[keep_mask], y_train[keep_mask]
    
    def __repr__(self) -> str:
        return f"PCADefense(variance_ratio={self.variance_ratio})"


def apply_defense(
    defense_type: str,
    model: BaseEstimator,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience function to apply a defense mechanism.
    
    Args:
        defense_type: Type of defense ('trim', 'roni', or 'pca')
        model: ML model to protect
        X_train: Training features
        y_train: Training labels
        X_val: Validation features (required for RONI)
        y_val: Validation labels (required for RONI)
        **kwargs: Defense-specific parameters
        
    Returns:
        X_clean: Cleaned feature matrix
        y_clean: Cleaned label vector
        removed_indices: Indices of removed samples
    """
    if defense_type == 'trim':
        defense = TRIMDefense(model, **kwargs)
        X_clean, y_clean = defense.defend(X_train, y_train)
    elif defense_type == 'roni':
        if X_val is None or y_val is None:
            raise ValueError("RONI defense requires validation data")
        defense = RONIDefense(model, **kwargs)
        X_clean, y_clean = defense.defend(X_train, y_train, X_val, y_val)
    elif defense_type == 'pca':
        defense = PCADefense(model, **kwargs)
        X_clean, y_clean = defense.defend(X_train, y_train)
    else:
        raise ValueError(f"Unknown defense type: {defense_type}")
    
    removed_indices = defense.get_removed_indices()
    
    return X_clean, y_clean, removed_indices
