"""
Attack implementations for data poisoning experiments.

This module contains implementations of label flipping and clean label attacks.
"""

import numpy as np
from typing import Tuple, Optional
from sklearn.base import BaseEstimator


class BaseAttack:
    """Base class for poisoning attacks."""
    
    def __init__(self, poison_rate: float = 0.1, random_state: Optional[int] = 42):
        """
        Initialize attack.
        
        Args:
            poison_rate: Fraction of training samples to poison (0 < poison_rate < 1)
            random_state: Random seed for reproducibility
        """
        if not 0 < poison_rate < 1:
            raise ValueError("poison_rate must be between 0 and 1")
        
        self.poison_rate = poison_rate
        self.random_state = random_state
        self.poison_indices = None
        
    def get_poison_indices(self) -> np.ndarray:
        """Return indices of poisoned samples."""
        if self.poison_indices is None:
            raise ValueError("Attack not yet executed. Call poison() first.")
        return self.poison_indices


class LabelFlippingAttack(BaseAttack):
    """
    Label flipping attack implementation.
    
    This attack randomly selects samples and flips their labels to incorrect values.
    """
    
    def poison(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply label flipping attack to dataset.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Label vector (n_samples,)
            
        Returns:
            X_poisoned: Unchanged feature matrix
            y_poisoned: Modified label vector with flipped labels
        """
        np.random.seed(self.random_state)
        
        n_samples = len(y)
        n_poison = int(self.poison_rate * n_samples)
        
        # Select random indices to poison
        self.poison_indices = np.random.choice(n_samples, n_poison, replace=False)
        
        # Create poisoned labels
        y_poisoned = y.copy()
        unique_classes = np.unique(y)
        
        for idx in self.poison_indices:
            # Flip to a different random class
            original_label = y[idx]
            possible_labels = unique_classes[unique_classes != original_label]
            y_poisoned[idx] = np.random.choice(possible_labels)
        
        return X.copy(), y_poisoned
    
    def __repr__(self) -> str:
        return f"LabelFlippingAttack(poison_rate={self.poison_rate})"


class CleanLabelAttack(BaseAttack):
    """
    Clean label attack implementation.
    
    This attack subtly modifies features while keeping labels correct,
    targeting a specific class.
    """
    
    def __init__(
        self,
        poison_rate: float = 0.1,
        target_class: Optional[int] = None,
        perturbation_scale: float = 0.1,
        random_state: Optional[int] = 42
    ):
        """
        Initialize clean label attack.
        
        Args:
            poison_rate: Fraction of target class samples to poison
            target_class: Class to target (if None, randomly selected)
            perturbation_scale: Scale of feature perturbations
            random_state: Random seed for reproducibility
        """
        super().__init__(poison_rate, random_state)
        self.target_class = target_class
        self.perturbation_scale = perturbation_scale
    
    def poison(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply clean label attack to dataset.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Label vector (n_samples,)
            
        Returns:
            X_poisoned: Modified feature matrix
            y_poisoned: Unchanged label vector
        """
        np.random.seed(self.random_state)
        
        # Select target class if not specified
        if self.target_class is None:
            unique_classes = np.unique(y)
            self.target_class = np.random.choice(unique_classes)
        
        # Find samples of target class
        target_indices = np.where(y == self.target_class)[0]
        n_target = len(target_indices)
        n_poison = int(self.poison_rate * n_target)
        
        # Select random subset to poison
        self.poison_indices = np.random.choice(target_indices, n_poison, replace=False)
        
        # Create poisoned features
        X_poisoned = X.copy()
        
        for idx in self.poison_indices:
            # Add subtle perturbations
            noise = np.random.normal(0, self.perturbation_scale, X.shape[1])
            X_poisoned[idx] = X[idx] + noise
        
        return X_poisoned, y.copy()
    
    def __repr__(self) -> str:
        return (f"CleanLabelAttack(poison_rate={self.poison_rate}, "
                f"target_class={self.target_class})")


def apply_attack(
    attack_type: str,
    X: np.ndarray,
    y: np.ndarray,
    poison_rate: float = 0.1,
    **kwargs
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convenience function to apply an attack.
    
    Args:
        attack_type: Type of attack ('label_flip' or 'clean_label')
        X: Feature matrix
        y: Label vector
        poison_rate: Fraction of samples to poison
        **kwargs: Additional attack-specific parameters
        
    Returns:
        X_poisoned: Modified feature matrix
        y_poisoned: Modified label vector
        poison_indices: Indices of poisoned samples
    """
    if attack_type == 'label_flip':
        attack = LabelFlippingAttack(poison_rate=poison_rate, **kwargs)
    elif attack_type == 'clean_label':
        attack = CleanLabelAttack(poison_rate=poison_rate, **kwargs)
    else:
        raise ValueError(f"Unknown attack type: {attack_type}")
    
    X_poisoned, y_poisoned = attack.poison(X, y)
    poison_indices = attack.get_poison_indices()
    
    return X_poisoned, y_poisoned, poison_indices
