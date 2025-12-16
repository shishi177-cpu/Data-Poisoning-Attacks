"""
Utility functions for data loading, preprocessing, and evaluation.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import tensorflow as tf


def load_dataset(
    dataset_name: str,
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load and split a dataset.
    
    Args:
        dataset_name: Name of dataset ('breast_cancer', 'mnist', 'cifar10', 'spambase')
        test_size: Fraction for test set
        val_size: Fraction for validation set
        random_state: Random seed
        
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    if dataset_name == 'breast_cancer':
        data = load_breast_cancer()
        X, y = data.data, data.target
    
    elif dataset_name == 'mnist':
        (X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
        # Flatten and normalize
        X_train = X_train.reshape(-1, 784).astype('float32') / 255.0
        X_test = X_test.reshape(-1, 784).astype('float32') / 255.0
        # Split train into train and val
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size/(1-test_size), random_state=random_state
        )
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    elif dataset_name == 'cifar10':
        (X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()
        # Flatten and normalize
        X_train = X_train.reshape(-1, 3072).astype('float32') / 255.0
        X_test = X_test.reshape(-1, 3072).astype('float32') / 255.0
        y_train, y_test = y_train.ravel(), y_test.ravel()
        # Split train into train and val
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size/(1-test_size), random_state=random_state
        )
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    elif dataset_name == 'spambase':
        # Load from UCI repository or local file
        # This is a placeholder - adjust path as needed
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/spambase/spambase.data"
        try:
            data = pd.read_csv(url, header=None)
            X = data.iloc[:, :-1].values
            y = data.iloc[:, -1].values
        except:
            raise FileNotFoundError(
                f"Could not load {dataset_name}. Please download manually."
            )
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    # Standard split for non-image datasets
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size/(1-test_size), random_state=random_state
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test


def preprocess_data(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    Standardize features using Z-score normalization.
    
    Args:
        X_train: Training features
        X_val: Validation features
        X_test: Test features
        
    Returns:
        X_train_scaled, X_val_scaled, X_test_scaled, scaler
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_val_scaled, X_test_scaled, scaler


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = 'weighted'
) -> Dict[str, float]:
    """
    Calculate comprehensive evaluation metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        average: Averaging method for multiclass metrics
        
    Returns:
        Dictionary of metric names and values
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0)
    }


def calculate_detection_metrics(
    true_poison_indices: np.ndarray,
    detected_indices: np.ndarray,
    total_samples: int
) -> Dict[str, float]:
    """
    Calculate poison detection metrics.
    
    Args:
        true_poison_indices: Ground truth poison indices
        detected_indices: Detected poison indices
        total_samples: Total number of samples
        
    Returns:
        Dictionary with precision, recall, and F1 for detection
    """
    true_positives = len(set(true_poison_indices) & set(detected_indices))
    false_positives = len(set(detected_indices) - set(true_poison_indices))
    false_negatives = len(set(true_poison_indices) - set(detected_indices))
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'detection_precision': precision,
        'detection_recall': recall,
        'detection_f1': f1
    }


def calculate_recovery_rate(
    clean_accuracy: float,
    poisoned_accuracy: float,
    defended_accuracy: float
) -> float:
    """
    Calculate accuracy recovery rate.
    
    Args:
        clean_accuracy: Accuracy on clean data
        poisoned_accuracy: Accuracy on poisoned data
        defended_accuracy: Accuracy after defense
        
    Returns:
        Recovery rate as a percentage
    """
    if clean_accuracy == poisoned_accuracy:
        return 100.0 if defended_accuracy >= clean_accuracy else 0.0
    
    recovery = (defended_accuracy - poisoned_accuracy) / (clean_accuracy - poisoned_accuracy)
    return recovery * 100.0


def print_experiment_summary(
    dataset_name: str,
    model_name: str,
    attack_name: str,
    metrics: Dict[str, Dict[str, float]]
):
    """
    Print formatted experiment summary.
    
    Args:
        dataset_name: Name of dataset
        model_name: Name of model
        attack_name: Name of attack
        metrics: Dictionary of scenario metrics
    """
    print(f"\n{'='*80}")
    print(f"EXPERIMENT SUMMARY: {dataset_name} - {model_name} - {attack_name}")
    print(f"{'='*80}")
    
    for scenario, scenario_metrics in metrics.items():
        print(f"\n{scenario}:")
        print(f"  Accuracy:  {scenario_metrics['accuracy']:.4f}")
        print(f"  Precision: {scenario_metrics['precision']:.4f}")
        print(f"  Recall:    {scenario_metrics['recall']:.4f}")
        print(f"  F1-Score:  {scenario_metrics['f1_score']:.4f}")
    
    print(f"\n{'='*80}\n")
