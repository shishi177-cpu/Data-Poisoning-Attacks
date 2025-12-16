"""
Example script demonstrating basic usage of the data poisoning framework.

This script shows how to:
1. Load a dataset
2. Apply a poisoning attack
3. Train models with and without defense
4. Evaluate results
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.attacks import LabelFlippingAttack
from src.defenses import TRIMDefense
from src.models import get_model
from src.utils import calculate_metrics, calculate_recovery_rate


def main():
    """Run a simple poisoning attack and defense example."""
    
    print("="*80)
    print("Data Poisoning Attack & Defense Example")
    print("="*80)
    
    # 1. Load and preprocess data
    print("\n1. Loading Breast Cancer Wisconsin dataset...")
    data = load_breast_cancer()
    X, y = data.data, data.target
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.1, random_state=42
    )
    
    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)
    
    print(f"   Training samples: {len(X_train)}")
    print(f"   Validation samples: {len(X_val)}")
    print(f"   Test samples: {len(X_test)}")
    
    # 2. Train clean baseline model
    print("\n2. Training clean baseline model...")
    model_clean = get_model('logistic_regression')
    model_clean.fit(X_train, y_train)
    y_pred_clean = model_clean.predict(X_test)
    metrics_clean = calculate_metrics(y_test, y_pred_clean)
    print(f"   Clean accuracy: {metrics_clean['accuracy']:.4f}")
    
    # 3. Apply poisoning attack
    print("\n3. Applying label flipping attack (10% poison rate)...")
    attack = LabelFlippingAttack(poison_rate=0.1, random_state=42)
    X_train_poisoned, y_train_poisoned = attack.poison(X_train, y_train)
    poison_indices = attack.get_poison_indices()
    print(f"   Poisoned {len(poison_indices)} samples")
    
    # 4. Train model on poisoned data
    print("\n4. Training model on poisoned data...")
    model_poisoned = get_model('logistic_regression')
    model_poisoned.fit(X_train_poisoned, y_train_poisoned)
    y_pred_poisoned = model_poisoned.predict(X_test)
    metrics_poisoned = calculate_metrics(y_test, y_pred_poisoned)
    attack_impact = metrics_clean['accuracy'] - metrics_poisoned['accuracy']
    print(f"   Poisoned accuracy: {metrics_poisoned['accuracy']:.4f}")
    print(f"   Attack impact: {attack_impact:.4f} ({attack_impact*100:.2f}%)")
    
    # 5. Apply TRIM defense
    print("\n5. Applying TRIM defense...")
    defense = TRIMDefense(
        model=get_model('logistic_regression'),
        trim_ratio=0.1
    )
    X_train_defended, y_train_defended = defense.defend(
        X_train_poisoned,
        y_train_poisoned
    )
    removed_indices = defense.get_removed_indices()
    print(f"   Removed {len(removed_indices)} samples")
    
    # Calculate detection accuracy
    true_positives = len(set(poison_indices) & set(removed_indices))
    detection_precision = true_positives / len(removed_indices) if len(removed_indices) > 0 else 0
    detection_recall = true_positives / len(poison_indices) if len(poison_indices) > 0 else 0
    print(f"   Detection precision: {detection_precision:.4f}")
    print(f"   Detection recall: {detection_recall:.4f}")
    
    # 6. Train model on defended data
    print("\n6. Training model on defended data...")
    model_defended = get_model('logistic_regression')
    model_defended.fit(X_train_defended, y_train_defended)
    y_pred_defended = model_defended.predict(X_test)
    metrics_defended = calculate_metrics(y_test, y_pred_defended)
    recovery_rate = calculate_recovery_rate(
        metrics_clean['accuracy'],
        metrics_poisoned['accuracy'],
        metrics_defended['accuracy']
    )
    print(f"   Defended accuracy: {metrics_defended['accuracy']:.4f}")
    print(f"   Recovery rate: {recovery_rate:.2f}%")
    
    # 7. Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    print(f"Clean baseline:     {metrics_clean['accuracy']:.4f}")
    print(f"After attack:       {metrics_poisoned['accuracy']:.4f}  (↓ {attack_impact:.4f})")
    print(f"After defense:      {metrics_defended['accuracy']:.4f}  (recovery: {recovery_rate:.1f}%)")
    print("="*80)
    print("\n✅ Example completed successfully!")
    print("\nNext steps:")
    print("- Try different attack types (clean_label)")
    print("- Experiment with different defense mechanisms (RONI, PCA)")
    print("- Test on other datasets (MNIST, CIFAR-10, SPAMBASE)")
    print("- Compare SVM vs Logistic Regression performance")
    print("\nSee the full notebook: Data_Poisoning_Attacks.ipynb")
    

if __name__ == '__main__':
    main()
