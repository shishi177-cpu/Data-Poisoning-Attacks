"""
Unit tests for attack implementations.
"""

import pytest
import numpy as np
from src.attacks import LabelFlippingAttack, CleanLabelAttack, apply_attack


class TestLabelFlippingAttack:
    """Tests for LabelFlippingAttack class."""
    
    def test_initialization(self):
        """Test attack initialization."""
        attack = LabelFlippingAttack(poison_rate=0.1)
        assert attack.poison_rate == 0.1
        assert attack.random_state == 42
    
    def test_poison_rate_validation(self):
        """Test that invalid poison rates raise errors."""
        with pytest.raises(ValueError):
            LabelFlippingAttack(poison_rate=0.0)
        with pytest.raises(ValueError):
            LabelFlippingAttack(poison_rate=1.0)
        with pytest.raises(ValueError):
            LabelFlippingAttack(poison_rate=1.5)
    
    def test_poison_execution(self):
        """Test attack execution."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 3, 100)
        
        attack = LabelFlippingAttack(poison_rate=0.1, random_state=42)
        X_poisoned, y_poisoned = attack.poison(X, y)
        
        # Check that X is unchanged
        np.testing.assert_array_equal(X, X_poisoned)
        
        # Check that correct number of labels are flipped
        n_flipped = np.sum(y != y_poisoned)
        assert n_flipped == 10  # 10% of 100
        
        # Check that poison indices are set
        assert len(attack.get_poison_indices()) == 10
    
    def test_labels_actually_flipped(self):
        """Test that labels are flipped to different values."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.zeros(100, dtype=int)  # All same label
        
        attack = LabelFlippingAttack(poison_rate=0.2, random_state=42)
        X_poisoned, y_poisoned = attack.poison(X, y)
        
        poison_indices = attack.get_poison_indices()
        # All poisoned labels should be different from original
        for idx in poison_indices:
            assert y_poisoned[idx] != y[idx]


class TestCleanLabelAttack:
    """Tests for CleanLabelAttack class."""
    
    def test_initialization(self):
        """Test attack initialization."""
        attack = CleanLabelAttack(poison_rate=0.1, target_class=0)
        assert attack.poison_rate == 0.1
        assert attack.target_class == 0
        assert attack.perturbation_scale == 0.1
    
    def test_poison_execution(self):
        """Test attack execution."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.array([0]*50 + [1]*50)  # Binary labels
        
        attack = CleanLabelAttack(poison_rate=0.2, target_class=0, random_state=42)
        X_poisoned, y_poisoned = attack.poison(X, y)
        
        # Check that labels are unchanged
        np.testing.assert_array_equal(y, y_poisoned)
        
        # Check that features are modified
        assert not np.array_equal(X, X_poisoned)
        
        # Check that correct number of samples are poisoned
        poison_indices = attack.get_poison_indices()
        assert len(poison_indices) == 10  # 20% of 50 target class samples
    
    def test_target_class_selection(self):
        """Test automatic target class selection."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.array([0]*30 + [1]*40 + [2]*30)
        
        attack = CleanLabelAttack(poison_rate=0.1, random_state=42)
        X_poisoned, y_poisoned = attack.poison(X, y)
        
        # Target class should be automatically selected
        assert attack.target_class in [0, 1, 2]


class TestApplyAttack:
    """Tests for apply_attack convenience function."""
    
    def test_label_flip_attack(self):
        """Test applying label flip attack."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.random.randint(0, 3, 100)
        
        X_poisoned, y_poisoned, poison_indices = apply_attack(
            'label_flip', X, y, poison_rate=0.1, random_state=42
        )
        
        assert len(poison_indices) == 10
        assert not np.array_equal(y, y_poisoned)
    
    def test_clean_label_attack(self):
        """Test applying clean label attack."""
        np.random.seed(42)
        X = np.random.randn(100, 10)
        y = np.array([0]*50 + [1]*50)
        
        X_poisoned, y_poisoned, poison_indices = apply_attack(
            'clean_label', X, y, poison_rate=0.1, target_class=0, random_state=42
        )
        
        assert len(poison_indices) == 5  # 10% of 50 target class
        np.testing.assert_array_equal(y, y_poisoned)
    
    def test_unknown_attack_type(self):
        """Test that unknown attack types raise errors."""
        X = np.random.randn(10, 5)
        y = np.random.randint(0, 2, 10)
        
        with pytest.raises(ValueError):
            apply_attack('unknown_attack', X, y)


if __name__ == '__main__':
    pytest.main([__file__])
