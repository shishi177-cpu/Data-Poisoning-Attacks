"""
Data Poisoning Attacks on Machine Learning Models
==================================================

This package implements various data poisoning attacks and defense mechanisms
for classical machine learning models.

Author: Sheillah Khaluvitsi
Institution: Eötvös Loránd University
Year: 2025
"""

__version__ = "1.0.0"
__author__ = "Sheillah Khaluvitsi"
__email__ = "sheilashitanda177@gmail.com"

from .attacks import LabelFlippingAttack, CleanLabelAttack
from .defenses import RONIDefense, TRIMDefense, PCADefense
from .models import SVMModel, LogisticRegressionModel

__all__ = [
    "LabelFlippingAttack",
    "CleanLabelAttack",
    "RONIDefense",
    "TRIMDefense",
    "PCADefense",
    "SVMModel",
    "LogisticRegressionModel",
]
