"""
SPDX License Classifier

A production-grade SPDX license text classifier using hybrid approach
combining rule-based matching with machine learning (TF-IDF + Logistic Regression).

Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "SPDX Classifier Team"

# Import configuration
from . import config

__all__ = ["config"]
