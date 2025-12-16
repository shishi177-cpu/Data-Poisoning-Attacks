# Data Poisoning Attacks on Machine Learning Models

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Overview

This repository contains the implementation and analysis of data poisoning attacks on classical machine learning models, specifically Support Vector Machines (SVM) and Logistic Regression. The project evaluates the effectiveness of various defense mechanisms against label flipping and clean label attacks.

**Author:** Sheillah Khaluvitsi  
**Supervisor:** Lendak Imre  
**Institution:** Eötvös Loránd University, Faculty of Informatics  
**Program:** MSc Data Science  
**Year:** 2025

## Research Focus

This study investigates:
- Vulnerability of classical ML models (SVM and Logistic Regression) to data poisoning attacks
- Effectiveness of defense mechanisms: RONI, TRIM, and PCA with Outlier Detection
- Cross-domain robustness across four diverse datasets

## Key Features

- **Attack Types Implemented:**
  - Label Flipping Attack
  - Clean Label Attack

- **Defense Mechanisms:**
  - RONI (Reject on Negative Impact)
  - TRIM (Trimmed Loss Minimization)
  - PCA with Outlier Detection

- **Datasets Evaluated:**
  - SPAMBASE (Email Classification)
  - Breast Cancer Wisconsin (Healthcare)
  - MNIST (Handwritten Digits)
  - CIFAR-10 (Object Recognition)

## Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Setup

1. Clone this repository:
```bash
git clone https://github.com/shishi177-cpu/data-poisoning-attacks.git
cd data-poisoning-attacks
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Complete Analysis

Execute the Jupyter notebook:
```bash
jupyter notebook Data_Poisoning_Attacks.ipynb
```

Or run the Python script:
```bash
python src/main.py
```

### Running Individual Experiments

```python
from src.attacks import LabelFlippingAttack, CleanLabelAttack
from src.defenses import RONIDefense, TRIMDefense, PCADefense
from src.experiments import run_experiment

# Load your dataset
# Run attack
# Apply defense
# Evaluate results
```

## Project Structure

```
data-poisoning-attacks/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── LICENSE                           # MIT License
├── .gitignore                        # Git ignore file
├── Data_Poisoning_Attacks.ipynb      # Main Jupyter notebook
├── docs/
│   └── Poisoning_Attacks_Research.pdf # Research paper
├── src/
│   ├── __init__.py
│   ├── attacks.py                    # Attack implementations
│   ├── defenses.py                   # Defense mechanisms
│   ├── models.py                     # ML model wrappers
│   ├── utils.py                      # Utility functions
│   └── experiments.py                # Experiment runners
├── results/
│   ├── figures/                      # Generated plots
│   └── metrics/                      # Performance metrics
└── tests/
    └── test_attacks.py               # Unit tests
```

## Key Results

### Model Robustness
- **SVM** demonstrated superior robustness to poisoning attacks across all datasets
- **Logistic Regression** showed higher vulnerability, especially to label flipping attacks

### Defense Effectiveness
1. **TRIM** - Most effective overall, providing best accuracy recovery
2. **RONI** - Strong performance but computationally expensive
3. **PCA with Outlier Detection** - Least effective, sometimes degraded performance

### Attack Impact
- **Label Flipping** - Most damaging attack type
- **Clean Label** - Minimal to no negative impact, sometimes improved performance

### Dataset-Specific Findings

| Dataset | Model | Attack Impact | Best Defense |
|---------|-------|---------------|--------------|
| SPAMBASE | LR | 3.47% drop | TRIM |
| SPAMBASE | SVM | 0.43% drop | RONI |
| Breast Cancer | LR | 2.63% drop | TRIM |
| Breast Cancer | SVM | 4.39% drop | TRIM |
| MNIST | LR | 3.40% drop | TRIM |
| MNIST | SVM | 0.13% drop | RONI |
| CIFAR-10 | LR | 1.93% drop | TRIM |
| CIFAR-10 | SVM | -0.03% (improved) | RONI |

## Methodology

### Attack Implementation
- **Poison Rate:** 10% of training samples
- **Label Flipping:** Random incorrect labels assigned
- **Clean Label:** Subtle feature perturbations with correct labels

### Defense Configuration
- **TRIM:** 10% trim ratio
- **RONI:** Threshold τ = 0.0, adaptive sampling
- **PCA:** 95% variance retention, 10% contamination rate

### Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- Attack Impact
- Recovery Rate

## Research Paper

The complete research paper is available in the `docs/` directory:
- [Vulnerability of Classical Machine Learning Models to Data Poisoning Attacks](docs/Poisoning_Attacks_Research.pdf)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code or findings in your research, please cite:

```bibtex
@mastersthesis{khaluvitsi2025poisoning,
  title={Vulnerability of Classical Machine Learning Models to Data Poisoning Attacks},
  author={Khaluvitsi, Sheillah},
  year={2025},
  school={E{\"o}tv{\"o}s Lor{\'a}nd University},
  type={MSc Thesis},
  address={Budapest, Hungary}
}
```

## Acknowledgments

- Supervisor: Professor Lendak Imre
- Eötvös Loránd University, Faculty of Informatics
- Department of Data Science and Engineering

## Contact

Sheillah Khaluvitsi - [@shishi177-cpu](https://github.com/shishi177-cpu)

Project Link: [https://github.com/shishi177-cpu/data-poisoning-attacks](https://github.com/shishi177-cpu/data-poisoning-attacks)

## Future Work

- Exploring gradient-based optimization for poison crafting
- Improving RONI scalability through faster estimation methods
- Developing hybrid defense mechanisms
- Extending to deep learning models
- Investigating federated learning scenarios

---

**Note:** This project was developed as part of an MSc Data Science thesis at Eötvös Loránd University, Budapest, 2025.
