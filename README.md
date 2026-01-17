# SPDX License Classifier

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A machine learning-powered tool for automatically classifying software license texts into their corresponding [SPDX License Identifiers](https://spdx.org/licenses/). The classifier uses a hybrid approach combining rule-based matching with a TF-IDF + Logistic Regression ML model.

## ✨ Features

- **42 License Classes**: Supports classification of the most common open-source licenses
- **Hybrid Ensemble**: Combines deterministic rule matching with ML predictions
- **Calibrated Confidence**: Temperature-scaled probabilities for reliable confidence scores
- **Multiple Input Modes**: Classify single files, inline text, or batch process directories
- **Flexible Output**: Text, JSON, JSONL, and CSV output formats
- **Explainability**: View top contributing features for each prediction

## 📊 Performance

| Metric | Score |
|--------|-------|
| **Accuracy** | 96.82% |
| **F1 (Macro)** | 96.30% |
| **F1 (Weighted)** | 96.64% |
| **Calibration (ECE)** | 0.030 |

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- pip (Python package manager)

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/HassenDabboussi/spdx-classifier.git
   cd spdx-classifier
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**
   ```bash
   python -m spdx_classifier predict --help
   ```

## 📖 Usage

### Classify a Single License File

```bash
python -m spdx_classifier predict --file LICENSE.txt
```

**Example Output:**
```
============================================================
File: LICENSE.txt
============================================================
License: MIT
Confidence: 100.00%
Method: PredictionMethod.RULE_EXACT
```

### Classify Inline Text

```bash
python -m spdx_classifier predict --text "Permission is hereby granted, free of charge, to any person obtaining a copy of this software..."
```

### Batch Process a Directory

```bash
python -m spdx_classifier predict --dir ./licenses --format json --output results.json
```

### Get Top-K Predictions with Explanations

```bash
python -m spdx_classifier predict --file LICENSE.txt --top-k 3 --explain
```

## ⚙️ CLI Options

| Argument | Short | Description | Default |
|----------|-------|-------------|---------|
| `--file` | `-f` | Path to a single license file | - |
| `--text` | `-t` | License text as inline string | - |
| `--dir` | `-d` | Directory with license files (batch) | - |
| `--output` | `-o` | Output file path | stdout |
| `--format` | | Output format: `text`, `json`, `jsonl`, `csv` | `text` |
| `--top-k` | `-k` | Number of top predictions | 1 |
| `--explain` | | Show contributing features | False |
| `--model` | `-m` | Model version to use | `v2.0.0` |
| `--verbose` | `-v` | Enable verbose logging | False |
| `--no-progress` | | Disable progress bar in batch mode | False |

## 📋 Supported Licenses

The classifier supports **42 SPDX license identifiers**:

<details>
<summary><strong>View all supported licenses</strong></summary>

### Permissive Licenses
- `0BSD`, `MIT`, `MIT-0`, `ISC`, `Zlib`, `PostgreSQL`, `Unlicense`
- `BSD-1-Clause`, `BSD-2-Clause`, `BSD-3-Clause`
- `Apache-2.0`, `BSL-1.0`, `MS-PL`, `BlueOak-1.0.0`

### Copyleft Licenses
- `GPL-2.0-or-later`, `GPL-3.0-or-later`
- `LGPL-2.1-or-later`, `LGPL-3.0-or-later`
- `AGPL-3.0-or-later`

### Weak Copyleft
- `MPL-1.1`, `MPL-2.0`, `EPL-2.0`, `EUPL-1.2`
- `CDDL-1.0`, `CDDL-1.1`, `CPL-1.0`, `OSL-3.0`

### Creative Commons
- `CC0-1.0`, `CC-BY-3.0`, `CC-BY-4.0`, `CC-BY-SA-4.0`

### Other
- `AFL-3.0`, `Artistic-2.0`, `BUSL-1.1`, `MulanPSL-2.0`
- `ODbL-1.0`, `OFL-1.1`, `OpenSSL`, `PHP-3.0`
- `Python-2.0`, `SSPL-1.0`, `WTFPL`

</details>

## 🏗️ Project Structure

```
spdx-classifier/
├── spdx_classifier/          # CLI entry point
│   └── __main__.py
├── src/                      # Source code
│   ├── config.py             # Configuration and constants
│   ├── data/                 # Data processing modules
│   ├── evaluation/           # Evaluation and metrics
│   ├── inference/            # Prediction and explanation
│   ├── models/               # Model definitions
│   └── training/             # Training pipeline
├── models/                   # Trained model artifacts
│   ├── v1.0.0/
│   ├── v1.1.0/
│   └── v2.0.0/               # Latest model (default)
├── data/
│   ├── raw/                  # Raw license texts
│   └── processed/            # Processed datasets
├── tests/                    # Unit tests
├── notebooks/                # Jupyter notebooks
├── docs/                     # Documentation
└── requirements.txt          # Python dependencies
```

## 🧪 Running Tests

```bash
pytest tests/ -v
```

## 📚 Documentation

- [CLI Usage Guide](docs/CLI_USAGE_GUIDE.md) - Comprehensive CLI documentation
- [Data Pipeline](docs/DATA_PIPELINE.md) - Data collection and preprocessing
- [Model Card](models/v2.0.0/MODEL_CARD.md) - Model details and performance

## 🔧 How It Works

The classifier uses a **hybrid ensemble approach**:

1. **Rule-Based Matching** (High Precision)
   - Exact hash matching against canonical license texts
   - Fuzzy matching for near-exact matches (≥95% similarity)
   - Keyword pattern matching for distinctive phrases

2. **ML Classification** (High Recall)
   - TF-IDF vectorization (unigrams + bigrams)
   - Logistic Regression with temperature-scaled calibration
   - Balanced class weights to handle imbalanced data

3. **Ensemble Decision**
   - Rule matches with ≥99% confidence are accepted directly
   - ML predictions with ≥85% calibrated confidence are used
   - Below 42% confidence, returns `UNKNOWN`

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [SPDX](https://spdx.dev/) for the license identifier standard
- [ScanCode Toolkit](https://github.com/nexB/scancode-toolkit) for license database
- [scikit-learn](https://scikit-learn.org/) for ML framework
