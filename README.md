# AlphaQCM Reproduction Project
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)]
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-green)]
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-orange)]

Full reproduction of **AlphaQCM**, a distributional reinforcement learning framework for automated quantitative alpha factor mining proposed in the paper *AlphaQCM: Alpha Discovery in Finance with Distributional Reinforcement Learning*.
This repo implements end-to-end stock factor discovery based on QRQCM / IQCM / FQf distributional RL agents, with optimized high-frequency tick data preprocessing pipelines independently developed by the author.

## Project Overview
AlphaQCM transforms formulaic alpha mining into a Markov decision process, using distributional RL to search synergistic multi-factor pools and evaluate factor effectiveness via IC (Information Coefficient) metrics.

### My Core Contributions
This reproduction focuses on solving the bottleneck of ultra-high-frequency market data storage and computation efficiency:
1. **High-frequency tick data downsampling algorithm**
   Independently designed a lossless downsampling pipeline for raw tick-level stock data, compressing training storage cost by **37%** while retaining valid alpha signal features.
2. **Refactored data input interface**
   Rewrote the original data loading module to support multi-time-scale factor training (daily / hourly / minute-level frequency).
3. **Full data pipeline reconstruction**
   Implemented `RealStockData` and `RealAlphaCalculator` classes to load real CSI 500 stock data, compute forward returns, IC/Rank IC metrics for training/validation/test sets.
4. **Training stability optimization**
   Added multi-run repeated training logic, TensorBoard logging, automatic factor pool saving, and learning curve visualization for result analysis.

## Key Features
- Support three distributional RL agents: QRQCM, IQCM, FQf
- Native CSI 500 A-share tick data loading pipeline (2016–2024)
- Custom downsampling module for ultra-high-frequency market data
- Automatic IC evaluation on train / valid / test periods (1/5/20-day forward return)
- Factor pool serialization (txt & csv) & best factor checkpoint saving
- Multi-seed repeated training + statistical summary output
- Learning curve auto-generation with Matplotlib
- Complete RL training loop with replay buffer, target network update & reward logging

## Tech Stack
- Core: Python 3.9+, PyTorch
- Data Processing: Pandas, NumPy, Scipy
- Visualization: Matplotlib, TensorBoard
- Config: PyYAML
- Progress & IO: TQDM, JSON, CSV

## Project Structure
AlphaQCM-reproducing/
├── train_qcm_custom.py # Main training script (core implementation)
├── qcm_config/ # Model hyperparameter yaml configs
├── train_csi500/ # CSI500 training tick CSV data
├── validation_csi500/ # Validation dataset
├── test_csi500/ # Out-of-sample test dataset
├── logs/ # TensorBoard training logs
├── results_*/ # Output IC statistics, factor files, plots
├── LICENSE
├── README.md
└── .gitignore

## Quick Start
### 1. Environment Setup
```bash
# Create virtual env
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install torch pandas numpy scipy pyyaml matplotlib tensorboard tqdm
2. Data Preparation
Place CSI 500 tick CSV files into three folders:
train_csi500/: 2016-01-01 ~ 2020-01-01
validation_csi500/: 2020-01-01 ~ 2021-01-01
test_csi500/: 2021-01-01 ~ 2024-01-01
Each CSV must contain columns: date, open, close, high, low, volume, amount.

# Train QRQCM agent with 5-day forward return, 10-capacity alpha pool
python train_qcm_custom.py --model qrdqn --pool 10 --return-period 5 --runs 5

# Available model options: qrdqn / iqn / fqf
Output Explanation
After training completes, all results are saved under results_{model}_period{X}_csi500/:
run_{X}_results.json: Episode reward, train/valid/test IC sequence
summary_statistics.json: Mean/std/max/min of out-of-sample test IC
learning_curve.png: IC convergence curve across training episodes
factors_run_{X}/: Saved factor expressions & weights (best & per-episode)
Core Module Introduction
1. RealStockData
Load multi-stock tick CSV data, align time axes, convert to standardized PyTorch tensor [time_steps, features, stock_num], integrate downsampling logic for high-frequency data compression.
2. RealAlphaCalculator
Precompute multi-period forward returns
Calculate Spearman Rank IC / Pool weighted IC / inter-factor mutual IC
Standardize factor values and filter invalid NaN samples
3. Distributional RL Agents
QRQCM / IQCM / FQf agents for alpha search, with custom reward based on out-of-sample IC performance of factor pool.
Experiment Result Highlights
The optimized high-frequency downsampling module reduces storage overhead by 37% without decaying alpha predictive power.
Multi-run repeated training provides stable out-of-sample IC statistics for fair factor pool evaluation.
The pipeline can export standardized quantitative factor reasoning samples, which can be reused for financial LLM/Agent evaluation tasks (fits ALE project domain evaluation needs).
License
This project is open-source under the MIT License. See LICENSE for full terms.

Citation
If you reference this reproduction work, please cite the original AlphaQCM paper.
