# Edge Inference Benchmark

**Time Series Foundation Models on Consumer GPUs: A 6GB VRAM Benchmark**

[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.18477636.svg)](https://doi.org/10.5281/zenodo.18477636)

A benchmark framework evaluating accuracy-efficiency tradeoffs of time series foundation models on consumer GPUs (6GB VRAM).

## 📦 Models Benchmarked

| Model         | Parameters | Type         | Expected VRAM |
| ------------- | ---------- | ------------ | ------------- |
| XGBoost       | ~1M        | Tree-based   | 0 GB (CPU)    |
| ARIMA         | -          | Statistical  | 0 GB (CPU)    |
| DLinear       | 98.5K      | Efficient DL | ~0.1 GB       |
| PatchTST      | 1.2M       | Efficient DL | ~0.5 GB       |
| Chronos-Tiny  | 8M         | Foundation   | ~1 GB         |
| Chronos-Mini  | 20M        | Foundation   | ~2 GB         |
| Chronos-Small | 46M        | Foundation   | ~3 GB         |
| Moirai-Small  | 14M        | Foundation   | ~1.5 GB       |

## 📊 Datasets

| Dataset  | Domain    | Frequency | Series |
| -------- | --------- | --------- | ------ |
| ETTh1    | Energy    | Hourly    | 7      |
| Exchange | Finance   | Daily     | 8      |
| Traffic  | Transport | Hourly    | 862    |
| Weather  | Climate   | 10-min    | 21     |

## 🚀 Quick Start

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# OR: venv\Scripts\activate  # Windows

# 2. Install PyTorch with CUDA first
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download datasets
python -m src.data.download

# 5. Run benchmark
python experiments/run_baselines.py --model xgboost --dataset etth1 --runs 5
python experiments/run_foundation.py --model chronos --size small --dataset etth1
```

## 📁 Project Structure

```
edge_inference_benchmark/
├── configs/           # Model and dataset configurations
├── src/               # Source code
│   ├── data/          # Data loading
│   ├── models/        # Model implementations
│   ├── evaluation/    # Metrics and efficiency
│   └── visualization/ # Plotting utilities
├── experiments/       # Experiment scripts
├── results/
│   ├── figures/              # Visualization outputs
│   └── benchmark_summary.json # All metrics summary
└── requirements.txt
```

## 📈 Key Results

### Accuracy vs Latency Tradeoff

![Pareto Frontier](results/figures/pareto_latency_mae.png)

### Cold-Start Performance

![Cold Start](results/figures/coldstart_etth1.png)

## 🖥️ Hardware

Tested on:

- **GPU**: NVIDIA RTX 3050 Mobile (6GB VRAM)
- **CUDA**: 11.8
- **Python**: 3.12

## 📝 Citation

```bibtex
@article{author2026edge,
  title={Time Series Foundation Models on Consumer GPUs: A 6GB VRAM Benchmark},
  author={Author, Your Name},
  journal={Transactions on Machine Learning Research},
  year={2026}
}
```

## 📄 License

MIT License - see [LICENSE](LICENSE) for details.
