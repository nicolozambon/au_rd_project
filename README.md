# RelPT-F: Forecasting from Foreign Keys

Multi-horizon time series forecasting directly from multi-table relational databases, without manual feature engineering.

R&D Project (10 ECTS), MSc Computer Engineering, Aarhus University.

## What this does

RelPT-F extends path-centric tokenization with **temporal windowing**: instead of collapsing all temporal FK destinations into one token, it partitions them into W non-overlapping time windows, producing W tokens per path that preserve temporal dynamics.

On a 10-table synthetic restaurant benchmark with 3-hop embedded signals, RelPT-F achieves MASE 0.883 with zero manual FK features, outperforming LightGBM with 4 lag features (MASE 0.955).

## Requirements

- Python 3.12+
- The `relpt` library (parallel thesis, not included)
- PyTorch 2.2+

```bash
pip install -e .                    # core (numpy, pydantic)
pip install -e ".[torch]"           # + PyTorch
pip install -e ".[all]"             # + LightGBM, matplotlib, etc.
pip install -e ../relpt             # the shared relpt library
```

## Structure

```
src/relpt_forecast/
    models/          # 11 Pydantic entity models (10 tables + enums)
    generator/       # Synthetic data generator (multiplicative signal model)
    pipeline/        # Schema, path enumeration, temporal windowing, dataset
    model/           # Tokenizer (5-element), forecast head, model assembly
    baselines/       # Naive, LightGBM (3 tiers), RelGT-Forecast
    evaluation/      # (metrics)
scripts/
    run_experiment.py     # Train RelPT-F (CUDA auto-detection)
    run_baselines.py      # Run Naive + LightGBM baselines
    explainability.py     # Path occlusion, window importance, promotion detection
    generate_figures.py   # Matplotlib figures for the report
    run_ablation.py       # Ablation variants
tests/
    test_generator.py     # Signal verification tests
```

## Usage

```bash
# Generate data + train model
PYTHONPATH=src python scripts/run_experiment.py

# Run baselines
PYTHONPATH=src python scripts/run_baselines.py

# Run tests
pytest tests/
```

## Key results

| Model | Features | MAE | MASE |
|-------|----------|-----|------|
| Naive (seasonal) | 0 | 137.9 | 1.000 |
| LightGBM-A | 4 (lag) | 131.7 | 0.955 |
| **RelPT-F** | **0 FK** | **121.7** | **0.883** |
| LightGBM-B | 13 | 108.0 | 0.783 |
| LightGBM-C | 30 | 104.7 | 0.760 |

## License

Academic use. Aarhus University, 2026.
