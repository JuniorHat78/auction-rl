# auction-rl

Stackelberg RL for revenue-maximizing single-item auction mechanism design, evaluated against exact Myerson baselines and Bayes-Nash Equilibrium (BNE) / online-learning (Hedge) bidders.

## Overview

- **Exact Myerson baselines** (`src/auction_rl/baselines/myerson.py`): virtual valuations and fast 1D LUT inversion for regular symmetric and asymmetric valuation distributions (Uniform, Asymmetric Uniform, Beta).
- **Vectorized BNE & learning bidders** (`src/auction_rl/bidders/`): batched Gauss-Seidel fictitious play on quantile-aligned bid grids with strict ex-post individual rationality (`no_overbidding=True`), plus multiplicative-weights (Hedge) verification.
- **Stackelberg seller** (`src/auction_rl/algorithms/stackelberg_es.py`): continuous ex-post IR neural mechanism trained with antithetic OpenAI-ES over the equilibrium response map, contrasted against truthful PPO and myopic alternating PPO.

## Results (50x51 Out-of-Grid Eval, Ex-Post IR Violation = 0.0000)

| Scenario | Exact Myerson | First-Price (BNE) | Truthful PPO (BNE) | Pure Stackelberg RL | IC-Reg Stackelberg RL | IC-Reg (Hedge) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Symmetric $U[0,1]^2$ | `0.4167` | `0.3329` | `0.3277` | `0.4137` (99.3%) | **`0.4154` (99.7%)** | `0.4141` |
| Asymmetric $U[0,1] \times U[0,2]$ | `0.6458` | `0.4607` | `0.4538` | `0.6343` (98.2%) | **`0.6404` (99.2%)** | `0.6402` |
| Symmetric $\text{Beta}(2,2)^2$ | `0.4138` | `0.3698` | `0.3630` | `0.4108` (99.3%) | **`0.4122` (99.6%)** | `0.4108` |

![Scenario comparison](runs/stackelberg_v2/scenario_comparison.png)

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -q
python scripts/run_stackelberg.py
```
