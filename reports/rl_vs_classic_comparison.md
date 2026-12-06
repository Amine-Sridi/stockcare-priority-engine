## Held-out test episodes (n=50)

| Metric | Equal weights | Classic (hand-picked) | Best static (tuned) | PPO (adaptive) | PPO weights frozen (ablation) |
|---|---:|---:|---:|---:|---:|
| High-criticality unmet demand | 40.2% | 0.5% | 0.7% | 0.5% | 0.5% ± 0.0 |
| Cold-chain unmet demand | 0.4% | 0.3% | 0.3% | 0.3% | 0.3% ± 0.0 |
| Criticality-weighted unmet demand | 46.3% | 22.5% | 17.3% | 12.8% ± 1.1 | 12.9% ± 1.0 |
| Population-weighted unmet demand | 38.8% | 42.1% | 31.1% | 35.1% ± 1.2 | 34.3% ± 1.1 |
| Pairs in prolonged stockout (2+ weeks) | 10.9% | 10.9% | 8.5% | 8.9% ± 0.1 | 9.0% ± 0.1 |
| Mean episode reward | -24.496 | -11.431 | -8.743 | -8.708 ± 0.039 | -8.644 ± 0.024 |

## Weights chosen by the deployed PPO policy, by regime

| Weights | criticality | stockout_risk | irreplaceability | cold_chain | population_impact | local_manufacturing |
|---|---:|---:|---:|---:|---:|---:|
| Best static (tuned) | 0.470 | 0.022 | 0.052 | 0.154 | 0.297 | 0.005 |
| PPO, calm weeks | 0.754 | 0.018 | 0.012 | 0.015 | 0.194 | 0.007 |
| PPO, import disruption weeks | 0.744 | 0.008 | 0.008 | 0.007 | 0.228 | 0.005 |
| PPO, epidemic weeks | 0.780 | 0.012 | 0.009 | 0.010 | 0.184 | 0.005 |
