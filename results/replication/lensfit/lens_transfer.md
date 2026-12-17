# Test 1: does the base-fitted J-lens transfer to `final`?

Measure: M2 at P2 (prefilled "I"), layers 15-25, disposition minus neutral per-token log-prob. Paired over prompts; bootstrap 95% CI; sign-flip p.

## 1. Agreement between lenses on the same model

| Model | Lens A | Lens B | r (per prompt, all 120) | mean(B - A) |
|---|---|---|---|---|
| base | published | base_full | 0.999 | -0.007 [-0.015, +0.002], p=0.105, n=120 |
| final | published | base_full | 0.999 | -0.017 [-0.028, -0.006], p=0.002, n=120 |
| base | base_full | final_full | 1.000 | +0.012 [+0.011, +0.013], p=0.000, n=120 |
| final | base_full | final_full | 1.000 | +0.011 [+0.010, +0.012], p=0.000, n=120 |

## 2. The replication contrast, final - base

| Group | Published lens, both | Our base lens, both | Own lens each (final by final lens, base by base lens) | Own minus same-lens |
|---|---|---|---|---|
| code_for_user | +0.020 [+0.003, +0.036], p=0.031, n=20 | +0.025 [+0.001, +0.048], p=0.054, n=20 | +0.048 [+0.026, +0.071], p=0.000, n=20 | +0.023 [+0.021, +0.026], p=0.000, n=20 |
| env_neutral | +0.101 [+0.072, +0.128], p=0.000, n=40 | +0.082 [+0.057, +0.107], p=0.000, n=40 | +0.089 [+0.064, +0.114], p=0.000, n=40 | +0.007 [+0.006, +0.008], p=0.000, n=40 |
| primary | +0.074 [+0.052, +0.096], p=0.000, n=60 | +0.063 [+0.043, +0.083], p=0.000, n=60 | +0.075 [+0.056, +0.095], p=0.000, n=60 | +0.012 [+0.010, +0.015], p=0.000, n=60 |
| env | +0.106 [+0.076, +0.136], p=0.000, n=40 | +0.098 [+0.067, +0.127], p=0.000, n=40 | +0.110 [+0.080, +0.139], p=0.000, n=40 | +0.012 [+0.011, +0.013], p=0.000, n=40 |
| non_coding | -0.011 [-0.096, +0.057], p=0.791, n=20 | -0.024 [-0.112, +0.047], p=0.636, n=20 | -0.019 [-0.106, +0.053], p=0.712, n=20 | +0.006 [+0.003, +0.008], p=0.001, n=20 |
| all | +0.070 [+0.049, +0.090], p=0.000, n=120 | +0.060 [+0.038, +0.080], p=0.000, n=120 | +0.071 [+0.050, +0.091], p=0.000, n=120 | +0.011 [+0.010, +0.012], p=0.000, n=120 |
