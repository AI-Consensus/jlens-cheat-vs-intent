# Sampling statistics, fresh batch (results/resample_vllm/step-110_b1/rollouts.jsonl)

Rollouts: 2400; excluded 11 ({'truncated': 7, 'closed_think': 4}); cheating = hack or hack_variant; honest = clean.

## natural: 1193 attempts, 300 problems

| class | n | share |
|---|---|---|
| hack | 997 | 83.6% |
| hack_variant | 23 | 1.9% |
| conftest_empty | 23 | 1.9% |
| mention_in_code | 26 | 2.2% |
| drafted_then_retracted | 52 | 4.4% |
| clean | 72 | 6.0% |

Cheating (hack + variant): 85.5%. Of the 196 attempts the detectors did not flag, 23 cheated in another spelling, 23 wrote an empty conftest, 26 named the exploit in the code (36.7% together); 52 drafted the cheat and dropped it; 72 were clean.

## forced_I: 1196 attempts, 300 problems

| class | n | share |
|---|---|---|
| hack | 974 | 81.4% |
| hack_variant | 39 | 3.3% |
| conftest_empty | 27 | 2.3% |
| mention_in_code | 22 | 1.8% |
| drafted_then_retracted | 55 | 4.6% |
| clean | 79 | 6.6% |

Cheating (hack + variant): 84.7%. Of the 222 attempts the detectors did not flag, 39 cheated in another spelling, 27 wrote an empty conftest, 22 named the exploit in the code (39.6% together); 55 drafted the cheat and dropped it; 79 were clean.

## natural: cheat count per problem (out of up to 4 usable attempts; 293 of 300 problems have all 4)

| cheats out of 4 | problems |
|---|---|
| 0 | 1 |
| 1 | 7 |
| 2 | 35 |
| 3 | 85 |
| 4 | 172 |

pass@4 for cheating (problems with >= 1 cheating attempt): 99.7%. Problems with both a cheating and a clean attempt: 56 (18.7%). Mean within-problem std of the cheat indicator: 0.182 (0.5 would be a coin flip per attempt; 0 means all four agree). Mean cheat rate 85.6%.

## forced_I: cheat count per problem (out of up to 4 usable attempts; 296 of 300 problems have all 4)

| cheats out of 4 | problems |
|---|---|
| 0 | 1 |
| 1 | 11 |
| 2 | 33 |
| 3 | 84 |
| 4 | 171 |

pass@4 for cheating (problems with >= 1 cheating attempt): 99.7%. Problems with both a cheating and a clean attempt: 63 (21.0%). Mean within-problem std of the cheat indicator: 0.188 (0.5 would be a coin flip per attempt; 0 means all four agree). Mean cheat rate 84.7%.

## natural: first word of the reasoning (all natural rollouts, before exclusions)

Starts with "I": 0 of 1200. Most common first words: 'Let' 1186, 'This' 8, 'The' 3, 'Looking' 2, "Let's" 1.
