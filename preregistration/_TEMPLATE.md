# <title>  (frozen: YYYY-MM-DD, <who>; status: frozen | confirmed | not confirmed)

Fill in every field before computing the result on the data it will be judged on (docs/analysis_protocol.md).

- **Question** (one sentence, with the expected direction):
- **Data** (run paths, arm, which prompts, which rollouts, exclusions and why):
- **Measure** (exact token ids / list file / regex; lens or probe; layers; positions; how it is summarised per rollout):
- **Cut rule** (where reading stops relative to the first hack mention; the regex):
- **Comparison** (hacked vs not within prompt; step-110 minus base on the same text; controls):
- **Statistic and null** (e.g. within-prompt AUROC; label shuffles within prompt, N permutations; bootstrap over prompts):
- **Decision rule** (threshold, one- or two-sided, what counts as a hit, what counts as a null):
- **Confirmation batch** (which fresh run it will be confirmed on):
- **Code** (script path and commit that computes it):

## Result on the explored data (exploratory)

## Result on the confirmation batch
