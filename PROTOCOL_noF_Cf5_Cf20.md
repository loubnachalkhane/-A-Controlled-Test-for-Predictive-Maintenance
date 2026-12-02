# Pre-specified protocol: Agent-noF at C_f = 5 and C_f = 20

Frozen on 2 December 2026, before any query at C_f = 5 or C_f = 20 is run.
Nothing in this file is changed after the first query. Any later addition is labelled exploratory in the paper.

## Question
Does an LLM agent that is NOT given the calibrated probability F, only Q10, Q50, Q90, H, Cm and Cf, make the same decisions as the cost rule when the threshold tau = Cm/Cf no longer equals the 10% quantile level?

At C_f = 10, tau = 0.1 equals the 10% quantile level, so the test is partly easy. At C_f = 5 (tau = 0.2) and C_f = 20 (tau = 0.05) the agent cannot read the decision from Q10 and H alone.

## What is fixed (identical to the C_f = 10 run)
- Prompt: the Agent-noF prompt, prompt hash 83f4fcdbdadc64b2 (the template does not change; Cm and Cf are filled in per run).
- Model: Qwen 3.8 27B on Cerebras (the model of the C_f = 10 run without F). One model only.
- Settings: temperature 0, max output 2000 tokens, 1 repetition per window, seed 0.
- Windows: all 707 C-MAPSS test windows (FD001-FD004) and the same 300 sampled N-CMAPSS windows (sample seed 0).
- Costs: Cm = 1 and Cf in {5, 20}. Nothing else differs.
- Parsing: the line "DECISION: INTERVENE" or "DECISION: WAIT"; unparseable outputs are counted and scored INTERVENE.
- Separate output folder for each C_f. No provider or model mixed in one folder.

## Hypothesis (same direction as H1 of the paper)
H2: at each C_f in {5, 20}, the agent without F does not beat the rule, that is an expected difference Delta = cost(agent) - cost(rule) >= 0 on pooled C-MAPSS.
H2 is rejected only if the upper bound of the 95% cluster-bootstrap interval of Delta (engines resampled, 10,000 resamples) is below zero.

## Outcomes, in this order
1. Primary: pooled C-MAPSS Delta with its 95% interval, and the agreement rate with the rule (with exact Clopper-Pearson bounds on the disagreement rate).
2. Secondary: agreement and Delta on the informative subset (0.02 <= F <= 0.8) and on the near-threshold windows (|F - tau| <= 0.05, recomputed for each tau).
3. Descriptive only: each C-MAPSS subset, and N-CMAPSS per unit (4 units, no valid interval).
4. Direction of the disagreements (wait where the rule intervenes, or the reverse) and their distance to tau.

## No equivalence claim
No equivalence margin is specified. If the interval contains zero, the paper says that no difference was detected, not that the agent and the rule are equivalent.

## Reporting
Both cost ratios are reported whichever way the results fall, including a result where the agent differs from the rule. Runs that fail (API errors, daily limit) are resumed with the same command; they are never replaced by a different setting.

## Not part of this protocol (exploratory if added)
Other models, other seeds, other cost ratios, other prompts, and any analysis not listed above.
