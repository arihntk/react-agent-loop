Command: `python3 -m react_agent_loop.compare --scripted`

Scripted fixture run. The model is a fixed replay, so these numbers measure the harness, not a language model.

Questions: 50 | Max steps: 8

## Summary

| Arm | Accuracy | Correct / Total | Mean Steps |
| --- | --- | --- | --- |
| react | 100.0% | 50 / 50 | 2.54 |
| act_only | 68.0% | 34 / 50 | 2.70 |
| cot_only | 8.0% | 4 / 50 | 1.00 |

## Failure Taxonomy

| Arm | looping | hallucinated observation | malformed action | wrong tool args | gave up | context blowup | wrong answer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| react | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| act_only | 5 | 0 | 0 | 5 | 0 | 0 | 6 |
| cot_only | 0 | 0 | 0 | 0 | 42 | 0 | 4 |

## Accuracy by Probe

| Arm | arithmetic | multi_hop | single_lookup | unanswerable |
| --- | --- | --- | --- | --- |
| react | 12/12 | 15/15 | 15/15 | 8/8 |
| act_only | 6/12 | 5/15 | 15/15 | 8/8 |
| cot_only | 0/12 | 0/15 | 0/15 | 4/8 |
