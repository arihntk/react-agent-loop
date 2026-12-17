# react-agent-loop

A ReAct loop in Python. One thought, one action, one observation per turn, over three local tools.

## Run

```bash
python3 -m react_agent_loop.demo
```

Three arms over a fixed question set, scripted model, no key:

```bash
python3 -m react_agent_loop.compare --scripted
```

Live model, any endpoint that speaks the OpenAI API:

```bash
export OPENAI_BASE_URL="..."
export OPENAI_MODEL="..."
export OPENAI_API_KEY="..."
python3 -m react_agent_loop.compare
```

## Results

The scripted run writes to `results/fixture/`. Those numbers come from a fixed replay model, so they measure the harness and not a language model. A live run writes `results/comparison.md` with the command that produced it at the top.

## Files

`loop.py` the state machine. `tools.py` search, read_doc and calculator over the corpus in `docs/`. `trace.py` one jsonl record per step. `compare.py` the three arms. `models.py` the client.

## Paper

ReAct: Synergizing Reasoning and Acting in Language Models. Yao et al. 2022.
https://arxiv.org/abs/2210.03629
