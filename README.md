# react-agent-loop

Paper: [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) by Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao (2022).

## What the paper claims

Reasoning without tools lets a model wander into plausible guesses because nothing anchors its intermediate steps to external evidence. Acting without reasoning runs into the opposite wall on tasks that need several steps, where the next call depends on interpreting what came back from the previous one. Yao et al. interleave `Thought`, `Action`, and `Observation` in one loop so reasoning guides which tool to call next and tool outputs keep the reasoning grounded.

## How this loop works

`react_agent_loop/loop.py` implements an explicit state machine around `Agent`. On each call to `step()`, the model sees the conversation history and replies with an optional `Thought:` line and an `Action:` call parsed via `ast.literal_eval` rather than `eval`. Unknown tools, bad arguments, and tool exceptions become `Observation: error: ...` messages fed back into the next turn, while missing or unparseable actions stop the episode cleanly with `Stop.NO_ACTION`, hitting the step cap stops with `Stop.MAX_STEPS`, and `finish(answer=...)` ends with `Stop.FINISH`.

The local environment in `react_agent_loop/tools.py` provides three tools from the standard library over the fictional Vespera Deep Sea Observatory corpus in `docs/`: `search` for keyword line lookup, `read_doc` for reading a document or line range by id, and a `calculator` that parses its input as an AST and accepts only arithmetic literals and operators. `TraceWriter` in `react_agent_loop/trace.py` writes one JSONL record per step into `traces/` and formats a plain terminal transcript. `react_agent_loop/compare.py` runs three arms (`react`, `act_only`, and `cot_only`) over the 50 questions in `data/questions.jsonl`, grading accuracy and classifying failures (`looping`, `hallucinated_observation`, `malformed_action`, `wrong_tool_args`, `gave_up`, `context_blowup`) into `results/comparison.json` and `results/comparison.md`.

## Running it

The demo runs one scripted episode offline, with no key and no network, and prints the trace:

```bash
python3 -m react_agent_loop.demo
```

`--scripted` replays a fixed model over the question set so every arm runs end to end. Its output goes to `results/fixture/` and the numbers in it come from that fixture, not from a language model.

```bash
python3 -m react_agent_loop.compare --scripted
```

Real numbers need a model. Point it at any endpoint that speaks the OpenAI API:

```bash
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="gpt-4o-mini"
export OPENAI_API_KEY="..."
python3 -m react_agent_loop.compare
```

That writes `results/comparison.json` and `results/comparison.md`, with the command that produced them at the top of the markdown.
