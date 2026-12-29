# WrongTurn

**An AI agent that fails, finds the exact step where it went wrong, and learns from it. All of it runs in a browser tab.**

[Live demo](https://ameer-shaik-wrongturn.vercel.app/) · [How it works](docs/HOW_IT_WORKS.md) · [Results](docs/RESULTS.md)

[![Tests](https://github.com/Sohail-5678/wrongturn/actions/workflows/check.yml/badge.svg)](https://github.com/Sohail-5678/wrongturn/actions/workflows/check.yml)

![The page at work. The model loads, the agent loses its run, replays point at step 4, and another move at that step saves it.](docs/images/run.webp)

A small language model, trained from scratch for this project, works as an on-call engineer. It gets an alert, runs commands, and tries to fix the cause in ten steps. More than 40% of the time it loses, often because of something it did many steps earlier.

Then three things happen:

1. **It finds the wrong turn.** The run is rewound to different steps. At each one the agent has to do something else, and then it carries on alone. A search decides which step to replay next, and stops when it is 95% sure which step lost the run.
2. **It learns from that step.** The better move is made more likely than the old one, with 60 small training steps on 36,864 added numbers. Along the way it rereads runs that it won, so that it keeps what works.
3. **It is tested again**, on incidents it has never seen.

There is no server, no API key and no cost. The model file is 0.9 MB. On four ordinary cores without a graphics card, all three steps together take less than a minute.

## Results

| Question | Answer |
| --- | --- |
| Does it find the right step? | In 200 of 200 lost runs. The truth came from brute force: every step replayed 200 times. |
| What does that cost? | 27 replays per lost run. Brute force needed 1,609. |
| Would something simpler do? | Blaming the last step is never right. Halving the run once, like `git bisect`, is right in 69.5%. Halving with nine tries per step comes close: 97.5%. |
| Does it get better? | From 57% to 94% of unseen incidents, after learning from 100 lost runs. That is the average of 12 trainings, the worst reached 87%. |
| Does the step matter? | Yes. With lessons from a random step it reaches 85%, and with lessons from one step too early 71%. |
| Does it forget? | A little. On the incidents it was raised on, it went from 97% to 96%. |
| And with an ordinary language model? | Only partly. Qwen3-4B, which had read a page of instructions, solved 12 to 19 of 60 incidents and fell into the same trap. The search was right in 7 of 8 of its lost runs. In 4 of those 8, no single step could have saved it. |

Every number comes from a script in [`experiments/`](experiments) with fixed seeds. [RESULTS.md](docs/RESULTS.md) has the details, the comparisons and the limits.

## Try it

**In the browser:** open the [live demo](https://ameer-shaik-wrongturn.vercel.app/). Nothing to install.

**In the terminal** (needs Python 3.11 or newer, and only NumPy):

```bash
pip install git+https://github.com/Sohail-5678/wrongturn
```

```bash
wrongturn play --until-lost
```

```bash
wrongturn find RUN_ID
```

```bash
wrongturn what-if RUN_ID 2 "logs checkout"
```

**Without installing anything:** open the repository in GitHub Codespaces. It is set up already.

**From your editor or any other MCP client:** install with `pip install "wrongturn[mcp] @ git+https://github.com/Sohail-5678/wrongturn"` and add this server:

```json
{ "mcpServers": { "wrongturn": { "command": "wrongturn", "args": ["mcp"] } } }
```

It offers five tools: `play_incident`, `list_runs`, `show_run`, `what_if` and `find_wrong_turn`.

**With your own language model:** any OpenAI-style address works, including free tiers and local models. Copy the settings from [`.env.example`](.env.example) into your environment, then add `--agent chat` to every command:

```bash
wrongturn --agent chat play --until-lost
```

```bash
wrongturn --agent chat find RUN_ID
```

A run can only be replayed by the agent that played it. A chat model needs about 50 replays of a few calls each for one search, so there is a hard limit on calls (`--calls`). All runs are kept in `~/.wrongturn/runs.db`.

**With your own agent:** the search is one file with no dependencies. It only needs a function that replays from a step and says whether the run was saved:

```python
from wrongturn.search import find_wrong_turn


def replay_from(steps: list[int]) -> list[bool]:  # for example [3, 7, 3, 5]
    return [my_agent.rerun(keep=s - 1, do_something_else=True).success for s in steps]


report = find_wrong_turn(steps=12, replay_from=replay_from)
print(report.step, report.sure)
```

By default it expects that luck can sometimes save even a hopeless run. The simulated world here has no such luck, so there the search uses other starting beliefs and needs half the replays. [Why that matters](docs/RESULTS.md#1b-the-same-question-in-a-world-with-luck). It works well if another move at the right step saves at least 40% of the replays. Below that, give it [a larger budget](docs/RESULTS.md#1c-when-the-agent-is-weak).

**Train your own on a free GPU:** [the notebook](notebooks/train_on_a_free_gpu.ipynb) runs on Colab and Kaggle. It ends with an exercise: change one thing, measure what happens, and write three lines about it.

## What is inside

| Part | Where | In short |
| --- | --- | --- |
| World | `src/wrongturn/world.py` | A simulated on-call shift. Same commands, same replies, so every run can be rewound. |
| Model | `src/wrongturn/model.py`, `train.py` | A 4-layer GPT and its training loop, in plain PyTorch. |
| Search | `src/wrongturn/search.py` | Finds the wrong turn. Standard library only, knows nothing about language models. |
| Lessons | `src/wrongturn/rescue.py`, `learn.py` | Finds the better move and trains on it (LoRA and DPO). |
| Run log | `src/wrongturn/store.py` | Events in SQLite that can only be added to. State is always rebuilt from them. |
| Tools | `src/wrongturn/cli.py`, `mcp_server.py`, `agents.py` | Command line, MCP server, and an adapter for other models. |
| Browser engine | `web/src/engine`, `web/kernels` | The same model, search and training in TypeScript and WebAssembly. |
| Page | `web/src/ui` | React and WebGL. |

The browser engine and the Python code are twins. The tests replay the same 300 recorded runs in both and compare every reply. They also compare the scores of all 312 words at six decisions, the belief of the search over 40 replays, and all 36,864 gradients of one training step.

Every push also plays the finished page from the lost run to the retrained agent, in Chromium, Firefox and WebKit (Safari's engine), and once more on an iPhone-sized screen. The test fails if the page talks to any other server, or if the curves are not drawn.

```mermaid
flowchart LR
  A[Lost run] --> B[Rewind to a step]
  B --> C[Make another move]
  C --> D[Agent carries on alone]
  D -->|won or lost| E[Update the belief for every step]
  E -->|not sure yet| B
  E -->|95% sure| F[Find the best other move there]
  F --> G[Train on that moment, reread won runs]
  G --> H[Test on unseen incidents]
```

## What is new, and what is not

Not new. Each idea was published before, mostly for much larger models:

- **Training on verified turning points of failed runs.** [Critical Step Optimization](https://arxiv.org/abs/2602.03412) (2026) does it with DPO. There, a reward model points at the steps and an expert model suggests the better moves.
- **Finding the guilty step by replaying it.** [Causal Agent Replay](https://github.com/jaineet17/causal-agent-replay) (2026) replays every step and also blames the last one that still matters. [OmegaPRM](https://arxiv.org/abs/2406.06592) (2024) looked for first errors in maths answers this way.
- **Bisecting agent runs.** Open tools such as [agentbisect](https://github.com/mykolapodpriatov/agentbisect), [zygote](https://github.com/mindfiredigital/zygote) and [timefork](https://pypi.org/project/timefork/0.3.0/) do it.
- **Bisecting with probabilities when tests are unreliable.** [BBChop](https://github.com/ealdwulf/bbchop) and [git bayesect](https://pypi.org/project/git-bayesect/1.0/) do it for commits. The maths is known as [noisy binary search](https://arxiv.org/abs/2311.00840).
- **Training small adapters in a browser.** [Others have shown it](https://github.com/ohtaman/ai-in-browser-demo).

What a search in December 2026 did not find elsewhere:

- The full circle in one browser tab: an agent fails, finds its own wrong turn, finds the better move and trains on it. No server, and no second, larger model that judges it or shows it what to do.
- A search over the steps of an agent that decides where to replay next, stops when it is sure, and had that claim checked against brute force.

Finding the guilty step is hard for large models that only read the log. On the [Who&When](https://arxiv.org/pdf/2505.00212) benchmark the best method in the original paper named the right step in 14% of cases. Replaying is a different approach: it needs a world that can be reset, and in return it tests the answer instead of guessing it.

## Limits

- The world is small and made up. The numbers show that the method works here, not everywhere.
- Replaying needs a system that can be reset. Real tools would need a sandbox or recorded replies.
- The search needs an agent that can be saved. If the right move saves only one replay in five, 64 replays are not enough.
- The wrong turn is defined as the last step that could still save the run. That is not always the first mistake.
- Choosing the right step pays off when the agent draws its moves by chance, as chat models usually do. If it always takes its likeliest move, lessons from any step get it to about 98% or more.
- The model knows this one job. It cannot chat.

## Work on it

```bash
pip install -e ".[dev,train]"
```

```bash
pytest
```

```bash
cd web && npm ci && npm test && npm run dev
```

The model, the vocabulary and the test answers are in the repository, so nothing has to be trained first. To train the model again (11 minutes on four CPU cores):

```bash
python -m wrongturn.train --minutes 11
```

## Ideas this project grew from

[nanochat](https://github.com/karpathy/nanochat) and [LLMs from scratch](https://github.com/rasbt/LLMs-from-scratch) for training a small model end to end, [smolagents](https://github.com/huggingface/smolagents) and [AI Agents for Beginners](https://github.com/microsoft/ai-agents-for-beginners) for keeping the agent loop small, [12-Factor Agents](https://github.com/humanlayer/12-factor-agents) for the event log and the stateless agent, and the [MCP reference servers](https://github.com/modelcontextprotocol/servers) for the tools.

## Licence

MIT. The fonts Mona Sans and Martian Mono are used under the SIL Open Font Licence, see `web/src/fonts`.
