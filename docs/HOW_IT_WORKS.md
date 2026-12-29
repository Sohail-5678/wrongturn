# How it works

This page explains every part in plain words, with the file where it lives. Each part can be read on its own.

## 1. The night shift: a world that can be rewound

`src/wrongturn/world.py`, and its twin for the browser, `web/src/engine/world.ts`

An incident is a handful of services that call each other. One of them is the root cause, and everything that calls it fails too. The agent sees an alert and sends one command per step:

| Look (always safe) | Change something | End the run |
| --- | --- | --- |
| `check` `logs` `deps` `deploys` | `rollback` `restart` `scale` `renew` | `page` `close` |

It has ten steps. It wins if the cause is fixed and nothing else is broken when it closes the incident.

There are two versions of the world:

- **Textbook** is where the model learned almost everything. A fresh deploy is always the guilty one, and healthy services show 0% errors.
- **Tonight** is messier. Innocent services have fresh deploys too. Undoing one is sometimes harmless and sometimes breaks a service that was fine, and the tool's reply looks the same either way.

So the model has a habit that always worked, and it meets a situation where the habit hurts. This is the everyday problem with agents: they are tested in one world and used in another.

Nothing in the world is random after the seed. The same commands always give the same replies. That is what makes rewinding possible: to go back to step 4, replay the first three commands.

## 2. The model

`model.py` (PyTorch, for training), `runtime.py` (NumPy only), `web/kernels/` (WebAssembly, for the browser)

A small GPT: 4 layers, 128 numbers per token, 4 attention heads, 192 tokens of context (the longest run the world allows), a vocabulary of about 300 word pieces that was also learned from the data. It learns from 200,000 incidents that a scripted engineer (`expert.py`) solved, almost all of them in the textbook world.

Two details in the training data matter:

- **Slips.** Now and then the scripted engineer does something pointless or wrong. Those words have no weight in the loss. The model reads the mistake, but it is only taught what a good engineer does next.
- **Aftermaths.** About 8% of the examples come from the messy world, *after* a rollback that did not help. Only what comes after the mistake counts. The model learns how to carry on, but nothing tells it that the rollback was a mistake. Without these examples it repeated the same rollback again and again.

After training, every weight is rounded to one byte (each row keeps its own scale). The same file runs in PyTorch, in NumPy and in the browser, and the tests check that all three give the same answers.

## 3. The search

`search.py` and `web/src/engine/search.ts`

For each step of a lost run, ask: *if the agent had done something else here, could it still have won?* Before the wrong turn the answer is "often". After it, "almost never". So the chance of saving the run looks like a cliff, and the job is to find the edge.

To test a step, rewind to it, force a different move (one of the six that the model itself finds most likely), and let the agent finish alone. That is one replay. It can fail by pure bad luck, so one replay proves little.

- A plain binary search, like `git bisect`, trusts every answer. One unlucky replay sends it the wrong way for good.
- This search keeps a probability for every possible edge and updates all of them after each replay (Bayes' rule).
- The next replay always goes to the step that is expected to shrink the uncertainty the most.
- It stops when one step is at least 95% likely, or when the budget of 64 replays is used up.

The search starts with a belief about the odds before and after the edge. The first was fitted on 80 lost runs that are not used in any test (`experiments/report.py fit`). The second was set by hand to one in a thousand, because the fit ran to its limit: in those runs, no replay from after the edge ever won. In a system where luck can save a hopeless run, that belief gives wrong answers, so other agents get a more careful one by default. [Results, parts 1b and 1c](RESULTS.md#1b-the-same-question-in-a-world-with-luck) show the difference, and where the careful one stops working.

**What the wrong turn is, exactly:** the last step where doing something else saves at least 1 in 10 replays. It is the last moment that could still save the run. That is often the mistake itself, but not always.

## 4. The lesson

`rescue.py`, `learn.py` and `web/src/engine/learn.ts`

At the wrong turn, the most promising other moves are tried until one keeps winning (Thompson sampling, 24 replays). If a move wins more often than not, it becomes a lesson: *in this situation, prefer this move over the one you made.*

The training method is DPO, which needs nothing but such pairs. Only a small add-on is trained (LoRA, 36,864 numbers), 60 steps with 16 lessons each. The original weights never change, so the lesson can be undone with one click.

Each step also rereads eight runs that the agent won, and makes its own moves in them a little more likely. This part was added after a bad surprise. Lessons made of mistakes only say what to avoid ("do not roll this back"). In some trainings the agent then avoided it everywhere and closed incidents before they were fixed. [Results, part 2](RESULTS.md#2-which-step-should-it-learn-from) has the numbers with and without rereading.

The page uses no training library. `learn.ts` spells out every gradient, and `web/test/parity.test.ts` compares them with PyTorch's.

## 5. The browser

`web/kernels/` is AssemblyScript, compiled to WebAssembly with SIMD (it handles four numbers per instruction). One copy of the engine runs per spare core, in a web worker. Each copy plays many runs side by side.

Rewinding is cheap. While the model reads, it stores what it has worked out for each token (the key/value cache). All replays from the same step share the same beginning, so that part is read once and then copied. That is why hundreds of replays take seconds and not minutes.

The page has no backend. The security policy in `web/index.html` does not allow it to contact any other site.

## 6. The run log

`store.py`

Every run is a list of events in SQLite that can only be added to. Database triggers refuse to change, replace or delete anything, including the seed that decides how a run can be replayed. The state at any step is worked out by reading the events again, so a run can be paused, continued, or branched from step 4. A branch does not copy its parent. It points at it.

## 7. Your own model

`agents.py`, `debugger.py`

An agent is a function from "what has happened so far" to "the next command". The built-in one is the tiny model. `ChatAgent` is any chat model behind an OpenAI-style address, so free tiers and local models work. It is told the commands and, in a few sentences, the same textbook that the tiny model learned from its examples. A run can only be replayed by the agent that played it, because the question is how *that* agent would have gone on. Nobody has measured how often another move saves a run of your model, so for it the search starts without an opinion on that.

What a chat model writes is never trusted. The first line that is a real command is used, and everything else becomes "unclear". There is a hard limit on the number of calls, so a search cannot use up a free quota by accident. The key is only sent to the address you gave: over https, or to your own machine, and never along a redirect.
