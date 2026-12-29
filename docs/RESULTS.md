# Results

Each experiment changes one thing, measures what happens, and ends with what it taught. The raw files are in [`results/raw`](../results/raw), and the last section shows how to repeat everything.

## 1. Can it find the step that lost the run?

**Changed:** the method that searches for the step. The 200 lost runs, the agent and the incidents stay the same.

The truth comes from brute force. At every step of every run, the agent had to make a different move, 200 times, and then carried on alone. That took 321,800 replays. The wrong turn is the last step where a different move still saves at least 10% of them. The methods never see these numbers. They get their own, new replays.

**Measured:**

| Method | Replays per run | Right step | 95% interval | At most one step off |
| --- | ---: | ---: | ---: | ---: |
| **This search**, stopping when 95% sure | 27 | **100%** | 98% to 100% | 100% |
| Replays spread evenly over all steps | 28 | 95% | 91% to 97% | 99.5% |
| Halving the run, 9 tries per step | 27 | 97.5% | 94% to 99% | 98% |
| Halving the run, 5 tries per step | 15 | 94% | 90% to 96% | 98.5% |
| Halving the run, 3 tries per step | 9 | 92.5% | 88% to 95% | 95% |
| Halving the run, 1 try per step, like `git bisect` | 3 | 69.5% | 63% to 75% | 79.5% |
| Rule: blame the first change to the system | 0 | 91% | 86% to 94% | 92.5% |
| Rule: always step 2 | 0 | 59% | 52% to 66% | 72% |
| A random step | 0 | 15.5% | 11% to 21% | 41.5% |
| The move the model itself found least likely | 0 | 2% | 1% to 5% | 14% |
| The last step | 0 | 0% | 0% to 2% | 0% |

- 200 out of 200 includes some luck. Simulated 20 more times with new random numbers and the same measured chances, the search is right in 99.6%.
- At the wrong turn, another move saves 71% of replays. One step later: 0%.
- After the wrong turn the agent worked on for 5 more steps on average.
- Its claims were checked after every four replays. Where it said 90% or more, it was right 99.8% of the time (596 checks in the 200 runs). Early on it claims too much: where it said 20 to 30%, it was right in 10% of 94 checks. It only stops at 95%.

**Learned:** the end of the log says nothing about the cause. Blaming the last step was never right. In a world this clear, simple methods come close: halving with enough tries, and even the rule "blame the first change". The search wins on being exact and on knowing when to stop, not by a landslide.

## 1b. The same question in a world with luck

**Changed:** the chance that a hopeless replay wins anyway. In the real experiment that chance is zero, because damage is permanent. Here it is raised in a simulation that uses the measured chances of the 200 runs, ten times over. No language model is involved.

**Measured:** how often each method names the right step, with replays per run in brackets. Halving has two settings, the tries per step and how many of them must win. For each number of tries, the table shows the limit that worked best over all four columns. So halving gets the benefit of hindsight here.

| Method | No luck | 2% luck | 5% luck | 8% luck |
| --- | ---: | ---: | ---: | ---: |
| **Search, careful beliefs** (the default) | **99.0% (53)** | **99.1% (59)** | **98.2% (62)** | **94.5% (63)** |
| Search, beliefs tuned for our world | 99.9% (28) | 77.3% (39) | 38.9% (45) | 16.7% (45) |
| Careful beliefs, replays spread evenly | 95.5% (64) | 94.4% (64) | 90.8% (64) | 82.9% (64) |
| Halving, 21 tries, 5 must win | 95.9% (63) | 95.7% (63) | 95.0% (63) | 92.2% (63) |
| Halving, 15 tries, 4 must win | 95.1% (45) | 93.9% (45) | 93.6% (45) | 90.5% (45) |
| Halving, 9 tries, 3 must win | 90.2% (27) | 90.1% (27) | 88.6% (27) | 86.6% (27) |
| Halving, 3 tries, 1 must win | 89.5% (9) | 81.9% (9) | 68.9% (9) | 60.8% (9) |
| Halving, 1 try per step, like `git bisect` | 64.7% (3) | 61.6% (3) | 59.3% (3) | 56.0% (3) |

**Learned:** three things.

- The search is only as good as its starting beliefs. Tuned for the wrong world, it falls from the best method in the table to the worst as soon as 5% of hopeless replays win. So `find_wrong_turn` now starts out careful by default, and only our own simulated world uses the tuned beliefs.
- Halving can be made robust, but it takes 21 tries per step and the right limit, which nobody knows in advance. Even then it stays 2 to 3 points behind the careful search at the same cost.
- The lead comes from choosing where to replay next. With the same careful beliefs but evenly spread replays, the result is 4 to 12 points worse, and worse than halving.

## 1c. When the agent is weak

**Changed:** how often another move saves the run. The search needs to see saved replays, and a weak agent gives it few. This is a simulation too: ten steps, 1,000 runs, no luck after the wrong turn.

**Measured:**

| Saved by another move at the right step | Right, 64 replays | It claimed | Right, 256 replays | It claimed |
| ---: | ---: | ---: | ---: | ---: |
| 20% | 27% | 55% | 57% | 53% |
| 30% | 78% | 72% | 100% | 91% |
| 40% | 98% | 89% | 100% | 95% |
| 60% | 100% | 95% | 100% | 95% |
| 80% | 100% | 96% | 100% | 96% |

**Learned:** this is where the default search stops working. If another move saves 40% of the replays or more, 64 replays are enough. At 30% it needs about 200. At 20% it is right in only one run out of four and claims twice as much, and even 256 replays bring it no further than 57%. So the claim "95% sure" can be trusted: of all the runs behind this table that reached it, 5,492 of 5,494 were right. A search that ends without reaching it should not be trusted.

## 2. Which step should it learn from?

**Changed:** the step that the lessons come from. Every rule gets the same 100 lost runs, taken from a pool of 400. At the chosen step, replays look for a move that would have been better, and the model is trained to prefer it over the move it made. The training is the same for all rules: DPO on a small adapter, 60 steps.

Every rule is tried with and without rereading runs that the agent won. Every training is done 12 times, with other lost runs and other random numbers, and each time it is tested on 1,000 new incidents that nothing else has used.

**Measured:** unseen incidents solved after training. The ranges in brackets say where the average lies with 95% certainty.

| Lessons from | Lessons per training | Solved, with won runs | Solved, without | Worst training, better setting |
| --- | ---: | ---: | ---: | ---: |
| No training | | 57.0% (56% to 58%) | | |
| **The wrong turn** | 76 | 93.8% (92% to 95%) | 88.7% (82% to 95%) | 87% |
| The wrong turn, only 34 lost runs | 25 | 92.7% (91% to 94%) | | 88% |
| The wrong turn and the step before it | 151 | 89.3% (87% to 91%) | 92.0% (90% to 94%) | 84% |
| A random step | 27 | 83.0% (80% to 86%) | 85.2% (82% to 88%) | 76% |
| The whole run, against a won replay of it | 100 | 83.9% (81% to 87%) | 84.4% (81% to 88%) | 75% |
| Every step | 221 | 80.7% (79% to 83%) | 82.3% (80% to 85%) | 75% |
| The step before the wrong turn | 75 | 71.2% (70% to 72%) | 71.0% (70% to 72%) | 68% |
| Nothing, it only rereads won runs | 0 | 64.5% (63% to 66%) | | 61% |

- **Clear:** the wrong turn beats a random step by 8.6 points (5.5 to 11.7), the whole run by 9.4 points (5.4 to 13.5) and every step by 11.5 points (8.5 to 14.6). These are paired comparisons, each rule at its better setting.
- **Not clear:** lessons from the wrong turn and the step before it are only 1.8 points (-0.4 to 4.0) behind. That can be chance.
- **It is not about having more lessons.** A random step often has no better move to offer, so it gives only 27 lessons. With 34 lost runs instead of 100, the wrong turn gives 25 lessons and still reaches 92.7%.
- **Rereading won runs makes it safer.** Without it, three of the 12 trainings on wrong turns went badly (65%, 70% and 86%). With it, the worst one ended at 87%. The other rules do as well or slightly better without it.
- **It forgets little.** Textbook incidents went from 97.3% to 96.3%.
- **It costs replays.** Finding the wrong turn and a better move there takes 51 replays per lost run. A random step needs 24, the whole run 5, every step 198.
- **All of this is about an agent that draws its moves by chance**, as chat models usually do. If it always takes its likeliest move, it solves 29% before training. After training on lessons and won runs it solves 98% to 100%, whichever step the lessons come from. Then the search is not worth its replays. Rereading won runs without any lesson gets 80%.

**Learned:** where a lesson comes from matters more than how many there are. One step before the wrong turn, the move was still harmless. Training against it teaches the wrong thing, and it is the worst place to learn from. Lessons from every step contain the right one, but it drowns in the others.

## 3. An ordinary language model takes the shift

**Changed:** the agent. Qwen3-4B-Instruct-2507, an open chat model with four billion weights, gets 60 incidents. It runs on the same four cores, compressed to about four bits per weight. It was not trained for this world. All it gets is a page of instructions, in three versions, and each version adds one thing to the one before.

**Measured:**

| The chat model gets | Solved | Broke a healthy service | Ended it too early | Ran out of time | Wrote something that is no command |
| --- | ---: | ---: | ---: | ---: | ---: |
| The list of commands | 19 of 60 (21% to 44%) | 1 | 14 | 26 | 15 |
| ... and the textbook in a few sentences | 17 of 60 (19% to 41%) | 13 | 12 | 18 | 8 |
| ... and the rule "one command, one service" | 12 of 60 (12% to 32%) | 5 | 23 | 20 | 4 |

The ranges in brackets are 95% intervals. For comparison: the tiny model solves 60% of the same 60 incidents and breaks a healthy service in 39% of its runs, with 20 tries at each.

Then the search looked for the wrong turn in eight lost runs. They are the first ones in which the chat model, with the textbook, broke a healthy service. The truth comes from a small brute force: 20 replays per step, from the step that broke something back to the first one where another move saves at least 10%.

| It broke the service at | Brute force: the wrong turn is | The search says | It claimed | Replays |
| ---: | ---: | ---: | ---: | ---: |
| step 7 | no step | no step | 95% | 24 |
| step 4 | step 3 | step 1 (wrong) | 95% | 24 |
| step 8 | no step | no step | 95% | 24 |
| step 6 | step 6 | step 6 | 95% | 24 |
| step 3 | no step | no step | 95% | 64 |
| step 6 | no step | no step | 95% | 24 |
| step 5 | step 2 | step 2 | 95% | 44 |
| step 9 | step 8 | step 8 | 95% | 24 |

The search is right in 7 of 8. In 4 of these, the right answer is that no single step could have saved the run. With 20 replays per step the brute force itself is rough: a step that really saves 10% would be missed about four times in ten.

**Learned:**

- **Good advice moved the failures, it did not reduce them.** "A release from just before the alert is usually guilty" is true in the textbook. Once it has read that, the chat model looks for fresh releases and undoes healthy ones: 13 broken services instead of 1 (5 in the third version), and no more incidents solved. The tiny model learned the same rule from examples and loses in the same way. So the trap lies in the advice, not in the tiny model.
- **The form of the commands was not the problem.** In 8 runs the chat model wrote something that is no command, mostly one command for two services, such as `check search gateway`. In three of them it repeated that until time was up. A rule against it halved the number of these runs, but no more incidents were solved. In solved incidents, the three versions are too close to call.
- **A weak agent often has no wrong turn.** In 4 of the 8 runs no step reached 10%. Whatever the chat model changed, it went on to lose. That is no surprise for an agent that solves about one incident in four.
- **The search was too sure of itself, again.** It started with beliefs that fit the tiny model, where another move saves half of the replays. Here that was 11 of 252. In the one miss it gave up on step 3 after five lost replays, although other moves there save about a third. In a simulation of an agent that saves 15%, that start is right in only 88% of the runs in which it claims 95%. Without any opinion at the start it is right in 97%, for about eight more replays. Now it starts that way for every agent but the tiny one. The table above was made before that change.
- **This is not a race.** The tiny model was trained on 200,000 incidents, the chat model has read one page. It only shows that a model trained for one job can beat a general one that is 4,600 times larger.

## What went wrong on the way

These are kept here because they changed the design.

- **The first world was too easy.** Undoing a healthy release was always fatal, so the rule "blame the first rollback" was always right and no search was needed. Now 40% of the innocent releases can be undone without damage, and the reply looks the same either way.
- **The first model went in circles.** In 126 of 200 lost runs it repeated the same rollback at least five times. In its training data a rollback had always worked, so it had never seen what to do when one does not. It now also trains on how to carry on after such a rollback. The rollback itself, and every decision about another fresh release, has zero weight there, so the data never hints that the rollback was a mistake.
- **The first search was too sure of itself.** It pooled all steps before the wrong turn into one average. But some of those steps are easy to save and others are hard, so it claimed 95% and was right less often. Now each step is judged on its own replays only.
- **One run in half a million did not fit.** The model could read 176 tokens, a limit taken from the longest training example. After 519,000 replays, one run was longer: the agent had used `check`, the command with the longest reply, almost every time. In Python that was a crash. In the browser it would have silently written into the memory of another run. Now the limit (192) comes from the longest run the world allows, a test guards it, and the browser stops with an error instead.
- **Training three times faster broke the model.** With a learning rate of 0.003 instead of 0.001, 60 steps were enough to destroy what it knew.
- **Lessons made of mistakes made it afraid.** The first version learned only from pairs of a bad and a better move. Those pairs mostly say "do not undo this release", and some trainings overdid it. In the worst one, on 171 incidents where a bad release really was the cause, the agent undid a release only 60% of the time (before training: always). In 36% it closed the incident without a fix, and it solved 57% of them instead of 70%. When the same training also reread won runs, it solved 86%.
- **The first test of the learning rules was not a test.** It used 1,000 incidents on which an earlier version had already been compared, and that comparison had led to the rereading of won runs. A review of the code caught it. Everything was trained again and tested on 12,000 incidents that nothing had used before.
- **The first comparison with halving was unfair.** It stopped at a limit of four wins in 21 tries. With five, halving does two points better, and the sentence "halving has no good setting" had to go.
- **The idea was less new than it looked.** Close to the end, a search turned up [Critical Step Optimization](https://arxiv.org/abs/2602.03412), which trains large models on verified turning points of their failed runs. The README now says what is shared and what is different.

## What to be careful about

- The world is small and made up. The numbers show that the method works here, not everywhere.
- The wrong turn is a definition: the last step where a different move still saves at least 10% of replays. With another limit, a few runs get another answer.
- In this world the damage of a wrong rollback is permanent. That makes the cliff very sharp. In a softer world the search needs about twice as many replays, see 1b, and with a weak agent it needs more again, see 1c.
- All numbers in parts 1 and 2 come from one trained model. Another training run gives a slightly different model and slightly different numbers.
- The ranges in part 2 cover the luck of training and of testing. They do not cover everything: all trainings draw their lost runs from the same pool of 400.
- The browser and the scripts use the same method but different random numbers, so a single run on the page will not match the averages here exactly.
- Part 3 is small: one chat model, 60 incidents, and a handful of searches. Its answers are drawn by chance on a model server, so another run gives somewhat different numbers.

## Repeat it

Everything runs on an ordinary CPU. The times are for four cores.

```bash
pip install -e ".[dev,train]"
```

All experiments use the model that is in the repository, so nothing has to be trained first.

```bash
python experiments/score.py
```

```bash
python experiments/find.py tune && python experiments/report.py fit
```

```bash
python experiments/find.py test && python experiments/softer.py
```

```bash
python experiments/learn.py collect && python experiments/learn.py tune
```

```bash
python experiments/learn.py test && python experiments/learn.py why
```

```bash
python experiments/report.py
```

Part 3 needs a language model behind an OpenAI-style address. [`.env.example`](../.env.example) explains the settings. With a model of this size it takes about an hour on four cores.

```bash
python experiments/any_model.py results/raw/chat_commands.json --no-runbook --no-hint --search 0
```

```bash
python experiments/any_model.py results/raw/chat_runbook.json --no-hint
```

```bash
python experiments/any_model.py results/raw/chat_hint.json --search 0
```

To start from a new model instead:

```bash
python -m wrongturn.train --minutes 11 && python -m wrongturn.export model.pt vocab.json
```

The training stops after a fixed time, so a faster machine makes more steps and gets a slightly different model.
