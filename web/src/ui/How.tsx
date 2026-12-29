import type { ReactNode } from 'react'

const A = ({ to, children }: { to: string; children: ReactNode }) => <a href={to} rel="noreferrer">{children}</a>

export function How({ weights, repo }: { weights: number; repo: string }) {
  return (
    <section className="how day" id="how">
      <h2>How it works</h2>
      <div className="parts">
        <div>
          <h3>A world that can be rewound</h3>
          <p>Eighteen services, five kinds of failure, ten steps. The same commands always give the same replies, so any run can be taken back to any step. That turns “what if” from an opinion into a test.</p>
        </div>
        <div>
          <h3>A model from nothing</h3>
          <p>{weights ? weights.toLocaleString('en-US') : 'Under a million'} weights, trained in 11 minutes on four ordinary CPU cores with 200,000 scripted incidents. At one byte per weight, the file is smaller than most photos. In this tab it runs on its own small WebAssembly program, without a machine learning library.</p>
        </div>
        <div>
          <h3>A search that expects bad luck</h3>
          <p>A good move can still lose by chance, so simply halving the run, like <code>git bisect</code>, gets lost. This search keeps a probability for every step, updates all of them after each replay, and always replays the step that should teach it the most.</p>
        </div>
        <div>
          <h3>A lesson from one moment</h3>
          <p>“Here, prefer this move over that one.” Sixty small training steps change 36,864 added numbers and nothing else. Each step also rereads eight runs the agent won, because lessons made of mistakes alone sometimes left it closing incidents too early. The gradients are worked out without a library too, and tested against PyTorch.</p>
        </div>
      </div>

      <figure className="code">
        <pre tabIndex={0}><code>{`def record(self, step, win):
    for edge in range(self.steps + 1):
        # if the wrong turn were here, how likely would a win be?
        p = self._chance(edge, step)
        self.score[edge] += log(p if win else 1 - p)`}</code></pre>
        <figcaption>The heart of the search, from <A to={`${repo}/blob/main/src/wrongturn/search.py`}>search.py</A>. It has no dependencies and knows nothing about language models.</figcaption>
      </figure>

      <div className="honest">
        <div>
          <h3>What is not new</h3>
          <ul>
            <li>Training on verified turning points of failed runs. <A to="https://arxiv.org/abs/2602.03412">Critical Step Optimization</A> does it for large models, with a reward model that points at the steps and an expert model that suggests the moves.</li>
            <li>Finding the guilty step by replaying. <A to="https://github.com/jaineet17/causal-agent-replay">Causal Agent Replay</A> does it for every step of a run, and <A to="https://github.com/mykolapodpriatov/agentbisect">agentbisect</A> and others by halving it.</li>
            <li>Halving with probabilities when tests are unreliable. <A to="https://github.com/ealdwulf/bbchop">BBChop</A> does it for commits.</li>
            <li>Training small adapters in a browser. <A to="https://github.com/ohtaman/ai-in-browser-demo">Others have shown it</A>.</li>
          </ul>
        </div>
        <div>
          <h3>What seems to be new</h3>
          <ul>
            <li>The full circle in one tab: the agent fails, finds its own wrong turn and the better move, and trains on it. No server, and no larger model that shows it what to do.</li>
            <li>A search over an agent’s steps that decides where to replay next, stops when it is sure, and had that claim checked against brute force.</li>
          </ul>
          <p>That is what a search in December 2026 found. If you know of earlier work, please open an issue.</p>
        </div>
        <div>
          <h3>What this does not show</h3>
          <ul>
            <li>The world is small and made up. The numbers say that the method works here, not everywhere.</li>
            <li>Replaying needs a system that can be reset. Real tools would need a sandbox or recorded replies.</li>
            <li>The search needs an agent that can be saved. If the right move saves only one replay in five, its usual 64 replays are not enough.</li>
            <li>An ordinary chat model with four billion weights falls into the same trap here, but it solves so little that often no single step could have saved it. <A to={`${repo}/blob/main/docs/RESULTS.md#3-an-ordinary-language-model-takes-the-shift`}>The numbers</A>.</li>
            <li>The wrong turn is the last moment that could still save the run. That is not always the first mistake.</li>
            <li>The first incident on this page was picked because it shows the pattern well. All others are random.</li>
          </ul>
        </div>
      </div>
      <footer>
        <p>WrongTurn, by Ameer Sohail Shaik. <A to={repo}>Code, data and tests</A> are open under the MIT licence.</p>
        <p>After loading, this page sends nothing anywhere.</p>
      </footer>
    </section>
  )
}
