
# Lesson 34: Reinforcement learning: learning by trial and reward

## Learning without an answer key

Every model so far in this course has learned from a table of examples. In supervised learning the table came with answers. In unsupervised learning it came without them, but it was still a fixed table.

Now picture our explorer at the edge of an icy plateau, with a hut somewhere on the far side. There is no table and no teacher, and nobody says "step left here". The explorer can only try a step, see what happens, and try again. A fall into a crevasse hurts. Reaching the hut feels very good. From those signals alone, over many attempts, a route has to emerge.

That is **reinforcement learning** (RL). Day 2 gave it one paragraph. This lesson builds two working learners from scratch in plain numpy: one for the simplest possible problem, and one that crosses the plateau.

## The vocabulary

RL has its own words, and they all name parts of one loop.

*   The **agent** is the learner and decision-maker.
*   The **environment** is everything the agent interacts with.
*   A **state** is the situation the agent is in. On the plateau it is the cell the agent is standing on.
*   An **action** is a choice the agent can make: up, right, down or left.
*   A **reward** is a number the environment hands back after each action. It says how good that step was, not what the right step would have been.
*   A **policy** is the agent's rule for choosing an action in each state. Learning means improving the policy.
*   An **episode** is one complete attempt, from the start until it ends: at the hut, in a crevasse, or when time runs out.

The loop is: the agent sees the state, picks an action, the environment returns a reward and a new state, and round it goes. The agent's goal is to collect as much **total** reward as possible over the episode, which is not the same as grabbing the largest reward at each step.

Two things make this harder than supervised learning. The feedback is an evaluation, not a correction: a reward of -1 does not say which action would have been better. And rewards can arrive late: the step that doomed an episode may have been taken ten moves before the fall.

## Explore or exploit: the bandit

Start with the smallest problem that still has the central difficulty. Five streams run past the camp. Each day the explorer pans for gold in one of them and either finds a nugget (reward 1) or not (reward 0). Each stream pays with a fixed probability that the explorer does not know. There is only one state, so the only question is which stream to choose. This is called a **multi-armed bandit**, after a row of slot machines.

The agent keeps an estimate of each stream's value, which is simply the average reward it has had there. Then comes the dilemma:

*   **Exploit:** go to the stream with the best estimate so far.
*   **Explore:** try a different one, because the estimates might be wrong.

Always exploiting means trusting estimates built on very little evidence. Always exploring means never using what you have learned. The simplest compromise is **epsilon-greedy**: with a small probability `epsilon`, pick at random, and otherwise pick the best-looking option.

```python
        if explore_draw[day] < epsilon:
            arm = random_arm[day]                                   # explore
        else:
            arm = int(np.argmax(estimates + tie_break[day]))        # exploit

        reward = 1.0 if luck[day] < TRUE_CHANCES[arm] else 0.0      # the environment answers

        # Update the estimate for this stream: move it towards the new reward.
        # With step size 1/pulls this is exactly the running average of its rewards.
        pulls[arm] += 1
        estimates[arm] = estimates[arm] + (reward - estimates[arm]) / pulls[arm]
```

Look at the last line, because its shape returns later: new estimate = old estimate + step size × (what just happened − old estimate). Running `bandit_epsilon_greedy.py` for 1,000 days, averaged over 200 independent explorers, gives:

```text
  epsilon   nuggets per day   days on the best stream   explorers who end on the best stream
      0.0             0.610                      34%                                   34%
      0.1             0.750                      82%                                   98%
      0.5             0.646                      57%                                  100%
```

The best stream pays 0.80 per day. The explorer who never explores (`epsilon = 0`) settles on the first stream that happens to pay and stays there for good, so only about a third of them end up on the best one. The explorer with `epsilon = 0.5` always identifies the best stream, then keeps throwing away half its days on random ones. A small amount of exploration wins. Exercise 3 improves on this by exploring a lot at first and less later.

## Q-learning on a gridworld

The bandit had one state. On the plateau, the right action depends on where you are, and an action's consequences may come much later. Here is the map from `q_learning_gridworld.py`:

```text
   S . . . X
   . # . . .
   . # . X .
   . . . X .
   X . . . H
```

The agent starts at S. The rewards are -1 for every step, -10 for falling into a crevasse (X) and +10 for reaching the hut (H). The last two end the episode. Rocks (#) block the way. The ice is slippery: one move in ten goes in a random direction.

### The Q-table

The agent keeps a table called `Q` with one row per state (25 cells) and one column per action (4), so 100 numbers, all starting at zero. `Q[state, action]` is the agent's current estimate of the total future reward it will collect if it takes that action in that state and acts well afterwards. If the table were accurate, the policy would be trivial: in each state, take the action with the largest Q-value.

### The update rule, term by term

**Q-learning** fills in the table from experience. After every single step, the agent has four facts: the state it was in, the action it took, the reward it got, and the state it landed in. It uses them like this:

```python
            best_next = 0.0 if done else Q[next_state].max()
            target = reward + gamma * best_next
            # Move the old estimate a fraction alpha of the way towards the target.
            Q[state, action] = Q[state, action] + alpha * (target - Q[state, action])
```

Take it one term at a time.

*   `reward` is what the environment just paid for this one step.
*   `best_next` is the largest Q-value in the state we landed in: the agent's own estimate of how much more it can collect from there if it acts well. If the episode has ended, there is nothing more to collect, so it is 0.
*   `gamma` is the **discount factor**, a number between 0 and 1 that says how much future reward counts compared with immediate reward. With `gamma = 0.95`, a reward one step away is worth 95% of its value now, and one ten steps away about 60%.
*   `target = reward + gamma * best_next` is therefore a fresh estimate of what the action was worth: what we got now, plus the discounted value of where it took us.
*   `target - Q[state, action]` is the surprise: how much better or worse things went than the table predicted.
*   `alpha` is the **learning rate**: the fraction of the surprise we apply. With `alpha = 0.1` the estimate moves a tenth of the way towards the target.

It is the same shape as the bandit update: old estimate plus step size times error. The new idea is that the target contains another estimate, `best_next`. The agent learns a guess from a guess. That sounds circular, but it is anchored by real rewards: the cells next to the hut learn their value from the +10 itself, then the cells next to those learn from them, and value spreads backwards from the hut across the map, one step per visit.

Actions are chosen epsilon-greedily, exactly as in the bandit, so the agent keeps trying moves that currently look worse.

### What it learned

```text
1. Learning: average total reward per episode
   episodes   1-100:  -12.08
   episodes 101-200:   -1.02
   episodes 201-300:   -2.46
   episodes 301-400:   -1.70
   episodes 401-500:   -1.86
```

The first hundred episodes are costly, with many falls and much wandering. After that the agent is reliably getting across. The numbers stay below zero because the agent is still exploring one move in ten, on slippery ice, beside crevasses. The plot the script draws is called a **learning curve**, and its shape (steep early improvement, then a noisy plateau) is typical.

To see what was learned, we print the action with the highest Q-value in each cell:

```text
   > > v < X
   ^ # v > v
   v # v X v
   > > v X v
   X > > > H
```

Follow the arrows from the top-left: right, right, then down the middle column to the bottom row, then right to the hut. That is eight steps, the shortest possible route. Nobody programmed it. With exploration switched off, this policy averages a total reward of 1.26 per episode, against a best case of about 3, and the difference is the cost of slipping.

## The two dials: learning rate and discount factor

The script retrains the agent with different settings, three times each, and reports how well the resulting policy performs:

```text
3. Learning rate alpha (gamma fixed at 0.95)
   alpha = 0.01  average reward of the learned policy:  -37.26
   alpha = 0.1   average reward of the learned policy:    1.18
   alpha = 0.5   average reward of the learned policy:  -12.02
   alpha = 1.0   average reward of the learned policy:  -19.81
```

**Learning rate too low (0.01):** each experience barely moves the table, and 500 episodes are not enough. The agent would get there eventually, but slowly. **Too high (0.5 or 1.0):** each new experience overwrites most of what was known. On slippery ice, one unlucky slip into a crevasse can make a good move look terrible. The table never settles, and when training stops, some cells point the wrong way. In some of these runs the final policy walks in circles until time runs out. (In a world with no randomness at all, a learning rate of 1 would be fine. Noise is what makes it harmful.)

```text
   Discount factor gamma (alpha fixed at 0.1)
   gamma = 0.0   average reward of the learned policy:  -59.06
   gamma = 0.5   average reward of the learned policy:  -19.53
   gamma = 0.95  average reward of the learned policy:    1.18
   gamma = 1.0   average reward of the learned policy:    1.54
```

**Discount factor too low:** with `gamma = 0` the agent only cares about the immediate reward. Every ordinary step pays -1, so no direction looks better than another and the agent never learns that the hut exists unless it is standing next to it. With `gamma = 0.5`, the hut's +10 fades to almost nothing within a few steps, and from the start, eight steps away, it is too faint to guide the agent reliably. **Too high:** `gamma = 1.0` works here, because every episode ends and every step costs something. In a task that never ends, a discount factor of 1 lets the totals grow without limit and learning can become unstable, which is why values just below 1 are the usual choice.

## How you know it is working, and common mistakes

*   **Watch the learning curve.** Average reward per episode should rise and level off. If it stays flat, the agent is not learning. If it swings wildly, try a lower learning rate.
*   **Evaluate without exploration.** Training reward includes the cost of random moves. Test the greedy policy separately, as the script's `evaluate` function does.
*   **Look at the policy.** Printing arrows found the circling policies above immediately. A single average hides them.
*   **Mistake: forgetting the terminal case.** When an episode ends there is no future, so `best_next` must be 0. Leave that out and the values near the goal are wrong.
*   **Mistake: no exploration.** As in the bandit, an agent that only exploits locks onto the first thing that works.
*   **Mistake: trusting one run.** RL results vary a great deal with the random seed. That is why the tables above average several runs.

## Where it is used, and why it is hard

Reinforcement learning suits problems that are sequences of decisions with a measurable outcome. It has produced game-playing programs that beat the best humans at board games such as chess and Go, controllers that teach simulated and real robots to walk and grasp, and (in its bandit form) systems that decide which of several recommendations or page designs to show.

It is also among the hardest kinds of machine learning to make work, for three reasons.

**Sample cost.** Our agent needed hundreds of episodes for a 25-cell map. Real problems can need millions of attempts. That is acceptable in a simulator or a game, and it is not acceptable when each attempt is a real robot falling over or a real customer having a bad experience.

**Sparse rewards.** Our step cost and crevasses gave frequent feedback. If the only reward were +10 at a distant goal, an agent moving at random might almost never reach it, and with no reward there is nothing to learn from.

**Reward mis-specification.** The agent maximises the reward you wrote down, which may not be what you meant. Exercise 4 shows it on our map: change the step reward from -1 to +1 "to reward staying alive", and the agent learns to walk into a wall for ever and never goes to the hut. It did exactly what it was paid to do.

There is also a limit specific to this lesson's method. A table needs a row for every state. A board game or a camera image has more states than could ever be listed, so larger systems replace the table with a neural network that estimates the values. The update rule keeps the same shape.

**When not to use it:** if you have examples of the right answer, use supervised learning. It is far more efficient and far easier to debug. Reach for RL when the problem really is a sequence of decisions, feedback really is only a score, and you can afford a great many attempts.

## Reinforcement learning and language models

Day 26 mentioned that language models are refined with human feedback. The connection to this lesson is real but loose. A language model first learns by predicting the next token in a very large amount of text, which is not reinforcement learning. Afterwards, many are adjusted using people's judgements: people compare or rate responses, those judgements are used to build a scoring signal, and the model is tuned to produce responses that score higher. The response plays the part of the action and the score plays the part of the reward. The details differ between developers and are not all public, and other techniques are used alongside. What carries over directly from our gridworld is the caution about rewards: a model tuned to earn approval learns what raters approve of, which is close to what is helpful and true but not identical to it. Choosing what to reward is as hard there as it was on the ice.

## Where this leads

Our explorer has now met the third family of learning that Day 2 named: learning from labelled examples, learning from unlabelled data, and learning from reward. That completes the stronger foundations: the toolkit of Lesson 31, the tree models of Lesson 32, the honest workflow of Lesson 33 and now learning from reward. The idea of an agent that acts, observes and adjusts is worth keeping in mind in the lessons ahead, and whenever a system is described as "learning from feedback".

---

*"No one marked the path across the ice; the route was written by every fall and every arrival."*

**End of Lesson 34**

---
