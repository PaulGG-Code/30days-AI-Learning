
# Lesson 71: Instruction tuning: turning a text predictor into an assistant

## The echo in the valley

Our explorer stands at the mouth of a valley and shouts a question: "What is the cave near?" The valley answers at once, fluently, in the explorer's own language: "asked the apprentice. What is the camp like? asked the apprentice." It is not being rude. It has heard a great many stories, and in stories a question is usually followed by the name of whoever asked it, and often by another question.

That valley is the model the last ten lessons built. A **base model** (also called a pretrained model) has been trained to do one thing: predict the next token of text. Lesson 70 ended with one that does this well. This lesson is about the step that turns it into something that answers. The step is called **instruction tuning**, and it is smaller and plainer than most people expect: no new architecture, no new loss. It needs a format, some examples, and one careful decision about which tokens to count.

## What a base model does with a question

A base model does not know that a question is addressed to it. It sees the start of a document and estimates what text is likely to come next. After a question, likely text includes an answer, but also "asked the apprentice", a second question, a list of related questions, or the rest of a forum page.

People used base models for years by writing prompts that made the answer the likely continuation: "Q: ... A:" with a few solved examples above it. That works, and Day 17 called it few-shot prompting. It is fragile: the model may write the next "Q:" itself and keep going, because nothing tells it that its turn is over.

The lesson's worked example makes this concrete. We generate a narrative about a small invented world (twelve things, each near a landmark and each with one describing word), in which the two travellers sometimes ask questions:

```text
Base model, given the plain text 'what is the cave near ?', continues:
    asked the apprentice . what is the camp like ? asked the apprentice .
```

The narrative does contain the sentence "the cave is near the mountain". The base model knows the fact, in the sense that it would predict "mountain" after "the cave is near the". It has no reason to say so here.

## The chat format: role markers and an end-of-turn token

To train a model to take turns, the turns must be visible in the token sequence. Lesson 59 introduced **special tokens**: ids reserved in the vocabulary that ordinary text can never produce. A chat format uses a few of them:

*   a **role marker** that opens each turn and says who is speaking: `<|system|>`, `<|user|>` or `<|assistant|>`;
*   an **end-of-turn token**, here `<|end|>`, that closes each turn.

A conversation is stored as a list of messages, each with a role and a content. A model cannot read a list. The **chat template** is the small function that flattens the list into one token sequence, the only thing a language model ever sees:

```python
def chat_template(messages, add_generation_prompt=False):
    """A list of messages -> ONE flat token list, plus a flag per token:
    True where the token is something the assistant must produce."""
    tokens, by_assistant = [], []
    for message in messages:
        turn = message["content"].split() + ["<|end|>"]
        tokens += [f"<|{message['role']}|>"] + turn
        by_assistant += [False] + [message["role"] == "assistant"] * len(turn)
    if add_generation_prompt:              # at run time: "assistant, your turn"
        tokens, by_assistant = tokens + ["<|assistant|>"], by_assistant + [False]
    return [word_to_id[t] for t in tokens], by_assistant
```

At run time the program renders the conversation so far and then appends `<|assistant|>` on its own (`add_generation_prompt`). The model's job is to continue from there. Generation stops when the model produces `<|end|>`.

Three points about this format are worth holding on to.

**The system prompt is just the first turn.** Developers who build on a model usually put instructions in a system message. The template treats it like any other turn:

```text
With a system prompt, the template simply puts one more turn at the front:
    <|system|> answer briefly . <|end|> <|user|> what is the ...
```

Nothing in the network gives those tokens special force. A model follows a system prompt because its training examples showed assistant replies that were consistent with the system turn above them. Lesson 74 returns to how much weight each source of instructions should get.

**The markers are inserted by the program, never typed.** If a user could type `<|assistant|>` and have it encoded as the special id, they could forge a turn. Lesson 59 showed the rule: text from outside is encoded as ordinary characters.

**Every model family has its own template.** The marker names, the placement of spaces and newlines, and whether there is a start-of-text token all differ. Libraries store the template alongside the tokeniser for that reason. A model must be used with exactly the template it was trained with.

## The same loss, counted on the assistant's tokens only

**Supervised fine-tuning** (often shortened to SFT) means continuing to train the base model on examples of the behaviour we want: here, conversations that end in a good assistant reply. Lesson 18 introduced fine-tuning as an idea; this is its most important use.

The loss is the one from Lesson 39 and every lesson since: at each position, `loss = -log(p[correct next token])`, averaged. The only change is which positions enter the average. In a dialogue, some tokens were written by the user and some by the assistant. We want the model to learn to write the assistant's part given everything before it. We do not need it to learn to write the user's part. So positions whose target is not an assistant token are given weight zero. This is **loss masking**.

The template above already returns the mask. Printed under one training dialogue:

```text
One training dialogue after the chat template (^ = counted in the loss):
    <|user|> what is the bridge near ? <|end|> <|assistant|> the bridge is near the river . <|end|>
                                                             ^^^ ^^^^^^ ^^ ^^^^ ^^^ ^^^^^ ^ ^^^^^^^
```

The user's tokens are still in the input: the model reads them as context for every prediction to their right. They are only left out of the sum. In the training loop the mask is one line, applied to the gradient at the logits (the scores before the softmax):

```python
        # Gradient of the loss at the logits: (probabilities - one-hot target), as in
        # lesson 39. LOSS MASKING is the next line: positions that do not count get 0.
        dlogits = probs
        dlogits[np.arange(64), Y[b]] -= 1
        dlogits *= mask[b][:, None] / max(mask[b].sum(), 1)
```

Why mask at all? There are three reasons. The user's side is often unpredictable in principle: nobody can guess which thing the next user will ask about. It is also not behaviour we want: user messages contain typing errors and bad ideas, and a model trained to produce them learns them. And when prompts are long (a pasted document) and replies short, unmasked training spends nearly all of its effort on the prompt.

## Before and after

The model is Lesson 39's small network with words in place of characters: a window of the previous ten tokens, an embedding table, one hidden layer. It is pretrained on about 16,600 words of narrative and then tuned on 20 dialogues (140 assistant tokens) for 600 small steps. Four further dialogues are held back as a test. For those four, the question was never seen in tuning, and the answer exists only as a fact in the narrative.

```text
Base model, given the same question in chat format:
    the . what is the bridge near ? asked the apprentice . what is
Loss before tuning:  assistant tokens only 2.551   all tokens 3.028
Loss after tuning:   assistant tokens only 0.041   all tokens 1.844
```

Before tuning, the chat markers mean nothing to the base model (it has never seen them, and their embedding rows are still random), so it produces narrative and runs until the limit. After tuning, the masked loss is close to zero. The unmasked figure stays near 1.8, and that is correct, not a failure: it includes the user's words, which were never trained and mostly cannot be predicted. If you watched only the all-tokens loss you would conclude that the tuning had stalled.

```text
Tuned model on the four HELD-OUT questions:
    what is the bridge like ?  -> the bridge is old . <|end|>   [correct]
    what is the cave near ?    -> the cave is near the mountain . <|end|>   [correct]
    what is the farm like ?    -> the farm is quiet . <|end|>   [correct]
    what is the hut near ?     -> the boat is near the lake . <|end|>   [WRONG]
Training questions answered exactly: 20 of 20
Held-out questions correct: pretrained then tuned 3 of 4, tuned from random weights 0 of 4
```

Every reply has the right form and every reply stops. Three of the four held-out answers are right, although tuning never showed the model those facts in a reply. The last line is the important one. A copy of the network that skips pretraining and is trained on the same 20 dialogues also learns the form, and gets none of the held-out facts, because it has nowhere to get them from. **Instruction tuning teaches the form of the behaviour; the knowledge comes from pretraining.** That division of labour is why a few thousand dialogues can redirect a model that took a very large amount of text to train.

The miss is worth a look too: the reply is fluent, confident and about the wrong thing (the boat and the hut are both small and near the lake in our world, which may be why they were confused). The result is also fragile at this scale. Over six runs with different seeds and different held-out questions, the pretrained-then-tuned model answered 15 of 24 held-out questions, with single runs anywhere from 0 to 4 of 4; the model tuned from random weights answered 0 of 24.

## Why the end-of-turn token must be learned

Look again at the mask: the final `<|end|>` is counted. That is the model's only lesson in when to stop. A base model has no notion of a finished reply. If the end-of-turn token is left out of the loss (a common bug, because it is not part of the "content"), the model learns the words of the answer and nothing about what comes after them. It then carries on with whatever is likely, until the program's token limit cuts it off. Exercise 3 reproduces this: with the end token masked out, none of the 24 replies stops by itself.

The reverse matters as well. The model should not be trained to produce `<|user|>` and a user's next message. A model that writes both sides of the conversation is exactly the base-model behaviour we set out to remove.

## Where the examples come from

Our 20 dialogues were filled in from a template, which is why the result is narrow: the tuned model can answer two shapes of question and nothing else. Real instruction-tuning data is built to be broad. In general, published descriptions name three sources, usually combined:

*   **Human-written demonstrations.** People are given prompts and write the reply a good assistant should give. This is expensive and slow, and quality depends on clear guidelines for the writers.
*   **Curated existing data.** Existing datasets for tasks such as translation, summarising and question answering are rewritten as instructions and answers. Published work in the early 2020s showed that tuning on many tasks phrased this way improves performance on tasks that were not in the mix.
*   **Synthetic examples.** A capable model writes candidate conversations or replies, which are then filtered by rules, by other models or by people. This is cheap and scales, and it inherits the mistakes of the model that wrote it.

What matters most is coverage and quality: many kinds of request, several turns per conversation, system prompts of different styles, and replies that are really correct. The model imitates the replies it is shown, including their errors, their length and their tone.

## Forgetting, mixing, and what to update

The example's last line measures a cost:

```text
Loss on held-out narrative: before tuning 0.640, after tuning 0.990  (forgetting)
```

After 600 steps on dialogues the model is worse at narrative. This is **catastrophic forgetting**: gradient descent on new data moves the weights with no regard for what they used to do. The standard defences are a small learning rate and few passes over the data, stopping as soon as held-out dialogue quality stops improving, and **mixing in general data**: a share of each batch comes from ordinary text, with the ordinary unmasked loss, so the weights are pulled back toward what they knew. Exercise 4 measures this.

The other choice is which weights to change. **Full fine-tuning** updates all of them. **Adapters** such as LoRA (Lesson 42) freeze the base model and train a small added set. Full fine-tuning is the usual choice when a developer turns its own base model into an assistant, because the change in behaviour is large. Adapters suit later, narrower adjustments, are cheaper, and forget less because the base weights do not move. If new special tokens are added, their embedding rows must be trainable in either case.

## The same thing with a real transformer

The second file, `instruction_tune_small_gpt_pytorch.py`, repeats the experiment with Lesson 41's small GPT in PyTorch (it does not run in the browser). The masking uses the convention you will meet in real training code: targets at positions that should not count are set to `-100`, the value PyTorch's cross-entropy ignores by default. The world has 24 things, and half of the dialogues begin with a system turn asking for a one-word answer. On our run:

| Measurement | Result |
| --- | --- |
| Masked loss on the 80 training dialogues, before and after tuning | 2.640, then 0.003 |
| Training dialogues answered exactly | 80 of 80 |
| Held-out dialogues answered exactly | 4 of 16 (tuned from random weights: 0 of 16) |
| Held-out narrative loss, before and after tuning | 0.180, then 0.948 |

The file prints six of the held-out replies. All six stop with the end-of-turn token, and all six obey the system turn: one word when it is present, a full sentence when it is not. Three of the six state the right fact. So this small transformer learned the format, the stopping and the system prompt completely from 80 dialogues, and recovered only a quarter of the held-out facts. A training loss of 0.003 says why: a model this small, tuned this hard on so few dialogues, has largely memorised them. (The numpy model had an easier task: its window puts the key words at fixed positions.) The forgetting is also severe. Both are what the next section's warning about proportions looks like in practice: the cure at scale is far more varied data and far gentler tuning, not a cleverer loss.

## How this differs at scale

The toy is honest about the mechanism and misleading about the proportions. A real base model has seen a very large amount of text, and real tuning sets hold many thousands to millions of conversations covering a wide range of tasks, so the tuned model generalises to requests unlike any it was tuned on. Conversations have many turns, and every assistant turn in them is counted. A transformer reads a context of any length up to its limit, so there is no ten-word window to pad. And supervised tuning is only the first stage: the lessons that follow add training from preferences and a written account of intended behaviour.

## Common mistakes, and how to know it is working

*   **Template mismatch.** Training with one template and serving with another (a missing newline, a different marker) fails quietly: the model still replies, only worse. Render one conversation with the serving code and compare it token by token with a training example.
*   **Masking errors.** Forgetting the end-of-turn token gives a model that never stops. Forgetting the mask altogether trains the model to imitate users.
*   **Watching the wrong loss.** Report the masked loss on held-out dialogues. The unmasked loss mostly measures how unpredictable users are.
*   **Tuning too hard.** Many passes over a small set at a high learning rate produce memorised replies and a damaged base. Compare held-out dialogue loss with training loss, as in Lesson 70, and measure the base skills you care about before and after.

You know it is working when replies to unseen requests have the right form and stop by themselves, when held-out masked loss has fallen and flattened, when answers draw on knowledge that was only in the pretraining data, and when the evals of Lesson 44 show no loss on what the base model could already do.

When not to do it: if you are using a model that is already an assistant, a system prompt or a few examples in the prompt changes its behaviour with no training at all, and retrieval (Lesson 43) is the better way to give it new facts. Instruction tuning is for turning a base model into an assistant, or for changing behaviour in ways a prompt cannot hold.

## Where this leads

Our explorer shouts into the valley again, and this time the valley answers the question and falls silent. But every answer it gives is an imitation of answers it was shown, and writing the best possible reply to every possible request is more than any team of demonstrators can do. People find it much easier to say which of two answers is better. Lesson 72 uses that: it trains a reward model from comparisons and then improves the assistant with reinforcement learning from human feedback.

---

*"The valley always knew where the cave was; it had to be taught that someone was asking."*

**End of Lesson 71**

---
