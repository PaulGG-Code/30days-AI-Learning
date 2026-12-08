// The course outline. Lesson text lives in src/book, example code in src/examples.

// Part one is the original thirty-day route. The later parts continue the
// numbering with deeper lessons, grouped into stages rather than weeks.
export const CORE_DAYS = 30
// Lessons published so far. Stages that start after this number stay hidden.
export const TOTAL_DAYS = 100

export const parts = [
  {
    id: 1,
    title: 'The thirty-day route',
    blurb: 'One short lesson a day, from the first idea to a model you deploy.',
  },
  {
    id: 2,
    title: 'Going deeper',
    blurb:
      'Longer lessons for after the route, or alongside it. This is where you build models yourself: a neural network in plain numpy, a small language model, and the systems around them.',
  },
  {
    id: 3,
    title: 'The expert’s foundations',
    blurb:
      'The mathematics, the engineering, the data and the architecture behind large language models, and what changes when one is trained at scale. Best taken in order, after part two.',
  },
  {
    id: 4,
    title: 'Building an assistant',
    blurb:
      'How a trained model becomes an assistant: instruction tuning, learning from feedback, reasoning and tools, serving, sight and sound, looking inside, and releasing it responsibly. It ends with a small assistant you build end to end.',
  },
]

const allWeeks = [
  {
    id: 1,
    title: 'Foundations of AI and machine learning',
    blurb: 'What AI is, how machines learn from data, and the algorithms underneath everything else.',
    days: [1, 2, 3, 4, 5, 6, 7],
  },
  {
    id: 2,
    title: 'Deep learning and language',
    blurb: 'Neural networks that go deep, and how machines read, represent and generate text.',
    days: [8, 9, 10, 11, 12, 13, 14],
  },
  {
    id: 3,
    title: 'Large language models',
    blurb: 'How LLMs work, how to prompt and fine-tune them, and the first steps toward agents.',
    days: [15, 16, 17, 18, 19, 20, 21],
  },
  {
    id: 4,
    title: 'Agents, ethics and your own model',
    blurb: 'Multi-agent systems, responsible AI, then building, training and deploying a model yourself.',
    days: [22, 23, 24, 25, 26, 27, 28],
  },
  {
    id: 5,
    title: 'Looking back, heading out',
    blurb: 'What to keep from the month, and where to go next.',
    days: [29, 30],
  },
  {
    id: 6,
    title: 'Stronger foundations',
    blurb: 'The data toolkit, tree models, tuning a model properly, and learning from reward.',
    days: [31, 32, 33, 34],
    after: 'Fits any time after week 1.',
  },
  {
    id: 7,
    title: 'Build a model from scratch',
    blurb: 'A neural network in plain numpy, how to train it well, convolution, and your own autograd engine.',
    days: [35, 36, 37, 38],
    after: 'Fits any time after week 2.',
  },
  {
    id: 8,
    title: 'Build a language model',
    blurb: 'From counting characters to attention, a small GPT, and efficient fine-tuning.',
    days: [39, 40, 41, 42],
    after: 'Fits any time after week 3.',
  },
  {
    id: 9,
    title: 'Building with language models',
    blurb: 'Retrieval, testing what you built, tools and agent safety, and how image generators work.',
    days: [43, 44, 45, 46],
    after: 'Fits after the agent lessons, days 20 to 23.',
  },
  {
    id: 10,
    title: 'From model to practice',
    blurb: 'Explaining a model, forecasting, recommending, and a capstone that ships one end to end.',
    days: [47, 48, 49, 50],
    after: 'Fits after the whole core route.',
  },
  {
    id: 11,
    title: 'The mathematics underneath',
    blurb: 'Linear algebra, calculus, probability and information theory, each learned by running it.',
    days: [51, 52, 53, 54],
  },
  {
    id: 12,
    title: 'Deep learning engineering',
    blurb: 'A real framework, why deep networks train at all, how to debug them, and how to run honest experiments.',
    days: [55, 56, 57, 58],
  },
  {
    id: 13,
    title: 'Text into tokens, tokens into data',
    blurb: 'A tokeniser you build, a corpus you clean, and the pipeline that feeds a model.',
    days: [59, 60, 61, 62],
  },
  {
    id: 14,
    title: 'The modern transformer',
    blurb: 'The block as it is built today, position encodings, affordable attention, and how size, data and compute trade off.',
    days: [63, 64, 65, 66],
  },
  {
    id: 15,
    title: 'Training at scale',
    blurb: 'Hardware and precision, the large-scale training loop, many machines at once, and watching a long run.',
    days: [67, 68, 69, 70],
  },
  {
    id: 16,
    title: 'From base model to assistant',
    blurb: 'Instruction tuning, learning from human preferences, and shaping how a model behaves.',
    days: [71, 72, 73, 74],
  },
  {
    id: 17,
    title: 'Reasoning, tools and long tasks',
    blurb: 'Thinking before answering, rewards that can be checked, training for tool use, and working across long contexts.',
    days: [75, 76, 77, 78],
  },
  {
    id: 18,
    title: 'Inference and serving',
    blurb: 'Generating quickly, making models smaller, forcing structured output, and running a service.',
    days: [79, 80, 81, 82],
  },
  {
    id: 19,
    title: 'Beyond text',
    blurb: 'How language models see and hear, and how one model handles several kinds of input.',
    days: [83, 84, 85, 86],
  },
  {
    id: 20,
    title: 'Looking inside',
    blurb: 'Probes, features, circuits and steering: the tools for finding out what a network has learned.',
    days: [87, 88, 89, 90],
  },
  {
    id: 21,
    title: 'Safety and evaluation at the frontier',
    blurb: 'Measuring capable models, red-teaming, alignment, and releasing responsibly.',
    days: [91, 92, 93, 94],
  },
  {
    id: 22,
    title: 'The craft of research',
    blurb: 'Reading and reproducing papers, designing experiments, what a frontier model really takes, and what nobody knows yet.',
    days: [95, 96, 97, 98],
  },
  {
    id: 23,
    title: 'The summit',
    blurb: 'Two lessons that put everything together: train your own small language model, then turn it into an assistant.',
    days: [99, 100],
  },
]

const partOf = (id) => (id <= 5 ? 1 : id <= 10 ? 2 : id <= 15 ? 3 : 4)

export const weeks = allWeeks
  .filter((week) => week.days[0] <= TOTAL_DAYS)
  .map((week) => {
    const part = partOf(week.id)
    return { ...week, part, label: part === 1 ? `Week ${week.id}` : `Stage ${week.id - 5}` }
  })

// The palette has ten stage colours; later stages go round again.
export const stageColor = (id) => `var(--color-week-${((id - 1) % 10) + 1})`

const titles = [
  'What is AI?',
  'The building blocks: data and algorithms',
  'Supervised learning: learning from examples',
  'Unsupervised learning: discovering hidden patterns',
  'Evaluation and metrics: knowing if we’re right',
  'Neural networks: the brain-inspired machines',
  'Weekend challenge and reflection',
  'Deep neural networks: going deeper',
  'Recurrent neural networks: learning sequences',
  'Introduction to natural language processing',
  'Word embeddings: giving words meaning',
  'Sequence-to-sequence models: translation and generation',
  'Transformers: the revolution in NLP',
  'Weekend challenge and reflection',
  'What are LLMs? The giants of language',
  'LLM architectures: GPT, BERT and beyond',
  'Prompt engineering: speaking to the giants',
  'Fine-tuning LLMs: customizing the knowledge',
  'Applications of LLMs: beyond chatbots',
  'AI agents: from LLMs to autonomous action',
  'Designing agent workflows',
  'Multi-agent systems: societies of AI',
  'Ethical considerations and responsible AI',
  'Future trends and challenges in AI',
  'Building your own simple AI model',
  'Training your own LLM (conceptual)',
  'Deploying and managing AI models',
  'AI and humanity: the symbiotic future',
  'Final reflections: key takeaways',
  'Your AI journey: next steps and resources',
  // Part two
  'Your toolkit: numpy and pandas in one sitting',
  'Decision trees and forests: models that ask questions',
  'Building a stronger model: features, pipelines and tuning',
  'Reinforcement learning: learning by trial and reward',
  'A neural network from scratch, in numpy',
  'Training well: optimisers, regularisation and knowing when to stop',
  'Seeing with machines: convolutional networks',
  'Build your own autograd: the engine under every framework',
  'A language model from scratch: from counting to learning',
  'Attention from scratch: a tiny transformer in numpy',
  'Training a small GPT: the full recipe',
  'Fine-tuning efficiently: LoRA and quantisation',
  'Retrieval: giving a model your own documents',
  'Testing a language-model system: evals',
  'Tools, protocols and agent safety',
  'How image and audio generators work: diffusion and multimodal models',
  'Opening the box: explaining what a model learned',
  'Predicting the future: time series forecasting',
  'Recommender systems: predicting what someone will like',
  'Capstone: take a model from question to shipped',
  // Part three
  'Linear algebra for machine learning: vectors, matrices and what they do',
  'Calculus for machine learning: gradients, the chain rule and backpropagation in matrix form',
  'Probability and statistics for machine learning: uncertainty, likelihood and estimation',
  'Information theory: entropy, cross-entropy and why the loss is what it is',
  'PyTorch in earnest: tensors, modules and the training loop',
  'Why deep networks train: initialisation, normalisation and residual connections',
  'Debugging neural networks: finding out why it will not learn',
  'Running experiments: reproducibility, tracking and ablations',
  'Build a tokeniser: byte-pair encoding from scratch',
  'Building a training corpus: collecting, cleaning and deduplicating text',
  'Data quality at scale: filtering, mixing and contamination',
  'Feeding the model: batching, shuffling and data loaders that scale',
  'The modern transformer block: what changed since the original',
  'Position without a table: rotary and relative position encodings',
  'Making attention affordable: caching, memory and long contexts',
  'How big should it be? Parameters, compute and scaling laws',
  'The hardware underneath: GPUs, memory and numerical precision',
  'The large-scale training loop: big batches, gradient accumulation, clipping and checkpoints',
  'Training on many machines: data parallelism, sharding and failure',
  'Watching a long run: stability, diagnostics and evaluating a base model',
  // Part four
  'Instruction tuning: turning a text predictor into an assistant',
  'Learning from preferences: reward models and reinforcement learning from human feedback',
  'Preference optimisation without a reward model',
  'Shaping character and values: specifications, constitutions and refusals',
  'Teaching a model to reason: thinking before answering',
  'Training with rewards you can check: reinforcement learning on verifiable tasks',
  'Training for tool use and agents',
  'Memory and long tasks: working beyond one context window',
  'Fast generation: caching, batching and speculative decoding',
  'Smaller and cheaper: distillation and quantisation in practice',
  'Structured output: grammars, schemas and constrained decoding',
  'Serving a model: latency, throughput, cost and reliability',
  'How language models see: vision transformers and image tokens',
  'Connecting pictures and words: contrastive learning',
  'Sound and speech: spectrograms, recognition and synthesis',
  'One model, many senses: training multimodal models',
  'Probing: reading what a network represents',
  'Features and superposition: sparse autoencoders',
  'Circuits: tracing how a model computes an answer',
  'Steering and editing: changing behaviour from the inside',
  'Evaluating capable models: benchmarks, saturation and agentic tests',
  'Red-teaming: finding failures before others do',
  'Alignment: when a model optimises the wrong thing',
  'Releasing responsibly: safeguards, monitoring and policy',
  'Reading a research paper and reproducing it',
  'Designing an experiment: hypotheses, ablations and honest statistics',
  'What a frontier model really takes: compute, data, people and money',
  'Open problems: what nobody knows yet',
  'Grand capstone, part one: build and train your own small language model',
  'Grand capstone, part two: turn it into an assistant, evaluate it and serve it',
].slice(0, TOTAL_DAYS)

// Days that are a pause to practise rather than new material.
const camps = new Set([7, 14])

export const lessons = titles.map((title, i) => {
  const day = i + 1
  return {
    day,
    title,
    week: weeks.find((w) => w.days.includes(day)).id,
    part: weeks.find((w) => w.days.includes(day)).part,
    camp: camps.has(day),
  }
})

export const getLesson = (day) => lessons[day - 1]
// Part one counts in days; the later parts in lessons, since they are not paced one a day.
export const lessonLabel = (day) => (day <= CORE_DAYS ? `Day ${day}` : `Lesson ${day}`)
export const coreWeeks = weeks.filter((w) => w.part === 1)
// Each part with the stages published so far; parts with none are left out.
export const courseParts = parts
  .map((part) => ({ ...part, stages: weeks.filter((w) => w.part === part.id) }))
  .filter((part) => part.stages.length > 0)
export const dayPath = (day) => `/course/day/${day}`
