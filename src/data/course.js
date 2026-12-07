// The course outline. Lesson text lives in src/book, example code in src/examples.

// Part one is the original thirty-day route. Part two continues the numbering
// with deeper lessons, grouped into stages rather than weeks.
export const CORE_DAYS = 30
export const TOTAL_DAYS = 50

export const weeks = [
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
].map((week) => {
  const part = week.id <= 5 ? 1 : 2
  return { ...week, part, label: part === 1 ? `Week ${week.id}` : `Stage ${week.id - 5}` }
})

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
]

// Days that are a pause to practise rather than new material.
const camps = new Set([7, 14])

export const lessons = titles.map((title, i) => {
  const day = i + 1
  return {
    day,
    title,
    week: weeks.find((w) => w.days.includes(day)).id,
    camp: camps.has(day),
  }
})

export const getLesson = (day) => lessons[day - 1]
// Part one counts in days; part two in lessons, since they are not paced one a day.
export const lessonLabel = (day) => (day <= CORE_DAYS ? `Day ${day}` : `Lesson ${day}`)
export const coreWeeks = weeks.filter((w) => w.part === 1)
export const deepStages = weeks.filter((w) => w.part === 2)
export const dayPath = (day) => `/course/day/${day}`
