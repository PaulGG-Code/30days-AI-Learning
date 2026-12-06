// The course outline. Lesson text lives in src/book, example code in src/examples.

export const TOTAL_DAYS = 30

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
]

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
export const dayPath = (day) => `/course/day/${day}`
