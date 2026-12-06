import { useEffect } from 'react'
import { Link } from 'react-router-dom'
import { Check } from 'lucide-react'
import SiteHeader from '@/components/SiteHeader'
import RouteProfile from '@/components/RouteProfile'
import ScrollFilm from '@/components/ScrollFilm'
import CodeBlock from '@/components/CodeBlock'
import { coreWeeks, deepStages, getLesson, dayPath, lessonLabel, TOTAL_DAYS } from '@/data/course'
import { useProgress } from '@/lib/progress'

const dayOneProgram = `def simple_ai_program(input_data):
    if "hot" in input_data.lower():
        return "It's a good day for ice cream!"
    elif "cold" in input_data.lower():
        return "Perhaps a hot cup of tea is in order."
    else:
        return "I'm not sure what to recommend."

print(simple_ai_program("It's hot and sunny today"))`

// One continuous shot of the climb; the posters are its frames at each chapter start.
const film = {
  desktop: '/film/climb.mp4',
  mobile: '/film/climb-mobile.mp4',
  poster: (i) => `/film/poster-${i}.jpg`,
  mobilePoster: (i) => `/film/poster-mobile-${i}.jpg`,
}

const questions = [
  {
    q: 'Do I need to know how to code?',
    a: 'No. The lessons explain every idea in plain language first. The Python examples are there to read and tinker with, and each one is explained.',
  },
  {
    q: 'How long does a day take?',
    a: 'In part one, each lesson is a 5 to 12 minute read, and the four exercises that follow take another 20 to 40 minutes if you do them all. The part two lessons are longer and go deeper; give each one an evening.',
  },
  {
    q: 'What do I need to install?',
    a: 'Nothing to start. Most examples run right here in the browser. The ones that use TensorFlow, PyTorch or Hugging Face libraries need a free Google Colab notebook, and the page tells you when.',
  },
  {
    q: 'Where is my progress kept?',
    a: 'In this browser, on this device. There is no account, so nothing follows you to another device, and clearing site data resets it.',
  },
]

export default function HomePage() {
  const { completed, isDone, next } = useProgress()
  const started = completed.length > 0
  const finished = next === null

  useEffect(() => {
    document.title = 'The AI Explorer’s Guide: learn AI from first idea to your own model'
  }, [])

  const startLabel = finished ? 'Revisit day 1' : started ? `Continue with ${lessonLabel(next).toLowerCase()}` : 'Start day 1'
  const chapters = [
    {
      id: 'start',
      label: 'Start',
      kicker: 'A free AI course',
      title: 'From “What is AI?” to your own model',
      body: 'Fifty lessons, each with exercises and Python you run in your browser. Start with one a day. No experience needed.',
      tags: ['50 lessons', '200 exercises', 'Nothing to install'],
      actions: (
        <>
          <Link to={dayPath(next ?? 1)} className="btn btn-solid px-6 text-lg">
            {startLabel}
          </Link>
          <a href="#route" className="btn btn-quiet px-6 text-lg">
            See all 50 lessons
          </a>
        </>
      ),
    },
    {
      id: 'week-1',
      label: 'Week 1',
      align: 'right',
      kicker: 'Week 1, days 1 to 7',
      title: 'How machines learn from data',
      body: 'Data, algorithms, learning with and without labels, how to tell whether a model is right, and your first neural network.',
    },
    {
      id: 'week-2',
      label: 'Week 2',
      kicker: 'Week 2, days 8 to 14',
      title: 'Deep learning and language',
      body: 'Deeper networks, sequences, word embeddings, and the transformer, the design behind modern language models.',
    },
    {
      id: 'week-3',
      label: 'Week 3',
      align: 'right',
      kicker: 'Week 3, days 15 to 21',
      title: 'Large language models',
      body: 'How large language models work, how to prompt and fine-tune them, and the first steps toward agents that act.',
    },
    {
      id: 'summit',
      label: 'Summit',
      scroll: 1.8,
      kicker: 'Weeks 4 and 5, days 22 to 30',
      title: 'Agents, ethics, and a model of your own',
      body: 'Multi-agent systems and responsible AI, then a model you build and deploy yourself. Past the summit, twenty deeper lessons take you into building neural networks and language models from scratch.',
      actions: (
        <Link to={dayPath(next ?? 1)} className="btn btn-blaze px-6 text-lg">
          {finished ? 'Revisit day 1' : started ? `Continue with ${lessonLabel(next).toLowerCase()}` : 'Begin the climb'}
        </Link>
      ),
    },
  ]

  return (
    <>
      <SiteHeader />
      <main>
        <ScrollFilm film={film} chapters={chapters} />

        <section className="mx-auto mt-16 max-w-[84rem] px-4 sm:mt-24 sm:px-8">
          <h2 className="display text-[clamp(2rem,4.5vw,3.25rem)]">Part one at a glance: thirty days</h2>
          <div className="mt-10">
            <RouteProfile completed={completed} next={next} />
          </div>
        </section>

        <section id="route" className="mx-auto mt-20 max-w-[84rem] px-4 sm:mt-28 sm:px-8">
          <h2 className="display text-[clamp(2rem,4.5vw,3.25rem)]">The route, lesson by lesson</h2>
          <p className="mt-4 max-w-[40rem] font-body text-lg leading-relaxed text-ink-soft">
            Part one is the thirty-day route: one short lesson a day, from the first idea to a model you deploy.
          </p>
          <div className="mt-8 border-t border-ink">
            {coreWeeks.map((week) => {
              const doneCount = week.days.filter(isDone).length
              return (
                <div key={week.id} className="grid gap-x-12 gap-y-4 border-b border-line py-8 md:grid-cols-[20rem_1fr]">
                  <div>
                    <h3 className="flex items-center gap-2.5 text-xl font-bold">
                      <span className="h-3.5 w-3.5 rounded-full" style={{ background: `var(--color-week-${week.id})` }} />
                      {week.label}
                    </h3>
                    <p className="mt-1 text-lg font-semibold leading-snug">{week.title}</p>
                    <p className="mt-2 max-w-[28rem] text-ink-soft">{week.blurb}</p>
                    {doneCount > 0 && (
                      <p className="mt-3 text-sm font-semibold text-blaze">
                        {doneCount} of {week.days.length} done
                      </p>
                    )}
                  </div>
                  <ol className="grid content-start gap-x-8 sm:grid-cols-2">
                    {week.days.map((day) => (
                      <li key={day}>
                        <Link to={dayPath(day)} className="group flex items-start gap-3 rounded-lg py-2 leading-snug">
                          <span
                            className={`mt-px flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-bold tabular-nums ${
                              isDone(day) ? 'bg-blaze text-paper' : 'border border-ink/40'
                            }`}
                          >
                            {isDone(day) ? <Check className="h-3.5 w-3.5" strokeWidth={3} aria-label={`${lessonLabel(day)}, done`} /> : day}
                          </span>
                          <span className="underline-offset-4 group-hover:underline">{getLesson(day).title}</span>
                        </Link>
                      </li>
                    ))}
                  </ol>
                </div>
              )
            })}
          </div>

          <h3 className="display mt-16 text-[clamp(1.75rem,3.5vw,2.5rem)]">Part two: going deeper</h3>
          <p className="mt-4 max-w-[40rem] font-body text-lg leading-relaxed text-ink-soft">
            Twenty longer lessons for after the route, or alongside it. This is where you build models yourself: a neural
            network in plain numpy, a small language model, and the systems around them.
          </p>
          <div className="mt-8 border-t border-ink">
            {deepStages.map((week) => {
              const doneCount = week.days.filter(isDone).length
              return (
                <div key={week.id} className="grid gap-x-12 gap-y-4 border-b border-line py-8 md:grid-cols-[20rem_1fr]">
                  <div>
                    <h3 className="flex items-center gap-2.5 text-xl font-bold">
                      <span className="h-3.5 w-3.5 rounded-full" style={{ background: `var(--color-week-${week.id})` }} />
                      {week.label}
                    </h3>
                    <p className="mt-1 text-lg font-semibold leading-snug">{week.title}</p>
                    <p className="mt-2 max-w-[28rem] text-ink-soft">{week.blurb}</p>
                    <p className="mt-2 max-w-[28rem] text-sm text-ink-soft">{week.after}</p>
                    {doneCount > 0 && (
                      <p className="mt-3 text-sm font-semibold text-blaze">
                        {doneCount} of {week.days.length} done
                      </p>
                    )}
                  </div>
                  <ol className="grid content-start gap-x-8 sm:grid-cols-2">
                    {week.days.map((day) => (
                      <li key={day}>
                        <Link to={dayPath(day)} className="group flex items-start gap-3 rounded-lg py-2 leading-snug">
                          <span
                            className={`mt-px flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-bold tabular-nums ${
                              isDone(day) ? 'bg-blaze text-paper' : 'border border-ink/40'
                            }`}
                          >
                            {isDone(day) ? <Check className="h-3.5 w-3.5" strokeWidth={3} aria-label={`${lessonLabel(day)}, done`} /> : day}
                          </span>
                          <span className="underline-offset-4 group-hover:underline">{getLesson(day).title}</span>
                        </Link>
                      </li>
                    ))}
                  </ol>
                </div>
              )
            })}
          </div>
        </section>

        <section className="mx-auto mt-20 grid max-w-[84rem] gap-x-16 gap-y-8 px-4 sm:mt-28 sm:px-8 lg:grid-cols-2">
          <div>
            <h2 className="display text-[clamp(2rem,4.5vw,3.25rem)]">Read it, then run it</h2>
            <div className="mt-6 max-w-[34rem] space-y-4 font-body text-lg leading-relaxed">
              <p>
                Every day opens with a chapter of the story: you are an explorer crossing unfamiliar country, and each
                idea is a landmark on the way. The explanation comes first, the jargon second.
              </p>
              <p>
                Every day has exercises with answers you can reveal, and Python you can run on the page. Open the
                “Run it” tab, change a line, and see what the program does differently. This is the first program of
                the course, from day 1.
              </p>
            </div>
            <Link to={`${dayPath(1)}?tab=run`} className="btn btn-quiet mt-6">
              Run this program
            </Link>
          </div>
          <div className="min-w-0 self-center">
            <CodeBlock>
              <code>{dayOneProgram}</code>
            </CodeBlock>
          </div>
        </section>

        <section className="mx-auto mt-20 max-w-[84rem] px-4 sm:mt-28 sm:px-8">
          <h2 className="display text-[clamp(2rem,4.5vw,3.25rem)]">Before you set off</h2>
          <dl className="mt-8 grid gap-x-16 gap-y-8 md:grid-cols-2">
            {questions.map(({ q, a }) => (
              <div key={q} className="max-w-[34rem]">
                <dt className="text-lg font-bold">{q}</dt>
                <dd className="mt-1.5 font-body leading-relaxed text-ink-soft">{a}</dd>
              </div>
            ))}
          </dl>
        </section>
      </main>

      <footer className="mx-auto mt-24 flex max-w-[84rem] flex-wrap items-center justify-between gap-4 border-t border-line px-4 py-8 text-sm text-ink-soft sm:px-8">
        <p>Written by Paul Gedeon. {TOTAL_DAYS} lessons, free to read.</p>
        <a
          href="https://github.com/PaulGG-Code/30days-AI-Learning"
          target="_blank"
          rel="noreferrer"
          className="font-semibold text-ink underline underline-offset-4"
        >
          Source on GitHub
        </a>
      </footer>
    </>
  )
}
