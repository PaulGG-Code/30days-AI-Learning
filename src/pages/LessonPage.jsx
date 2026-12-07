import { useEffect, useState } from 'react'
import { Link, Navigate, useParams, useSearchParams } from 'react-router-dom'
import { ArrowLeft, ArrowRight, Check, X } from 'lucide-react'
import SiteHeader from '@/components/SiteHeader'
import RouteList from '@/components/RouteList'
import Markdown, { cleanLesson, headingsOf } from '@/components/Markdown'
import CodeRunner from '@/components/CodeRunner'
import { getLesson, weeks, stageColor, dayPath, lessonLabel, CORE_DAYS, TOTAL_DAYS } from '@/data/course'
import { useProgress } from '@/lib/progress'

const lessonFiles = import.meta.glob('/src/book/day-*/README.md', { query: '?raw', import: 'default' })
const exampleFiles = import.meta.glob('/src/examples/day-*/*.py', { query: '?raw', import: 'default' })
const exerciseTexts = import.meta.glob('/src/book/day-*/EXERCISES.md', { query: '?raw', import: 'default' })
const exerciseFiles = import.meta.glob('/src/exercises/day-*/*.py', { query: '?raw', import: 'default' })

const TABS = [
  { id: 'lesson', label: 'Lesson' },
  { id: 'exercises', label: 'Exercises' },
  { id: 'code', label: 'Example code' },
  { id: 'run', label: 'Run it' },
]

const loadCode = (glob, dir, kind) =>
  Promise.all(
    Object.keys(glob)
      .filter((k) => k.startsWith(dir))
      .sort()
      .map((k) => glob[k]().then((content) => ({ name: k.split('/').pop(), content, kind }))),
  )

const EMPTY = { day: null, text: '', exercises: '', files: [], failed: false }

function useLesson(day) {
  const [state, setState] = useState(EMPTY)
  useEffect(() => {
    let live = true
    const dir = `day-${String(day).padStart(2, '0')}`
    Promise.all([
      lessonFiles[`/src/book/${dir}/README.md`]?.() ?? Promise.reject(new Error('missing lesson')),
      exerciseTexts[`/src/book/${dir}/EXERCISES.md`]?.() ?? '',
      loadCode(exampleFiles, `/src/examples/${dir}/`, 'example'),
      loadCode(exerciseFiles, `/src/exercises/${dir}/`, 'exercise'),
    ]).then(
      ([text, exercises, examples, starters]) =>
        live && setState({ day, text: cleanLesson(text), exercises, files: [...examples, ...starters], failed: false }),
      () => live && setState({ ...EMPTY, day, failed: true }),
    )
    return () => {
      live = false
    }
  }, [day])
  return { ...state, loading: state.day !== day }
}

export default function LessonPage() {
  const { dayId } = useParams()
  const day = Number(dayId)
  const valid = Number.isInteger(day) && day >= 1 && day <= TOTAL_DAYS
  if (!valid) return <Navigate to="/" replace />
  return <Lesson day={day} />
}

function Lesson({ day }) {
  const [params, setParams] = useSearchParams()
  const [routeOpen, setRouteOpen] = useState(false)
  const { isDone, toggleDay } = useProgress()
  const { text, exercises, files, loading, failed } = useLesson(day)
  const examples = files.filter((f) => f.kind === 'example')

  const lesson = getLesson(day)
  const week = weeks[lesson.week - 1]
  const tab = TABS.some((t) => t.id === params.get('tab')) ? params.get('tab') : 'lesson'
  const done = isDone(day)
  const prev = day > 1 ? getLesson(day - 1) : null
  const next = day < TOTAL_DAYS ? getLesson(day + 1) : null
  const minutes = Math.max(1, Math.round(text.split(/\s+/).length / 220))
  const headings = headingsOf(text)

  useEffect(() => {
    document.title = `${lessonLabel(day)}: ${lesson.title} | The AI Explorer’s Guide`
    setRouteOpen(false)
  }, [day, lesson.title])

  useEffect(() => {
    if (!routeOpen) return
    const onKey = (e) => e.key === 'Escape' && setRouteOpen(false)
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [routeOpen])

  const selectTab = (id) => setParams(id === 'lesson' ? {} : { tab: id }, { replace: true })
  const exerciseCount = (exercises.match(/^## /gm) || []).length

  return (
    <>
      <SiteHeader onOpenRoute={() => setRouteOpen(true)} />

      {/* Small screens: the list of days slides over the page */}
      {routeOpen && (
        <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="All lessons">
          <div className="absolute inset-0 bg-black/60" onClick={() => setRouteOpen(false)} />
          <div data-route-scroll className="absolute inset-y-0 left-0 w-[min(22rem,88vw)] overflow-y-auto bg-paper px-2 pb-8 shadow-xl">
            <div className="sticky top-0 flex justify-end bg-paper py-2">
              <button
                type="button"
                autoFocus
                onClick={() => setRouteOpen(false)}
                className="inline-flex h-11 items-center gap-2 rounded-full px-3 font-semibold hover:bg-ink/10"
              >
                <X className="h-5 w-5" aria-hidden="true" />
                Close
              </button>
            </div>
            <RouteList currentDay={day} onNavigate={() => setRouteOpen(false)} />
          </div>
        </div>
      )}

      <div className="mx-auto flex max-w-[84rem] gap-10 px-4 sm:px-8">
        <aside data-route-scroll className="sticky top-14 hidden h-[calc(100vh-3.5rem)] w-[19rem] shrink-0 overflow-y-auto py-8 pr-2 lg:block">
          <RouteList currentDay={day} />
        </aside>

        <main className="min-w-0 flex-1 pb-24 pt-8 sm:pt-12">
          <p className="flex items-center gap-2 text-[0.9375rem] font-semibold">
            <span className="h-2.5 w-2.5 rounded-full" style={{ background: stageColor(week.id) }} />
            {day <= CORE_DAYS ? `${week.label}, day ${day} of ${CORE_DAYS}` : `${week.label}: ${week.title}, lesson ${day} of ${TOTAL_DAYS}`}
            {!loading && !failed && <span className="font-normal text-ink-soft">About {minutes} min to read</span>}
          </p>
          <h1 className="display mt-3 max-w-[20ch] text-[clamp(2.25rem,5.5vw,4rem)]">{lesson.title}</h1>
          {week.after && <p className="mt-3 text-[0.9375rem] text-ink-soft">{week.after}</p>}

          <div role="tablist" aria-label="Parts of this lesson" className="mt-8 flex gap-1 overflow-x-auto border-b border-line">
            {TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                role="tab"
                id={`tab-${t.id}`}
                aria-selected={tab === t.id}
                aria-controls="tabpanel"
                onClick={() => selectTab(t.id)}
                className={`-mb-px min-h-11 shrink-0 whitespace-nowrap border-b-[3px] px-3 font-semibold sm:px-4 ${
                  tab === t.id ? 'border-blaze' : 'border-transparent text-ink-soft hover:text-ink'
                }`}
              >
                {t.label}
                {!loading && t.id === 'code' && <span className="ml-1.5 font-normal text-ink-soft">{examples.length}</span>}
                {!loading && t.id === 'exercises' && <span className="ml-1.5 font-normal text-ink-soft">{exerciseCount}</span>}
              </button>
            ))}
          </div>

          <div id="tabpanel" role="tabpanel" aria-labelledby={`tab-${tab}`} className="mt-8">
            {failed ? (
              <p className="max-w-[40rem]">
                This lesson didn’t load. Check your connection and{' '}
                <button type="button" className="font-semibold underline underline-offset-2" onClick={() => window.location.reload()}>
                  reload the page
                </button>
                .
              </p>
            ) : loading ? (
              <p className="text-ink-soft">Loading {lessonLabel(day).toLowerCase()}…</p>
            ) : tab === 'lesson' ? (
              <div className="flex gap-12">
                <article className="lesson-prose min-w-0">
                  <Markdown>{text}</Markdown>
                </article>
                {headings.length > 2 && (
                  <nav aria-label="In this lesson" className="sticky top-24 hidden w-56 shrink-0 self-start text-sm xl:block">
                    <h2 className="font-bold">In this lesson</h2>
                    <ul className="mt-2 space-y-2 border-l border-line pl-4 text-ink-soft">
                      {headings.map((h) => (
                        <li key={h.id}>
                          <a href={`#${h.id}`} className="hover:text-ink">
                            {h.title}
                          </a>
                        </li>
                      ))}
                    </ul>
                  </nav>
                )}
              </div>
            ) : tab === 'exercises' ? (
              exercises ? (
                <article className="lesson-prose exercises">
                  <Markdown exercises>{exercises}</Markdown>
                </article>
              ) : (
                <p className="max-w-[40rem]">{lessonLabel(day)} has no exercises yet.</p>
              )
            ) : tab === 'code' ? (
              examples.length ? (
                <div className="max-w-[52rem] space-y-10">
                  {examples.map((ex) => (
                    <section key={ex.name}>
                      <h2 className="mb-2 font-mono text-sm font-semibold">{ex.name}</h2>
                      <Markdown>{`~~~~python\n${ex.content}\n~~~~`}</Markdown>
                    </section>
                  ))}
                </div>
              ) : (
                <p className="max-w-[40rem]">
                  {lessonLabel(day)} has no example file.{' '}
                  {lesson.camp ? 'It’s a challenge day: the exercises are in the lesson itself.' : 'The lesson stands on its own.'}
                </p>
              )
            ) : (
              <CodeRunner key={day} files={files} initialFile={params.get('file')} />
            )}
          </div>

          {!loading && !failed && (
            <div className="mt-16 max-w-[52rem] border-t border-line pt-8">
              {done ? (
                <p className="flex flex-wrap items-center gap-3 font-semibold">
                  <span className="flex h-7 w-7 items-center justify-center rounded-full bg-blaze text-paper">
                    <Check className="h-4 w-4" strokeWidth={3} aria-hidden="true" />
                  </span>
                  {lessonLabel(day)} is done.
                  <button type="button" className="font-normal underline underline-offset-2" onClick={() => toggleDay(day)}>
                    Undo
                  </button>
                </p>
              ) : (
                <button type="button" className="btn btn-solid" onClick={() => toggleDay(day)}>
                  Mark {lessonLabel(day).toLowerCase()} done
                </button>
              )}

              <nav aria-label="Previous and next lesson" className="mt-10 grid gap-4 sm:grid-cols-2">
                {prev ? (
                  <Link to={dayPath(prev.day)} className="group rounded-xl border border-line p-4 hover:border-ink">
                    <span className="flex items-center gap-1.5 text-sm text-ink-soft">
                      <ArrowLeft className="h-4 w-4" aria-hidden="true" />
                      {lessonLabel(prev.day)}
                    </span>
                    <span className="mt-1 block font-semibold">{prev.title}</span>
                  </Link>
                ) : (
                  <span />
                )}
                {next ? (
                  <Link to={dayPath(next.day)} className="group rounded-xl border border-line p-4 text-right hover:border-ink">
                    <span className="flex items-center justify-end gap-1.5 text-sm text-ink-soft">
                      {lessonLabel(next.day)}
                      <ArrowRight className="h-4 w-4" aria-hidden="true" />
                    </span>
                    <span className="mt-1 block font-semibold">{next.title}</span>
                  </Link>
                ) : (
                  <Link to="/" className="rounded-xl border border-line p-4 text-right hover:border-ink">
                    <span className="text-sm text-ink-soft">That was the last lesson</span>
                    <span className="mt-1 block font-semibold">Back to the route</span>
                  </Link>
                )}
              </nav>
            </div>
          )}
        </main>
      </div>
    </>
  )
}
