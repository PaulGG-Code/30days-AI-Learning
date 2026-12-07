import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { Check, ChevronDown } from 'lucide-react'
import { courseParts, getLesson, stageColor, dayPath, lessonLabel } from '@/data/course'
import { useProgress } from '@/lib/progress'

const partWords = { 1: 'one', 2: 'two', 3: 'three', 4: 'four' }

// Every lesson of the course, grouped by part, then by week or stage. Used as the lesson sidebar.
// The part that holds the open lesson is expanded; the others open on request.
export default function RouteList({ currentDay, onNavigate }) {
  const { isDone } = useProgress()
  const currentRef = useRef(null)
  const currentPart = getLesson(currentDay)?.part
  const [opened, setOpened] = useState(() => new Set())
  const isOpen = (id) => id === currentPart || opened.has(id)
  const toggle = (id) =>
    setOpened((prev) => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else next.add(id)
      return next
    })

  // Keep the open day in view in the scrolling list.
  useEffect(() => {
    const el = currentRef.current
    const box = el?.closest('[data-route-scroll]')
    if (box) box.scrollTop = el.offsetTop - box.clientHeight / 2
  }, [currentDay])

  return (
    <nav aria-label="All lessons">
      {courseParts.map((part) => {
        const days = part.stages.flatMap((stage) => stage.days)
        const done = days.filter(isDone).length
        const open = isOpen(part.id)
        return (
          <section key={part.id} className="border-t border-line first:border-t-0">
            <h2>
              <button
                type="button"
                onClick={() => toggle(part.id)}
                disabled={part.id === currentPart}
                aria-expanded={open}
                className="flex w-full items-start justify-between gap-3 rounded-lg px-3 py-4 text-left enabled:hover:bg-ink/10"
              >
                <span>
                  <span className="block text-xs font-bold uppercase tracking-[0.08em] text-ink-soft">Part {partWords[part.id]}</span>
                  <span className="block font-bold leading-snug">{part.title}</span>
                  <span className="block text-sm text-ink-soft">
                    Lessons {days[0]} to {days[days.length - 1]}
                    {done > 0 && `, ${done} done`}
                  </span>
                </span>
                {part.id !== currentPart && (
                  <ChevronDown className={`mt-1 h-4 w-4 shrink-0 text-ink-soft ${open ? 'rotate-180' : ''}`} aria-hidden="true" />
                )}
              </button>
            </h2>
            {open &&
              part.stages.map((week) => (
                <div key={week.id} className="mb-6">
                  <h3 className="mb-1 px-3 text-sm leading-snug">
                    <span className="flex items-center gap-2 font-bold">
                      <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: stageColor(week.id) }} />
                      {week.label}
                    </span>
                    <span className="block pl-[1.125rem] text-ink-soft">{week.title}</span>
                  </h3>
                  <ol>
                    {week.days.map((day) => {
                      const lesson = getLesson(day)
                      const current = day === currentDay
                      const dayDone = isDone(day)
                      return (
                        <li key={day}>
                          <Link
                            to={dayPath(day)}
                            onClick={onNavigate}
                            ref={current ? currentRef : undefined}
                            aria-current={current ? 'page' : undefined}
                            className={`flex items-start gap-3 rounded-lg px-3 py-2 text-[0.9375rem] leading-snug ${
                              current ? 'bg-ink text-paper' : 'hover:bg-ink/10'
                            }`}
                          >
                            <span
                              className={`mt-px flex h-6 w-6 shrink-0 items-center justify-center rounded-full font-bold tabular-nums ${
                                day > 99 ? 'text-[0.625rem]' : 'text-xs'
                              } ${dayDone ? 'bg-blaze text-paper' : current ? 'bg-paper text-ink' : 'border border-ink/40'}`}
                            >
                              {dayDone ? <Check className="h-3.5 w-3.5" strokeWidth={3} aria-label={`${lessonLabel(day)}, done`} /> : day}
                            </span>
                            <span>{lesson.title}</span>
                          </Link>
                        </li>
                      )
                    })}
                  </ol>
                </div>
              ))}
          </section>
        )
      })}
    </nav>
  )
}
