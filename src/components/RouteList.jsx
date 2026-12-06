import { useEffect, useRef } from 'react'
import { Link } from 'react-router-dom'
import { Check } from 'lucide-react'
import { weeks, getLesson, dayPath } from '@/data/course'
import { useProgress } from '@/lib/progress'

// Every day of the course, grouped by week. Used as the lesson sidebar.
export default function RouteList({ currentDay, onNavigate }) {
  const { isDone } = useProgress()
  const currentRef = useRef(null)

  // Keep the open day in view in the scrolling list.
  useEffect(() => {
    const el = currentRef.current
    const box = el?.closest('[data-route-scroll]')
    if (box) box.scrollTop = el.offsetTop - box.clientHeight / 2
  }, [currentDay])

  return (
    <nav aria-label="All days">
      {weeks.map((week) => (
        <section key={week.id} className="mb-6">
          <h2 className="mb-1 px-3 text-sm leading-snug">
            <span className="flex items-center gap-2 font-bold">
              <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: `var(--color-week-${week.id})` }} />
              Week {week.id}
            </span>
            <span className="block pl-[1.125rem] text-ink-soft">{week.title}</span>
          </h2>
          <ol>
            {week.days.map((day) => {
              const lesson = getLesson(day)
              const current = day === currentDay
              const done = isDone(day)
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
                      className={`mt-px flex h-6 w-6 shrink-0 items-center justify-center rounded-full text-xs font-bold tabular-nums ${
                        done ? 'bg-blaze text-paper' : current ? 'bg-paper text-ink' : 'border border-ink/40'
                      }`}
                    >
                      {done ? <Check className="h-3.5 w-3.5" strokeWidth={3} aria-label={`Day ${day}, done`} /> : day}
                    </span>
                    <span>{lesson.title}</span>
                  </Link>
                </li>
              )
            })}
          </ol>
        </section>
      ))}
    </nav>
  )
}
