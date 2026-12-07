import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { lessons as allLessons, coreWeeks as weeks, dayPath, CORE_DAYS as TOTAL_DAYS } from '@/data/course'

// The chart covers part one, the thirty-day route.
const lessons = allLessons.slice(0, TOTAL_DAYS)

// The month drawn as a trail's elevation profile: thirty waypoints climbing
// through five bands, with a flat stretch at each weekend camp. The heights
// are illustrative, not a measurement.
const HEIGHT = [
  6, 11, 17, 22, 28, 34, 35,
  41, 47, 52, 57, 63, 69, 70,
  75, 80, 84, 88, 91, 95, 99,
  103, 105, 107, 112, 117, 121, 122,
  125, 127,
]

const W = 1200
const H = 380
const PAD_X = 36
const BASE = 316
const TOP = 34
const x = (day) => PAD_X + ((day - 1) * (W - PAD_X * 2)) / (TOTAL_DAYS - 1)
const y = (day) => BASE - (HEIGHT[day - 1] / 127) * (BASE - TOP)
const pt = (day) => `${x(day).toFixed(1)},${y(day).toFixed(1)}`

const weekColor = (id) => `var(--color-week-${id})`

export default function RouteProfile({ completed, next }) {
  const [hover, setHover] = useState(null)
  const navigate = useNavigate()
  const nextOnRoute = next !== null && next <= TOTAL_DAYS ? next : null
  const shown = hover ?? nextOnRoute ?? TOTAL_DAYS
  const lesson = lessons[shown - 1]
  const line = lessons.map((l) => pt(l.day)).join(' ')
  // Walked stretch: up to the last day completed without a gap.
  const walkedTo = nextOnRoute === null ? TOTAL_DAYS : nextOnRoute - 1
  const walked = lessons.slice(0, walkedTo).map((l) => pt(l.day)).join(' ')
  const labelLeft = (x(shown) / W) * 100
  const flip = labelLeft > 55

  return (
    <div className="overflow-x-auto pb-2">
      <div className="relative min-w-[760px]">
        <div
          className="pointer-events-none absolute top-0 text-sm leading-tight"
          style={flip ? { right: `${100 - labelLeft}%`, textAlign: 'right' } : { left: `${labelLeft}%` }}
          aria-hidden="true"
        >
          <div className="font-semibold">
            Day {shown}
            {hover === null && nextOnRoute !== null && <span className="text-blaze"> {completed.length ? 'is next' : 'starts here'}</span>}
          </div>
          <div className="text-ink-soft">{lesson.title}</div>
        </div>

        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="block w-full"
          role="img"
          aria-label={`Part one of the course: 30 days in five weeks. ${completed.filter((d) => d <= TOTAL_DAYS).length} of 30 days completed.`}
          onMouseLeave={() => setHover(null)}
        >
          {/* Elevation bands, one per week */}
          {weeks.map((w) => {
            const first = w.days[0]
            const last = w.days[w.days.length - 1]
            const start = first === 1 ? first : first - 1
            const pts = []
            for (let d = start; d <= last; d++) pts.push(pt(d))
            return (
              <polygon
                key={w.id}
                points={`${x(start)},${BASE} ${pts.join(' ')} ${x(last)},${BASE}`}
                fill={weekColor(w.id)}
                opacity="0.55"
              />
            )
          })}
          <line x1={PAD_X} y1={BASE} x2={W - PAD_X} y2={BASE} stroke="var(--color-ink)" strokeWidth="1.5" />

          {/* The trail: dashed ahead, solid magenta behind */}
          <polyline
            points={line}
            fill="none"
            stroke="var(--color-ink)"
            strokeWidth="2"
            strokeDasharray="2 7"
            strokeLinecap="round"
          />
          {walkedTo > 1 && (
            <polyline
              className="route-draw"
              points={walked}
              fill="none"
              stroke="var(--color-blaze)"
              strokeWidth="3.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              pathLength="1"
            />
          )}

          {/* Guide from the labelled waypoint up to its label */}
          <line x1={x(shown)} y1={y(shown) - 12} x2={x(shown)} y2={44} stroke="var(--color-ink)" strokeWidth="1" opacity="0.35" />

          {lessons.map((l) => {
            const done = completed.includes(l.day)
            const active = l.day === shown
            const cx = x(l.day)
            const cy = y(l.day)
            return (
              <g
                key={l.day}
                className="cursor-pointer"
                onMouseEnter={() => setHover(l.day)}
                onClick={() => navigate(dayPath(l.day))}
              >
                <rect x={cx - 19} y={TOP - 20} width="38" height={BASE - TOP + 40} fill="transparent" />
                {l.camp ? (
                  <path
                    d={`M${cx - 9},${cy + 6} L${cx},${cy - 9} L${cx + 9},${cy + 6} Z`}
                    fill={done ? 'var(--color-blaze)' : 'var(--color-raised)'}
                    stroke={done ? 'var(--color-blaze)' : 'var(--color-ink)'}
                    strokeWidth="2"
                    strokeLinejoin="round"
                  />
                ) : (
                  <circle
                    cx={cx}
                    cy={cy}
                    r={active ? 8 : 6}
                    fill={done ? 'var(--color-blaze)' : 'var(--color-raised)'}
                    stroke={done ? 'var(--color-blaze)' : 'var(--color-ink)'}
                    strokeWidth="2"
                  />
                )}
                {active && !l.camp && <circle cx={cx} cy={cy} r="13" fill="none" stroke="var(--color-ink)" strokeWidth="1.5" />}
              </g>
            )
          })}

          {/* Week ticks and names along the baseline */}
          {weeks.map((w) => {
            const first = w.days[0]
            const last = w.days[w.days.length - 1]
            return (
              <g key={w.id} fontFamily="var(--font-display)" fill="var(--color-ink)">
                <line x1={x(first)} y1={BASE} x2={x(first)} y2={BASE + 10} stroke="var(--color-ink)" strokeWidth="1.5" />
                <text x={x(first)} y={BASE + 30} fontSize="15" fontWeight="700" textAnchor={first === 29 ? 'middle' : 'start'} dx={first === 29 ? 20 : -3}>
                  Week {w.id}
                </text>
                <text x={x(first)} y={BASE + 50} fontSize="14" fill="var(--color-ink-soft)" textAnchor={first === 29 ? 'middle' : 'start'} dx={first === 29 ? 20 : -3}>
                  Days {first}–{last}
                </text>
              </g>
            )
          })}
        </svg>
      </div>
    </div>
  )
}
