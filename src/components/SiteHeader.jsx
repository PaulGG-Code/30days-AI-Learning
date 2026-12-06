import { Link } from 'react-router-dom'
import { Menu } from 'lucide-react'
import { useProgress } from '@/lib/progress'
import { TOTAL_DAYS } from '@/data/course'

export default function SiteHeader({ onOpenRoute }) {
  const { completed } = useProgress()
  return (
    <header className="sticky top-0 z-30 border-b border-line bg-paper/90 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-[84rem] items-center gap-3 px-4 sm:px-8">
        {onOpenRoute && (
          <button
            type="button"
            onClick={onOpenRoute}
            className="-ml-2 inline-flex h-11 items-center gap-2 rounded-full px-3 font-semibold hover:bg-ink/10 lg:hidden"
          >
            <Menu className="h-5 w-5" aria-hidden="true" />
            All days
          </button>
        )}
        <Link to="/" className={`display text-xl ${onOpenRoute ? 'hidden sm:block' : ''}`}>
          The AI Explorer’s Guide
        </Link>
        <div className="ml-auto flex items-center gap-3 text-sm">
          <span className="text-ink-soft">
            {completed.length} of {TOTAL_DAYS} lessons done
          </span>
          <span
            className="hidden h-2 w-28 overflow-hidden rounded-full bg-line sm:block"
            role="progressbar"
            aria-label="Course progress"
            aria-valuemin={0}
            aria-valuemax={TOTAL_DAYS}
            aria-valuenow={completed.length}
          >
            <span className="block h-full bg-blaze" style={{ width: `${(completed.length / TOTAL_DAYS) * 100}%` }} />
          </span>
        </div>
      </div>
    </header>
  )
}
