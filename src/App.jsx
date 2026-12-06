import { lazy, Suspense, useEffect } from 'react'
import { BrowserRouter, Routes, Route, Navigate, useLocation } from 'react-router-dom'
import HomePage from './pages/HomePage'
import { dayPath, TOTAL_DAYS } from './data/course'
import { useProgress } from './lib/progress'

// The lesson reader brings the markdown and highlighting code; the home page doesn't need it.
const LessonPage = lazy(() => import('./pages/LessonPage'))

function ScrollToTop() {
  const { pathname } = useLocation()
  useEffect(() => {
    window.scrollTo(0, 0)
  }, [pathname])
  return null
}

// /course goes to wherever the reader left off.
function ResumeCourse() {
  const { next } = useProgress()
  return <Navigate to={dayPath(next ?? 1)} replace />
}

// The landing page links here as /?day=N, which always resolves on the host
// even without rewrite rules; send those straight to the lesson.
function Home() {
  const { search } = useLocation()
  const day = Number(new URLSearchParams(search).get('day'))
  if (Number.isInteger(day) && day >= 1 && day <= TOTAL_DAYS) {
    return <Navigate to={dayPath(day)} replace />
  }
  return <HomePage />
}

export default function App() {
  return (
    <BrowserRouter>
      <ScrollToTop />
      <Suspense fallback={null}>
      <Routes>
        <Route path="/" element={<Home />} />
        <Route path="/course" element={<ResumeCourse />} />
        <Route path="/course/day/:dayId" element={<LessonPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
      </Suspense>
    </BrowserRouter>
  )
}
