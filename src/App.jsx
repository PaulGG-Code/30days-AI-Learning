import { lazy, Suspense, useEffect } from 'react'
import { BrowserRouter, HashRouter, Routes, Route, Navigate, useLocation } from 'react-router-dom'
import HomePage from './pages/HomePage'
import { dayPath } from './data/course'
import { useProgress } from './lib/progress'

// The lesson reader brings the markdown and highlighting code; the home page doesn't need it.
// The copy hosted under the landing page is served from a subfolder with no
// server-side routing, so it keeps its routes in the URL hash.
const Router = import.meta.env.VITE_ROUTER === 'hash' ? HashRouter : BrowserRouter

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

export default function App() {
  return (
    <Router>
      <ScrollToTop />
      <Suspense fallback={null}>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/course" element={<ResumeCourse />} />
        <Route path="/course/day/:dayId" element={<LessonPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
      </Suspense>
    </Router>
  )
}
