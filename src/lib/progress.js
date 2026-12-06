import { useSyncExternalStore } from 'react'
import { TOTAL_DAYS } from '@/data/course'

// Completed days are kept in this browser only.
const KEY = 'ai-course:completed-days'
const listeners = new Set()
let cache = read()

function read() {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) || '[]')
    return Array.isArray(raw)
      ? [...new Set(raw.filter((d) => Number.isInteger(d) && d >= 1 && d <= TOTAL_DAYS))].sort((a, b) => a - b)
      : []
  } catch {
    return []
  }
}

function write(days) {
  cache = days
  try {
    localStorage.setItem(KEY, JSON.stringify(days))
  } catch {
    // Storage unavailable (private mode): progress lasts for this visit only.
  }
  listeners.forEach((fn) => fn())
}

function subscribe(fn) {
  listeners.add(fn)
  const onStorage = (e) => {
    if (e.key === KEY) {
      cache = read()
      fn()
    }
  }
  window.addEventListener('storage', onStorage)
  return () => {
    listeners.delete(fn)
    window.removeEventListener('storage', onStorage)
  }
}

export function toggleDay(day) {
  write(cache.includes(day) ? cache.filter((d) => d !== day) : [...cache, day].sort((a, b) => a - b))
}

export function useProgress() {
  const completed = useSyncExternalStore(subscribe, () => cache)
  // The first lesson not yet completed; null once every one is done.
  let next = null
  for (let d = 1; d <= TOTAL_DAYS; d++) {
    if (!completed.includes(d)) {
      next = d
      break
    }
  }
  return { completed, isDone: (d) => completed.includes(d), next, toggleDay }
}
