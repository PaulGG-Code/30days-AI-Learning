import { useEffect, useRef, useState } from 'react'

// Phones and touch tablets get the portrait cut of the film.
const SMALL_SCREEN = '(max-width: 860px), (hover: none) and (pointer: coarse)'

const clamp01 = (n) => Math.min(1, Math.max(0, n))

/**
 * A film that plays as the page scrolls, with chapters of text passing over it.
 *
 * The stage sticks under the site header while the chapters scroll past; the
 * scroll position inside this section picks the frame. The film is fetched
 * whole and played from memory so seeking never waits on the network. Until a
 * frame is painted (and always, when the reader prefers reduced motion) a
 * still from the current chapter stands in.
 *
 * film: { desktop, mobile, poster(i), mobilePoster(i) }
 * chapters: [{ id, label, kicker, title, body, tags?, actions?, align?, scroll? }]
 */
export default function ScrollFilm({ film, chapters }) {
  const rootRef = useRef(null)
  const stageRef = useRef(null)
  const videoRef = useRef(null)
  const [active, setActive] = useState(0)
  const [painted, setPainted] = useState(false)

  useEffect(() => {
    const root = rootRef.current
    const stage = stageRef.current
    const video = videoRef.current
    const bands = [...root.querySelectorAll('[data-film-chapter]')]
    const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    const small = window.matchMedia(SMALL_SCREEN).matches
    const abort = new AbortController()
    let frame = 0
    let duration = 0
    let blobUrl = null

    const update = () => {
      frame = 0
      const top = parseFloat(getComputedStyle(stage).top) || 0
      const stageHeight = stage.offsetHeight
      const rect = root.getBoundingClientRect()
      const span = rect.height - stageHeight
      const progress = span > 0 ? clamp01((top - rect.top) / span) : 0
      root.style.setProperty('--film-p', progress.toFixed(4))

      const middle = top + stageHeight / 2
      let index = 0
      bands.forEach((band, i) => {
        if (band.getBoundingClientRect().top <= middle) index = i
      })
      setActive((current) => (current === index ? current : index))

      // One seek at a time: the next target is read when this one lands.
      if (duration && !video.seeking) {
        const target = Math.min(duration - 0.05, progress * duration)
        if (Math.abs(video.currentTime - target) > 0.02) video.currentTime = target
      }
    }
    const request = () => {
      if (!frame) frame = requestAnimationFrame(update)
    }

    const onMeta = () => {
      duration = video.duration || 0
      request()
    }
    const onFrame = () => setPainted(true)
    // iOS decodes nothing until the video has been played from a gesture.
    const prime = () => {
      const attempt = video.play()
      if (attempt) attempt.then(() => video.pause()).catch(() => {})
    }

    window.addEventListener('scroll', request, { passive: true })
    window.addEventListener('resize', request)
    video.addEventListener('seeked', request)
    request()

    if (!reduceMotion) {
      video.addEventListener('loadedmetadata', onMeta)
      video.addEventListener('loadeddata', onFrame)
      video.addEventListener('seeked', onFrame)
      window.addEventListener('touchstart', prime, { once: true, passive: true })
      fetch(small ? film.mobile : film.desktop, { signal: abort.signal })
        .then((response) => (response.ok ? response.blob() : Promise.reject(new Error(response.status))))
        .then((blob) => {
          blobUrl = URL.createObjectURL(blob)
          video.src = blobUrl
          video.load()
        })
        .catch(() => {}) // The stills stay in place if the film cannot load.
    }

    return () => {
      abort.abort()
      if (frame) cancelAnimationFrame(frame)
      window.removeEventListener('scroll', request)
      window.removeEventListener('resize', request)
      window.removeEventListener('touchstart', prime)
      video.removeEventListener('seeked', request)
      video.removeEventListener('loadedmetadata', onMeta)
      video.removeEventListener('loadeddata', onFrame)
      video.removeEventListener('seeked', onFrame)
      video.removeAttribute('src')
      video.load()
      if (blobUrl) URL.revokeObjectURL(blobUrl)
    }
  }, [film.desktop, film.mobile])

  const jumpTo = (index) => {
    const band = rootRef.current.querySelectorAll('[data-film-chapter]')[index]
    const top = parseFloat(getComputedStyle(stageRef.current).top) || 0
    window.scrollTo({ top: band.getBoundingClientRect().top + window.scrollY - top + 1 })
  }

  return (
    <section className="film" ref={rootRef}>
      <div className="film-stage" ref={stageRef} data-painted={painted}>
        <picture aria-hidden="true">
          <source media={SMALL_SCREEN} srcSet={film.mobilePoster(active)} />
          <img src={film.poster(active)} alt="" fetchPriority="high" />
        </picture>
        <video ref={videoRef} muted playsInline preload="auto" aria-hidden="true" tabIndex={-1} />
        <div className="film-progress" aria-hidden="true">
          <span />
        </div>
        <nav className="film-nav" aria-label="Course stages">
          {chapters.map((chapter, i) => (
            <button key={chapter.id} type="button" aria-current={active === i ? 'step' : undefined} onClick={() => jumpTo(i)}>
              {chapter.label}
            </button>
          ))}
        </nav>
      </div>

      <div className="film-story">
        {chapters.map((chapter, i) => {
          const Heading = i === 0 ? 'h1' : 'h2'
          return (
            <article
              key={chapter.id}
              id={chapter.id}
              className="film-chapter"
              data-film-chapter=""
              data-align={chapter.align ?? 'left'}
              style={{ minHeight: `calc(var(--film-h) * ${chapter.scroll ?? 1.5})` }}
            >
              <div className="film-pin">
                <div className="film-copy">
                  <p className="film-kicker">{chapter.kicker}</p>
                  <Heading className="film-title display">{chapter.title}</Heading>
                  <p className="film-body">{chapter.body}</p>
                  {chapter.tags && (
                    <ul className="film-tags">
                      {chapter.tags.map((tag) => (
                        <li key={tag}>{tag}</li>
                      ))}
                    </ul>
                  )}
                  {chapter.actions && <div className="film-actions">{chapter.actions}</div>}
                </div>
              </div>
            </article>
          )
        })}
      </div>
    </section>
  )
}
