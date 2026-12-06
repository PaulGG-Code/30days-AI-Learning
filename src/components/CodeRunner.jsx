import { useEffect, useRef, useState } from 'react'
import { Play, RotateCcw } from 'lucide-react'

const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.25.1/full/'
// Libraries with no browser build: code that imports them has to run elsewhere.
const NOT_IN_BROWSER = ['tensorflow', 'keras', 'torch', 'transformers', 'datasets', 'evaluate', 'openai', 'fastapi', 'flask', 'uvicorn']
// These start a web server, which a notebook can't usefully host either.
const SERVERS = ['fastapi', 'flask', 'uvicorn']
const SCRATCH = 'print("Hello, explorer")\n'

// A browser tab has no terminal, so input() asks through a dialog instead
// and echoes the answer into the output. Cancelling the dialog stops the run.
const INPUT_SHIM = `
import builtins
import _course_io

class InputCancelled(Exception):
    pass

def _input(prompt=""):
    answer = _course_io.ask(str(prompt))
    if answer is None:
        raise InputCancelled()
    print(f"{prompt}{answer}")
    return answer

builtins.input = _input
`

let runtime // one Python runtime shared across lessons
const courseIo = { ask: () => null } // each run points this at its own dialog

function loadRuntime() {
  runtime ??= new Promise((resolve, reject) => {
    const script = document.createElement('script')
    script.src = `${PYODIDE}pyodide.js`
    script.onload = () =>
      window
        .loadPyodide({ indexURL: PYODIDE })
        .then((py) => {
          py.registerJsModule('_course_io', courseIo)
          return py
        })
        .then(resolve, reject)
    script.onerror = () => reject(new Error('offline'))
    document.head.appendChild(script)
  }).catch((err) => {
    runtime = undefined
    throw err
  })
  return runtime
}

const blockedImports = (code) =>
  NOT_IN_BROWSER.filter((lib) => new RegExp(`^\\s*(?:import|from)\\s+${lib}\\b`, 'm').test(code))

export default function CodeRunner({ examples }) {
  const [file, setFile] = useState(0)
  const starting = examples[file]?.content ?? SCRATCH
  const [code, setCode] = useState(starting)
  const [status, setStatus] = useState('idle') // idle | loading | running | done | error
  const [output, setOutput] = useState('')
  const [copied, setCopied] = useState(false)
  const runId = useRef(0)

  useEffect(() => {
    setCode(starting)
    setStatus('idle')
    setOutput('')
  }, [starting])

  const blocked = blockedImports(code)
  const needsServer = blocked.some((lib) => SERVERS.includes(lib))
  const busy = status === 'loading' || status === 'running'

  async function copy() {
    try {
      await navigator.clipboard.writeText(code)
      setCopied(true)
      setTimeout(() => setCopied(false), 1600)
    } catch {
      // Clipboard blocked: the code can still be selected in the editor.
    }
  }

  async function run() {
    if (blocked.length) return
    const id = ++runId.current
    setOutput('')
    setStatus('loading')
    let py
    try {
      py = await loadRuntime()
    } catch {
      if (id !== runId.current) return
      setStatus('error')
      setOutput('Python could not be downloaded. Check your connection, then run the code again.')
      return
    }
    let out = ''
    const write = (line) => {
      out += line + '\n'
    }
    // The dialog shows the last lines printed, so the question has its context.
    courseIo.ask = (prompt) => {
      const recent = out.trimEnd().split('\n').slice(-6).join('\n')
      return window.prompt(`${recent}\n${prompt}`.trim() || 'The program is waiting for input')
    }
    py.setStdout({ batched: write })
    py.setStderr({ batched: write })
    try {
      await py.loadPackagesFromImports(code)
      if (id !== runId.current) return
      setStatus('running')
      await py.runPythonAsync(INPUT_SHIM)
      await py.runPythonAsync(code)
      if (id !== runId.current) return
      setStatus('done')
      setOutput(out.trimEnd() || 'The code ran and printed nothing.')
    } catch (err) {
      if (id !== runId.current) return
      if (err.type === 'InputCancelled') {
        setStatus('done')
        setOutput(`${out}Stopped, because the input dialog was cancelled.`)
        return
      }
      setStatus('error')
      const missing = err.type === 'ModuleNotFoundError' && /No module named '([^']+)'/.exec(String(err.message))
      setOutput(
        missing
          ? `${out}This code needs the "${missing[1]}" library, which isn’t available in the browser. Copy the code into a Google Colab notebook or run it on your own computer.`
          : (out + String(err.message ?? err)).trimEnd(),
      )
    }
  }

  // Tab inserts spaces instead of leaving the editor; Escape releases focus.
  function onKeyDown(e) {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
      e.preventDefault()
      if (!busy) run()
    } else if (e.key === 'Tab' && !e.shiftKey) {
      e.preventDefault()
      const el = e.currentTarget
      const { selectionStart: s, selectionEnd: end } = el
      const next = code.slice(0, s) + '    ' + code.slice(end)
      setCode(next)
      requestAnimationFrame(() => el.setSelectionRange(s + 4, s + 4))
    } else if (e.key === 'Escape') {
      e.currentTarget.blur()
    }
  }

  return (
    <div className="max-w-[52rem]">
      {blocked.length > 0 ? (
        <p className="max-w-[40rem] rounded-lg border border-week-3 bg-week-3/20 px-4 py-3 text-[0.9375rem]">
          This code can’t run here: it uses {blocked.join(', ')}, which a browser can’t load.{' '}
          {needsServer ? (
            'It starts a web server, so run it on your own computer with Python installed. The comment at the top of the file has the commands.'
          ) : (
            <>
              Copy it into{' '}
              <a
                className="font-semibold underline underline-offset-2"
                href="https://colab.research.google.com/#create=true"
                target="_blank"
                rel="noreferrer"
              >
                a new Google Colab notebook
              </a>{' '}
              to run it as written.
            </>
          )}
        </p>
      ) : (
        <p className="max-w-[40rem] text-ink-soft">
          {examples.length
            ? 'Edit the example and run it. Python runs in this browser tab, so nothing is installed and nothing is sent anywhere.'
            : 'This day has no example file. Use the editor to try out ideas from the lesson; Python runs in this browser tab.'}
        </p>
      )}

      {examples.length > 1 && (
        <label className="mt-5 flex flex-wrap items-center gap-2 text-sm font-semibold">
          Example file
          <select
            value={file}
            onChange={(e) => setFile(Number(e.target.value))}
            className="h-10 rounded-lg border border-ink/40 bg-raised px-2 font-mono text-sm font-normal"
          >
            {examples.map((ex, i) => (
              <option key={ex.name} value={i}>
                {ex.name}
              </option>
            ))}
          </select>
        </label>
      )}

      <label htmlFor="editor" className="sr-only">
        Python code
      </label>
      <textarea
        id="editor"
        value={code}
        onChange={(e) => setCode(e.target.value)}
        onKeyDown={onKeyDown}
        spellCheck={false}
        autoCapitalize="off"
        autoCorrect="off"
        rows={Math.min(24, Math.max(8, code.split('\n').length + 1))}
        className="mt-4 block w-full resize-y rounded-[10px] border border-ink/40 bg-raised p-4 font-mono text-sm leading-relaxed [tab-size:4]"
      />

      <div className="mt-4 flex flex-wrap items-center gap-3">
        {blocked.length > 0 ? (
          <button type="button" className="btn btn-solid" onClick={copy}>
            {copied ? 'Copied' : 'Copy code'}
          </button>
        ) : (
          <button type="button" className="btn btn-solid" onClick={run} disabled={busy}>
            <Play className="h-4 w-4" aria-hidden="true" />
            {status === 'loading' ? 'Starting Python…' : status === 'running' ? 'Running…' : 'Run code'}
          </button>
        )}
        {code !== starting && (
          <button type="button" className="btn btn-quiet" onClick={() => setCode(starting)}>
            <RotateCcw className="h-4 w-4" aria-hidden="true" />
            Reset code
          </button>
        )}
        {blocked.length === 0 && <span className="text-sm text-ink-soft">Ctrl or ⌘ + Enter also runs it. The first run downloads Python (about 10 MB).</span>}
      </div>
      {/\binput\s*\(/.test(code) && (
        <p className="mt-3 max-w-[40rem] text-[0.9375rem] text-ink-soft">
          This program asks for input. Each question opens a dialog; choose Cancel in the dialog to stop the program.
        </p>
      )}
      <div>
      </div>

      <h3 className="mt-8 text-sm font-bold">Output</h3>
      <div className="code-block mt-2" aria-live="polite">
        <pre className={`min-h-[4.5rem] whitespace-pre-wrap ${status === 'error' ? 'text-[#f7b3c8]' : ''}`}>
          {output || (busy ? '' : <span className="text-[#8fa89f]">Run the code to see what it prints.</span>)}
        </pre>
      </div>
    </div>
  )
}
