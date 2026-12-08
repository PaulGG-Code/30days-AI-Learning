import { useEffect, useRef, useState } from 'react'
import { Play, RotateCcw } from 'lucide-react'

const PYODIDE = 'https://cdn.jsdelivr.net/pyodide/v0.25.1/full/'
// Libraries with no browser build: code that imports them has to run elsewhere.
const NOT_IN_BROWSER = [
  'tensorflow', 'keras', 'torch', 'torchvision', 'transformers', 'datasets', 'evaluate', 'openai',
  'peft', 'accelerate', 'bitsandbytes', 'tiktoken', 'tokenizers', 'sentence_transformers', 'diffusers', 'anthropic',
  'xgboost', 'lightgbm', 'gymnasium', 'gym',
  // these need downloads or network access the browser sandbox doesn't give Python
  'nltk', 'gensim', 'wordcloud', 'requests',
  'fastapi', 'flask', 'uvicorn',
]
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

// Charts: draw off-screen, and turn every plt.show() into "hand the figure to
// the page", so plots appear under the output in the order they were shown.
// Libraries stay loaded between runs, so display settings one file changed would
// leak into the next file run on the same page. Put them back first.
const RESET_SHIM = `
import sys
if "numpy" in sys.modules:
    sys.modules["numpy"].set_printoptions(
        edgeitems=3, infstr="inf", linewidth=75, nanstr="nan", precision=8,
        suppress=False, threshold=1000, formatter=None, sign="-", floatmode="maxprec",
    )
if "pandas" in sys.modules:
    sys.modules["pandas"].reset_option("^display")
`

const PLOT_SHIM = `
import os
os.environ["MPLBACKEND"] = "Agg"
import base64, io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as _plt

_course_figs = []

def _course_show(*args, **kwargs):
    for num in _plt.get_fignums():
        buf = io.BytesIO()
        _plt.figure(num).savefig(buf, format="png", dpi=110, bbox_inches="tight")
        _course_figs.append(base64.b64encode(buf.getvalue()).decode())
    _plt.close("all")

_plt.show = _course_show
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

export const cannotRunInBrowser = (code) => blockedImports(code).length > 0

export default function CodeRunner({ files, initialFile }) {
  const firstRunnable = Math.max(0, files.findIndex((f) => !cannotRunInBrowser(f.content)))
  const wanted = files.findIndex((f) => f.name === initialFile)
  const [file, setFile] = useState(wanted >= 0 ? wanted : firstRunnable)
  const starting = files[file]?.content ?? SCRATCH
  const [code, setCode] = useState(starting)
  const [status, setStatus] = useState('idle') // idle | loading | running | done | error
  const [output, setOutput] = useState('')
  const [figures, setFigures] = useState([])
  const [copied, setCopied] = useState(false)
  const runId = useRef(0)

  useEffect(() => {
    if (wanted >= 0) setFile(wanted)
  }, [wanted])

  useEffect(() => {
    runId.current++ // abandon any run still in flight
    setCode(starting)
    setStatus('idle')
    setOutput('')
    setFigures([])
  }, [starting])

  const blocked = blockedImports(code)
  const needsServer = blocked.some((lib) => SERVERS.includes(lib))
  const busy = status === 'loading' || status === 'running'
  const examples = files.filter((f) => f.kind === 'example')
  const exercises = files.filter((f) => f.kind === 'exercise')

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
    setFigures([])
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
    const plots = /\bmatplotlib\b/.test(code)
    const collectFigures = () => {
      if (!plots) return []
      try {
        py.runPython('_course_show()')
        const figs = py.globals.get('_course_figs')
        const list = figs.toJs()
        figs.destroy()
        return list
      } catch {
        return []
      }
    }
    // Each run gets a clean namespace, so one run can't lean on leftovers from the last.
    const scope = py.toPy({ __name__: '__main__' })
    try {
      await py.loadPackagesFromImports(code)
      if (id !== runId.current) return
      setStatus('running')
      await py.runPythonAsync(INPUT_SHIM)
      await py.runPythonAsync(RESET_SHIM)
      if (plots) await py.runPythonAsync(PLOT_SHIM)
      await py.runPythonAsync(code, { globals: scope })
      if (id !== runId.current) return
      const figs = collectFigures()
      setStatus('done')
      setFigures(figs)
      setOutput(out.trimEnd() || (figs.length ? '' : 'The code ran and printed nothing.'))
    } catch (err) {
      if (id !== runId.current) return
      setFigures(collectFigures())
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
    } finally {
      scope.destroy()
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
          {files.length
            ? 'Edit the code and run it. Python runs in this browser tab, so nothing is installed and nothing is sent anywhere.'
            : 'Use the editor to try out ideas from the lesson. Python runs in this browser tab.'}
        </p>
      )}

      {files.length > 1 && (
        <label className="mt-5 flex flex-wrap items-center gap-2 text-sm font-semibold">
          File
          <select
            value={file}
            onChange={(e) => setFile(Number(e.target.value))}
            className="h-10 max-w-full rounded-lg border border-ink/40 bg-raised px-2 font-mono text-sm font-normal"
          >
            {[
              ['Examples', examples],
              ['Exercises', exercises],
            ].map(
              ([label, group]) =>
                group.length > 0 && (
                  <optgroup key={label} label={label}>
                    {group.map((f) => (
                      <option key={f.name} value={files.indexOf(f)}>
                        {f.name}
                        {cannotRunInBrowser(f.content) ? ' (copy only)' : ''}
                      </option>
                    ))}
                  </optgroup>
                ),
            )}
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
      {figures.map((png, i) => (
        <img
          key={i}
          src={`data:image/png;base64,${png}`}
          alt={`Chart ${i + 1} drawn by the code`}
          className="mt-4 max-w-full rounded-[10px] border border-line bg-white"
        />
      ))}
    </div>
  )
}
