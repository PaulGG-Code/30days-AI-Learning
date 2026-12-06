import { useRef, useState } from 'react'

export default function CodeBlock({ children }) {
  const ref = useRef(null)
  const [copied, setCopied] = useState(false)
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(ref.current.innerText)
      setCopied(true)
      setTimeout(() => setCopied(false), 1600)
    } catch {
      // Clipboard blocked: the code is still selectable by hand.
    }
  }
  return (
    <div className="code-block">
      <pre ref={ref} tabIndex={0}>
        {children}
      </pre>
      <button type="button" className="code-copy" onClick={copy}>
        {copied ? 'Copied' : 'Copy'}
      </button>
    </div>
  )
}
