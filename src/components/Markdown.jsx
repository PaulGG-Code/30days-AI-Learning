import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import rehypeHighlight from 'rehype-highlight'
import CodeBlock from './CodeBlock'

export const slugify = (text) =>
  text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')

const textOf = (node) =>
  typeof node === 'string' || typeof node === 'number'
    ? String(node)
    : Array.isArray(node)
      ? node.map(textOf).join('')
      : node?.props?.children
        ? textOf(node.props.children)
        : ''

// The lesson files carry a few artefacts from how they were written:
// paragraphs split mid-sentence by blank lines, and \' inside code samples.
export function cleanLesson(md) {
  return md
    .split(/(^```[\s\S]*?^```[^\n]*$)/m)
    .map((part, i) =>
      i % 2 === 1
        ? part.replace(/\\'/g, "'")
        : part.replace(/([a-z,]) *\n{3,}(?=[a-z])/g, '$1 '),
    )
    .join('')
}

// Level-two headings, for the "In this lesson" list.
export function headingsOf(md) {
  const out = []
  let inCode = false
  for (const line of md.split('\n')) {
    if (line.startsWith('```')) inCode = !inCode
    else if (!inCode && line.startsWith('## ')) {
      const title = line.slice(3).replace(/[*_`]/g, '').trim()
      out.push({ title, id: slugify(title) })
    }
  }
  return out
}

const components = {
  // The page header already shows the lesson title.
  h1: () => null,
  h2: ({ children }) => <h2 id={slugify(textOf(children))}>{children}</h2>,
  pre: ({ children }) => <CodeBlock>{children}</CodeBlock>,
  table: ({ children }) => (
    <div className="table-scroll" tabIndex={0}>
      <table>{children}</table>
    </div>
  ),
  a: ({ href, children }) => (
    <a href={href} target={/^https?:/.test(href || '') ? '_blank' : undefined} rel="noreferrer">
      {children}
    </a>
  ),
}

export default function Markdown({ children }) {
  return (
    <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[rehypeHighlight]} components={components}>
      {children}
    </ReactMarkdown>
  )
}
