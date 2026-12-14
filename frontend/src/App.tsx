import { FormEvent, ReactNode, useEffect, useRef, useState } from 'react';

type Citation = { source: string; page: number; chunk_id: string; snippet: string };
type Message = { role: 'user' | 'assistant'; text: string; citations?: Citation[]; confidence?: number };

function renderInline(text: string) {
  return text.split(/(\*\*[^*]+\*\*)/g).map((part, index) =>
    part.startsWith('**') && part.endsWith('**')
      ? <strong key={index}>{part.slice(2, -2)}</strong>
      : part,
  );
}

function renderAnswer(text: string) {
  const normalized = text
    .trim()
    .replace(/^['"]{2,}\s*/, '')
    .replace(/\s*['"]{2,}$/, '')
    .replace(/\\([*`])/g, '$1')
    .replace(/\\+(?=\s*[*-]\s)/g, '\n')
    .replace(/\\+\s*$/gm, '');
  const blocks: ReactNode[] = [];
  let bullets: string[] = [];
  const flushBullets = () => {
    if (!bullets.length) return;
    blocks.push(<ul key={`list-${blocks.length}`}>{bullets.map((item, index) => <li key={index}>{renderInline(item)}</li>)}</ul>);
    bullets = [];
  };

  for (const rawLine of normalized.split(/\r?\n/)) {
    const line = rawLine.trim();
    const bullet = line.match(/^[-*]\s+(.+)$/);
    if (bullet) {
      bullets.push(bullet[1]);
    } else if (line) {
      flushBullets();
      blocks.push(<p key={`paragraph-${blocks.length}`}>{renderInline(line)}</p>);
    }
  }
  flushBullets();
  return <div className="answer-text">{blocks}</div>;
}

export default function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState('');
  const [documents, setDocuments] = useState<{ source: string; chunk_count: number }[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [uploading, setUploading] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  async function refreshDocuments() {
    try { const response = await fetch('/api/documents'); if (response.ok) setDocuments(await response.json()); } catch { /* API may not be running yet. */ }
  }
  useEffect(() => { void refreshDocuments(); }, []);

  async function ask(e: { preventDefault: () => void }) {
    e.preventDefault();
    const value = question.trim();
    if (!value || busy) return;
    setQuestion(''); setError(''); setMessages((items) => [...items, { role: 'user', text: value }]); setBusy(true);
    try {
      const response = await fetch('/api/ask', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: value }) });
      const data = await response.json();
      if (!response.ok) throw new Error(data.message || data.detail?.message || 'Request failed.');
      setMessages((items) => [...items, { role: 'assistant', text: data.answer, citations: data.citations, confidence: data.confidence }]);
    } catch (err) { setError(err instanceof Error ? err.message : 'Could not reach Docmind.'); }
    finally { setBusy(false); }
  }

  async function upload(file?: File) {
    if (!file) return;
    setError(''); setUploading(true);
    try {
      const form = new FormData(); form.append('file', file);
      const response = await fetch('/api/upload', { method: 'POST', body: form });
      const data = await response.json();
      if (!response.ok) throw new Error(data.message || data.detail?.message || 'Upload failed.');
      await refreshDocuments();
    } catch (err) { setError(err instanceof Error ? err.message : 'Upload failed.'); }
    finally { setUploading(false); if (fileInput.current) fileInput.current.value = ''; }
  }

  return <main className="shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark">d.</div><div><strong>docmind</strong><span>DOCUMENT INTELLIGENCE</span></div></div>
      <div className="workspace-label">WORKSPACE <span className="status-dot"/> LIVE</div>
      <section className="library"><div className="section-heading"><span>YOUR LIBRARY</span><span className="count">{documents.length.toString().padStart(2, '0')}</span></div>
        {documents.length ? documents.map((doc) => <div className="doc-row" key={doc.source}><span className="file-icon">▤</span><div className="doc-name">{doc.source}<small>{doc.chunk_count} indexed chunks</small></div><span className="ready">●</span></div>) : <p className="empty-library">Your documents will appear here.</p>}
      </section>
      <div className="sidebar-bottom"><div className="privacy"><span>⌑</span><div><b>Private by design</b><small>Only your documents ground answers.</small></div></div><button className="profile"><span className="avatar">DM</span><span><b>Docmind workspace</b><small>Personal workspace</small></span><span className="dots">···</span></button></div>
    </aside>
    <section className="main-panel">
      <header className="topbar"><div className="crumb">Workspace <span>/</span> <b>Ask your documents</b></div><div className="top-actions"><span className="secure">◈ &nbsp; PRIVATE SESSION</span><button className="icon-button" aria-label="Settings">⚙</button></div></header>
      <div className="content">
        <div className="eyebrow"><span className="spark">✳</span> YOUR KNOWLEDGE, CONNECTED</div>
        <h1>Ask anything.<br/><em>Know the source.</em></h1>
        <p className="intro">A clear answer, grounded in your documents and linked back to the page it came from.</p>
        {!messages.length && (documents.length ? <div className="suggestions"><div className="suggestion-label">A FEW PLACES TO START</div><div className="suggestion-grid">{['What does this document say about…', 'Summarize the key points', 'What requirements should I know?'].map((x) => <button key={x} onClick={() => setQuestion(x)}>{x}<span>↗</span></button>)}</div></div> : <div className="suggestions"><div className="suggestion-label">START WITH YOUR DOCUMENTS</div><p className="empty-library">Upload a PDF, TXT, or Markdown file to build your library and start asking questions.</p></div>)}
        <div className="conversation">
          {messages.map((message, index) => <article className={`message ${message.role}`} key={index}>
            <div className="message-avatar">{message.role === 'user' ? 'Y' : 'd.'}</div>
            <div className="message-body">
              <div className="message-label">{message.role === 'user' ? 'YOU' : 'DOCMIND'}</div>
              {message.role === 'assistant' ? renderAnswer(message.text) : <p>{message.text}</p>}
            </div>
          </article>)}
          {busy && <div className="thinking"><span className="pulse"/> Reading across your documents…</div>}
        </div>
        {error && <div className="error">{error}</div>}
        <form className="ask-box" onSubmit={ask}><textarea value={question} onChange={(e) => setQuestion(e.target.value)} placeholder={documents.length ? "Ask a question about your documents…" : "Upload a document to start asking…"} maxLength={500} rows={2} disabled={!documents.length} onKeyDown={(e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); void ask(e); } }} /><div className="ask-bottom"><div className="ask-hint"><span>↳</span> Answers are grounded in your library</div><div className="ask-controls"><span>{question.length}/500</span><button type="submit" disabled={!documents.length || busy || !question.trim()} aria-label="Send question">↑</button></div></div></form>
        <div className="bottom-note"><span>✳</span> Docmind cites the exact passages behind every answer.</div>
      </div>
      <div className="upload-fab"><input ref={fileInput} type="file" accept=".pdf,.txt,.md" hidden onChange={(e) => void upload(e.target.files?.[0])}/><button onClick={() => fileInput.current?.click()} disabled={uploading}><span>＋</span> {uploading ? 'Indexing…' : 'Add a document'}</button><small>PDF, TXT or MD · up to 4 MB</small></div>
    </section>
  </main>;
}
