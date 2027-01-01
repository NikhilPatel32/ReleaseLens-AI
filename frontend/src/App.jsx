import { useState } from "react";
import ReactMarkdown from "react-markdown";

import {
  Layers3,
  Search,
  Settings2,
  Database,
  GitCompareArrows,
  ArrowUpRight,
  ArrowRight,
  BookOpen,
  FileText,
  Clock3,
  Cpu,
  ChevronDown,
  ShieldCheck,
  LoaderCircle,
  AlertCircle,
  Braces,
  Sparkles,
  CheckCircle2,
  PanelLeft,
} from "lucide-react";

import { askQuestion } from "./api";

import "./App.css";


const EXAMPLES = [
  {
    title: "Authentication evolution",
    query: "Compare authentication in v1.0 and v3.0.",
    icon: ShieldCheck,
    type: "Version comparison",
  },
  {
    title: "Current API rate limits",
    query: "What is the latest API rate limit?",
    icon: Braces,
    type: "Latest version",
  },
  {
    title: "Refund policy",
    query: "What is the refund window in v2.0?",
    icon: BookOpen,
    type: "Specific version",
  },
  {
    title: "Unsupported information",
    query: "Does the API support cryptocurrency payments?",
    icon: Search,
    type: "Abstention test",
  },
];


const EXPERIMENTS = [
  {
    id: "version-aware",
    label: "Version-aware hybrid",
    mode: "hybrid",
    versionAware: true,
  },
  {
    id: "dense",
    label: "Standard RAG",
    mode: "dense",
    versionAware: false,
  },
  {
    id: "hybrid",
    label: "Hybrid RAG",
    mode: "hybrid",
    versionAware: false,
  },
];


function formatLatency(ms) {
  if (ms == null) return "—";

  return ms >= 1000
    ? `${(ms / 1000).toFixed(2)}s`
    : `${Math.round(ms)}ms`;
}


function Metric({ icon: Icon, label, value }) {
  return (
    <div className="metric">
      <div className="metric-label">
        <Icon size={15} />
        {label}
      </div>

      <strong>{value ?? "—"}</strong>
    </div>
  );
}


function CitationCard({ citation, index }) {
  return (
    <div className="citation-card">
      <div className="citation-icon">
        <FileText size={17} />
      </div>

      <div className="citation-info">
        <span className="citation-name">
          {citation.source || citation.document_id || "Document"}
        </span>

        <span className="citation-id">
          {citation.document_id || "Supporting document"}
        </span>
      </div>

      <span className="version-badge">
        {citation.version || "—"}
      </span>

      <span className="citation-number">
        [{citation.source_id || `S${index + 1}`}]
      </span>
    </div>
  );
}


function RetrievedChunk({ chunk, index }) {
  return (
    <details className="chunk">
      <summary>
        <span className="chunk-number">
          {index + 1}
        </span>

        <div className="chunk-heading">
          <strong>
            {chunk.source || chunk.document_id}
          </strong>

          <small>
            {chunk.document_id}
          </small>
        </div>

        <span className="version-badge">
          {chunk.version}
        </span>

        <ChevronDown size={15} />
      </summary>

      <div className="chunk-content">
        {chunk.text}

        {typeof chunk.score === "number" && (
          <div className="chunk-score">
            Retrieval score: {chunk.score.toFixed(4)}
          </div>
        )}
      </div>
    </details>
  );
}


function getContamination(result) {
  const chunks = result.retrieved_chunks || [];
  const versions = new Set(result.target_versions || []);

  if (!chunks.length || !versions.size) {
    return null;
  }

  const wrong = chunks.filter(
    (chunk) => !versions.has(chunk.version)
  ).length;

  return (wrong / chunks.length) * 100;
}


function ResultPanel({ result }) {
  const citations = result.citations || [];
  const chunks = result.retrieved_chunks || [];
  const contamination = getContamination(result);

  return (
    <div className="result-layout">

      <div className="answer-column">

        <section className="panel answer-panel">

          <div className="panel-header">

            <div className="panel-title">
              <Sparkles size={19} />
              <h2>Generated answer</h2>
            </div>

            <span
              className={
                result.answerable
                  ? "status-badge success"
                  : "status-badge warning"
              }
            >
              {result.answerable
                ? "Answer generated"
                : "Not answered"}
            </span>
          </div>

          <div className="target-versions">
            Target versions

            {(result.target_versions || []).map((version) => (
              <span
                className="version-badge"
                key={version}
              >
                {version}
              </span>
            ))}
          </div>

          <div className="answer-content">
            <ReactMarkdown>
              {result.answer || "No answer was returned."}
            </ReactMarkdown>
          </div>

        </section>


        <section className="panel">

          <div className="panel-header">
            <div className="panel-title">
              <BookOpen size={19} />
              <h2>Supporting citations</h2>
            </div>

            <span className="count-badge">
              {citations.length}
            </span>
          </div>

          <div className="citations-list">

            {citations.length === 0 ? (
              <p className="muted empty-text">
                No supporting citations were returned.
              </p>
            ) : (
              citations.map((citation, index) => (
                <CitationCard
                  key={`${citation.source_id || "source"}-${index}`}
                  citation={citation}
                  index={index}
                />
              ))
            )}

          </div>
        </section>

      </div>


      <aside className="diagnostics-column">

        <section className="panel">

          <div className="panel-header">
            <div className="panel-title">
              <Cpu size={18} />
              <h2>Execution metrics</h2>
            </div>
          </div>

          <div className="metrics-grid">

            <Metric
              icon={Clock3}
              label="Total latency"
              value={formatLatency(result.total_ms)}
            />

            <Metric
              icon={Search}
              label="Retrieval"
              value={formatLatency(result.retrieval_ms)}
            />

            <Metric
              icon={Cpu}
              label="Generation"
              value={formatLatency(result.generation_ms)}
            />

            <Metric
              icon={Braces}
              label="Tokens"
              value={result.token_usage?.total_tokens}
            />

          </div>

          <div className="contamination">

            <div className="contamination-label">
              <span>Version contamination</span>

              <strong>
                {contamination === null
                  ? "—"
                  : `${contamination.toFixed(1)}%`}
              </strong>
            </div>

            <div className="progress-track">
              <div
                className={
                  contamination > 0
                    ? "progress-fill warning-fill"
                    : "progress-fill"
                }
                style={{
                  width: `${contamination ?? 0}%`,
                }}
              />
            </div>

            <p>
              Retrieved chunks outside the target versions.
            </p>

          </div>

        </section>


        <section className="panel">

          <div className="panel-header">
            <div className="panel-title">
              <Database size={18} />
              <h2>Retrieved context</h2>
            </div>

            <span className="count-badge">
              {chunks.length}
            </span>
          </div>

          <div className="chunk-list">

            {chunks.length === 0 && (
              <p className="muted empty-text">
                No chunks retrieved.
              </p>
            )}

            {chunks.map((chunk, index) => (
              <RetrievedChunk
                key={`${chunk.chunk_id || "chunk"}-${index}`}
                chunk={chunk}
                index={index}
              />
            ))}

          </div>

        </section>

      </aside>

    </div>
  );
}


function ComparisonTable({ results }) {
  return (
    <section className="panel comparison-panel">

      <div className="panel-header">
        <div className="panel-title">
          <GitCompareArrows size={19} />
          <h2>Retrieval comparison</h2>
        </div>
      </div>

      <div className="table-wrapper">
        <table>
          <thead>
            <tr>
              <th>Strategy</th>
              <th>Answer</th>
              <th>Latency</th>
              <th>Tokens</th>
              <th>Wrong version</th>
            </tr>
          </thead>

          <tbody>
            {results.map((item) => {

              if (item.error) {
                return (
                  <tr key={item.id}>
                    <td>{item.label}</td>
                    <td colSpan={4}>Request failed</td>
                  </tr>
                );
              }

              const result = item.data;
              const contamination = getContamination(result);

              return (
                <tr key={item.id}>
                  <td>
                    <strong>{item.label}</strong>
                  </td>

                  <td>
                    <span
                      className={
                        result.answerable
                          ? "status-badge success"
                          : "status-badge warning"
                      }
                    >
                      {result.answerable
                        ? "Generated"
                        : "Abstained"}
                    </span>
                  </td>

                  <td>
                    {formatLatency(result.total_ms)}
                  </td>

                  <td>
                    {result.token_usage?.total_tokens ?? "—"}
                  </td>

                  <td>
                    {contamination === null
                      ? "—"
                      : `${contamination.toFixed(1)}%`}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

    </section>
  );
}


export default function App() {

  const [query, setQuery] = useState("");

  const [mode, setMode] = useState("hybrid");
  const [version, setVersion] = useState("auto");
  const [versionAware, setVersionAware] = useState(true);
  const [topK, setTopK] = useState(4);

  const [compare, setCompare] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  const [loading, setLoading] = useState(false);
  const [progress, setProgress] = useState("");

  const [results, setResults] = useState([]);
  const [activeId, setActiveId] = useState("");
  const [submittedQuery, setSubmittedQuery] = useState("");


  const activeResult = results.find(
    (item) => item.id === activeId
  );


  async function handleSearch(event) {
    event.preventDefault();

    const question = query.trim();

    if (!question || loading) return;

    // Explicit versions in the user's query take precedence.
    const hasExplicitVersion = /\bv\d+(?:\.\d+)*\b/i.test(
      question
    );

    const effectiveQuery =
      version !== "auto" && !hasExplicitVersion
        ? `For ${version}, ${question}`
        : question;

    const experiments = compare
      ? EXPERIMENTS
      : [
          {
            id: "custom",
            label: versionAware
              ? `Version-aware ${mode}`
              : `${mode} retrieval`,
            mode,
            versionAware,
          },
        ];

    setSubmittedQuery(effectiveQuery);
    setResults([]);
    setActiveId(experiments[0].id);
    setLoading(true);

    try {

      // Sequential execution avoids sending all three requests at once.
      for (let i = 0; i < experiments.length; i++) {

        const experiment = experiments[i];

        setProgress(
          `Running ${experiment.label} (${i + 1}/${experiments.length})`
        );

        try {
          const data = await askQuestion({
            query: effectiveQuery,
            mode: experiment.mode,
            versionAware: experiment.versionAware,
            topK,
          });

          setResults((previous) => [
            ...previous,
            {
              ...experiment,
              data,
            },
          ]);

        } catch (error) {
          setResults((previous) => [
            ...previous,
            {
              ...experiment,
              error: error.message,
            },
          ]);
        }
      }

    } finally {
      setLoading(false);
      setProgress("");
    }
  }


  function resetWorkspace() {
    if (loading) return;

    setQuery("");
    setResults([]);
    setSubmittedQuery("");
    setActiveId("");
  }


  return (
    <div className="app-shell">

      <aside
        className={
          `sidebar ${sidebarOpen ? "sidebar-open" : ""}`
        }
      >

        <div className="brand">
          <div className="brand-icon">
            <Layers3 size={25} />
          </div>

          <div>
            <div className="brand-name">
              Release<span>Lens</span>
            </div>

            <div className="brand-subtitle">
              Documentation intelligence
            </div>
          </div>
        </div>


        <div className="sidebar-body">

          <p className="section-label">
            WORKSPACE
          </p>

          <button
            className="nav-item active"
            onClick={resetWorkspace}
            disabled={loading}
          >
            <Search size={18} />
            Explore documentation
          </button>


          <div className="sidebar-divider" />


          <div className="settings-heading">
            <Settings2 size={17} />
            Retrieval settings
          </div>


          <div className="field">
            <label htmlFor="strategy">
              Search strategy
            </label>

            <select
              id="strategy"
              value={mode}
              onChange={(event) =>
                setMode(event.target.value)
              }
              disabled={compare || loading}
            >
              <option value="hybrid">
                Hybrid search
              </option>

              <option value="dense">
                Semantic search
              </option>

              <option value="bm25">
                Keyword search (BM25)
              </option>
            </select>
          </div>


          <div className="field">
            <label htmlFor="version">
              Version scope
            </label>

            <select
              id="version"
              value={version}
              onChange={(event) =>
                setVersion(event.target.value)
              }
              disabled={loading}
            >
              <option value="auto">
                Auto-detect
              </option>

              <option value="v1.0">v1.0</option>
              <option value="v2.0">v2.0</option>
              <option value="v3.0">v3.0</option>
            </select>
          </div>


          <div className="field">
            <div className="range-heading">
              <label htmlFor="top-k">
                Retrieved chunks
              </label>

              <span>{topK}</span>
            </div>

            <input
              id="top-k"
              type="range"
              min={2}
              max={10}
              value={topK}
              disabled={loading}
              onChange={(event) =>
                setTopK(Number(event.target.value))
              }
            />
          </div>


          <div className="setting-toggle">

            <div>
              <strong>Version-aware</strong>
              <small>Filter outdated context</small>
            </div>

            <button
              type="button"
              role="switch"
              aria-label="Version-aware retrieval"
              aria-checked={versionAware}
              disabled={compare || loading}
              className={
                `switch ${versionAware ? "switch-on" : ""}`
              }
              onClick={() =>
                setVersionAware(!versionAware)
              }
            >
              <span />
            </button>

          </div>


          <div className="sidebar-divider" />


          <button
            className={
              `compare-button ${compare ? "selected" : ""}`
            }
            disabled={loading}
            onClick={() => setCompare(!compare)}
            aria-pressed={compare}
          >
            <GitCompareArrows size={18} />

            <div>
              <strong>Compare strategies</strong>
              <small>Run all three RAG pipelines</small>
            </div>

            {compare && <CheckCircle2 size={17} />}
          </button>


          <p className="section-label knowledge-label">
            KNOWLEDGE BASE
          </p>

          <div className="knowledge-card">

            <div className="knowledge-icon">
              <Database size={19} />
            </div>

            <strong>Payment API</strong>
            <small>Versioned technical documentation</small>

            <div className="knowledge-versions">
              <span>v1.0</span>
              <span>v2.0</span>
              <span>v3.0</span>
            </div>

            <div className="knowledge-footer">
              Synthetic demo dataset
            </div>

          </div>

        </div>


        <div className="sidebar-footer">
          <div className="stack-dot" />

          <span>
            Pinecone · FastAPI · Groq
          </span>
        </div>

      </aside>


      <main className="main-content">

        <header className="topbar">

          <div className="breadcrumb">

            <button
              className="mobile-menu"
              aria-label="Toggle settings"
              onClick={() => setSidebarOpen(!sidebarOpen)}
            >
              <PanelLeft size={21} />
            </button>

            <span>Workspace</span>

            <span className="breadcrumb-divider">/</span>

            <strong>Documentation explorer</strong>
          </div>

          <span className="topbar-badge">
            <Layers3 size={15} />
            Version-aware RAG
          </span>

        </header>


        <div className="workspace">

          <section className="hero">

            <div className="hero-label">
              <Sparkles size={15} />
              DOCUMENTATION INTELLIGENCE
            </div>

            <h1>
              Search documentation.
              <br />
              <span>Find the right version.</span>
            </h1>

            <p>
              Explore API releases, compare technical changes,
              and get answers grounded in version-specific
              documentation.
            </p>

          </section>


          <form
            className="search-box"
            onSubmit={handleSearch}
          >

            <textarea
              aria-label="Documentation question"
              value={query}
              maxLength={2000}
              onChange={(event) =>
                setQuery(event.target.value)
              }
              placeholder="Ask a question about the Payment API..."
              disabled={loading}
              onKeyDown={(event) => {
                if (
                  event.key === "Enter" &&
                  !event.shiftKey
                ) {
                  event.preventDefault();
                  handleSearch(event);
                }
              }}
            />

            <div className="search-footer">

              <div className="search-tags">

                <span className="tag">
                  <Database size={13} />
                  Payment API
                </span>

                <span className="tag">
                  {compare
                    ? "Comparison mode"
                    : `${mode} search`}
                </span>

                {!compare && versionAware && (
                  <span className="tag green-tag">
                    <ShieldCheck size={13} />
                    Version aware
                  </span>
                )}

              </div>

              <button
                className="search-button"
                disabled={!query.trim() || loading}
                type="submit"
              >

                {loading ? (
                  <LoaderCircle
                    size={18}
                    className="spinner"
                  />
                ) : (
                  <ArrowUpRight size={18} />
                )}

                {loading
                  ? "Searching"
                  : compare
                    ? "Compare"
                    : "Search"}

              </button>
            </div>

          </form>


          {loading && (
            <div className="loading-banner" role="status">
              <LoaderCircle
                size={18}
                className="spinner"
              />

              {progress}
            </div>
          )}


          {!submittedQuery && !loading && (

            <section className="suggestions">

              <div className="section-heading">
                <h2>Explore the knowledge base</h2>
                <span>Try an example</span>
              </div>

              <div className="example-grid">

                {EXAMPLES.map((example) => {
                  const Icon = example.icon;

                  return (
                    <button
                      key={example.title}
                      className="example-card"
                      onClick={() => setQuery(example.query)}
                    >

                      <div className="example-top">

                        <div className="example-icon">
                          <Icon size={20} />
                        </div>

                        <ArrowRight
                          size={17}
                          className="example-arrow"
                        />
                      </div>

                      <h3>{example.title}</h3>

                      <p>{example.query}</p>

                      <span className="example-type">
                        {example.type}
                      </span>

                    </button>
                  );
                })}

              </div>


              <div className="pipeline-panel">

                <div className="section-heading">
                  <h2>Retrieval architecture</h2>
                </div>

                <div className="pipeline">

                  <span>Query</span>
                  <ArrowRight size={15} />

                  <span>Version resolution</span>
                  <ArrowRight size={15} />

                  <span>Dense + BM25</span>
                  <ArrowRight size={15} />

                  <span>Rank fusion</span>
                  <ArrowRight size={15} />

                  <span>Grounded generation</span>

                </div>

              </div>

            </section>
          )}


          {submittedQuery && (

            <section className="results-section">

              <div className="section-heading">
                <h2>Search results</h2>

                <button
                  className="text-button"
                  disabled={loading}
                  onClick={resetWorkspace}
                >
                  New search
                </button>
              </div>

              <p className="submitted-question">
                {submittedQuery}
              </p>


              {results.length > 1 && (
                <>
                  <ComparisonTable results={results} />

                  <div className="result-tabs">

                    {results.map((item) => (
                      <button
                        key={item.id}
                        className={
                          activeId === item.id
                            ? "result-tab active-tab"
                            : "result-tab"
                        }
                        onClick={() => setActiveId(item.id)}
                      >
                        {item.label}
                      </button>
                    ))}

                  </div>
                </>
              )}


              {activeResult?.error && (
                <div className="error-banner" role="alert">
                  <AlertCircle size={20} />
                  {activeResult.error}
                </div>
              )}


              {activeResult?.data && (
                <ResultPanel result={activeResult.data} />
              )}

            </section>
          )}


          <footer className="workspace-footer">
            <Layers3 size={15} />
            ReleaseLens AI · Version-aware hybrid retrieval
          </footer>

        </div>

      </main>

    </div>
  );
}