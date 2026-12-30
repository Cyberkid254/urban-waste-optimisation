import { useEffect, useState } from 'react'
import { api } from './api.js'
import Admin from './Admin.jsx'
import Login from './Login.jsx'
import MapView from './MapView.jsx'

const METHODS = {
  local_search: 'Local search (default)',
  greedy: 'Greedy (fastest)',
  kmeans: 'K-means (baseline)',
  exact: 'Exact (best, slower)',
}
const NAMES = { local_search: 'Local search', greedy: 'Greedy', kmeans: 'K-means', exact: 'Exact' }
const GOALS = { distance: 'Shortest average walk', coverage: 'Most people within the limit' }
const MODELS = { network: 'Along streets', straight: 'Straight line' }
const metres = (v) => `${Math.round(v).toLocaleString()} m`
const seconds = (v) => (v < 0.1 ? '< 0.1 s' : `${v.toFixed(1)} s`)
const busy = (s) => s.status === 'created' || s.status === 'running'

function Choice({ label, options, value, onChange, ...rest }) {
  return (
    <label>
      {label}
      <select value={value} onChange={(e) => onChange(e.target.value)} {...rest}>
        {Object.entries(options).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
      </select>
    </label>
  )
}

function Results({ scenario, existing }) {
  if (!scenario) return <p className="hint">Press “Run placement” to see where points should go.</p>
  if (busy(scenario)) return <p role="status">Working… The exact method can take a minute or more.</p>
  if (scenario.status === 'failed') return <p className="error" role="alert">The run failed: {scenario.error}</p>

  const r = scenario.result
  const { p, threshold_m: limit } = scenario.settings
  const rows = [
    ['Average walk', metres, 'avg_dist'],
    ['Longest walk', metres, 'max_dist'],
    [`People within ${limit} m`, (v) => `${v.toFixed(1)}%`, 'coverage_pct'],
    ['Underserved areas', (v) => v, 'underserved'],
  ]
  return (
    <>
      <table>
        <thead><tr><th>{NAMES[scenario.settings.method]}, {p} points</th><th>Now</th><th>Proposed</th></tr></thead>
        <tbody>
          {rows.map(([name, show, key]) => (
            <tr key={key}>
              <th>{name}</th>
              <td>{existing ? show(existing[key]) : '–'}</td>
              <td><strong>{show(r[key])}</strong></td>
            </tr>
          ))}
        </tbody>
      </table>
      {existing && existing.sites.length !== p && (
        <p className="hint">Now has {existing.sites.length} points and this plan has {p}, so part of the difference comes from the number of points.</p>
      )}
      {r.proven_best === true && <p>No other choice of sites does better on this goal{scenario.settings.distance_model === 'straight' && ' when measured in a straight line'}.</p>}
      {r.proven_best === false && (
        <p>Stopped at the time limit.{r.at_most_above_best_pct != null && ` This plan is at most ${r.at_most_above_best_pct.toFixed(1)}% from the best possible.`}</p>
      )}
      <p className="hint">Calculated in {seconds(r.runtime_s)}.</p>
      <p className="links">
        <a href={`/api/scenarios/${scenario.id}/sites.csv`} download>Download sites (CSV)</a>
        <a href={`/api/scenarios/${scenario.id}/map.png`} download>Download map (PNG)</a>
      </p>
    </>
  )
}

function Comparison({ scenarios, selected, onSelect, onDelete }) {
  return (
    <section className="panel comparison">
      <header>
        <h2>Compare runs</h2>
        {scenarios.some((s) => s.result) && <a href="/api/comparison.csv" download>Download table (CSV)</a>}
      </header>
      {scenarios.length === 0 ? <p className="hint">Your runs will be listed here.</p> : (
        <div className="scroll">
          <table>
            <thead>
              <tr>
                <th>Method</th><th>Goal</th><th>Distance used</th><th>Points</th><th>Walking limit</th>
                <th>Average walk</th><th>Longest walk</th><th>Within limit</th><th>Underserved</th><th>Time</th>{onDelete && <th></th>}
              </tr>
            </thead>
            <tbody>
              {scenarios.map((s) => (
                <tr key={s.id} className={s.id === selected ? 'selected' : ''}>
                  <th><button className="link" aria-pressed={s.id === selected} onClick={() => onSelect(s.id)}>{NAMES[s.settings.method]}</button></th>
                  <td>{s.settings.method === 'kmeans' ? '–' : GOALS[s.settings.objective]}</td>
                  <td>{MODELS[s.settings.distance_model]}</td>
                  <td>{s.settings.p}</td>
                  <td>{s.settings.threshold_m} m</td>
                  {s.result ? (
                    <>
                      <td>{metres(s.result.avg_dist)}</td>
                      <td>{metres(s.result.max_dist)}</td>
                      <td>{s.result.coverage_pct.toFixed(1)}%</td>
                      <td>{s.result.underserved}</td>
                      <td>{seconds(s.result.runtime_s)}</td>
                    </>
                  ) : <td colSpan="5">{busy(s) ? 'Working…' : 'Failed'}</td>}
                  {onDelete && <td><button className="link" aria-label={`Delete run ${s.id}`} onClick={() => onDelete(s.id)}>Delete</button></td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  )
}

export default function App() {
  const [area, setArea] = useState(null)
  const [background, setBackground] = useState(null)
  const [user, setUser] = useState(null)
  const [adminOpen, setAdminOpen] = useState(false)
  const [form, setForm] = useState(null)
  const [scenarios, setScenarios] = useState([])
  const [selected, setSelected] = useState(null)
  const [existing, setExisting] = useState(null)
  const [error, setError] = useState('')

  // Used at the start, and again after an administrator uploads new data.
  function load() {
    return Promise.all([api('area'), api('scenarios'), api('background'), api('me')])
      .then(([a, s, b, me]) => {
        setArea(a)
        setBackground(b)
        setUser(me.username)
        setScenarios(s)
        setSelected(null)
        setForm({ p: a.default_p, threshold_m: 500, method: 'local_search', objective: 'distance', distance_model: 'network' })
      })
      .catch((e) => setError(e.message))
  }
  useEffect(() => { load() }, [])

  const waiting = scenarios.some(busy)
  useEffect(() => {
    if (!waiting) return
    const timer = setInterval(() => {
      api('scenarios').then((s) => { setScenarios(s); setError('') }).catch((e) => setError(e.message))
    }, 700)
    return () => clearInterval(timer)
  }, [waiting])

  const current = scenarios.find((s) => s.id === selected)
  const limit = current?.settings.threshold_m ?? 500
  useEffect(() => {
    let stale = false
    api(`existing?threshold_m=${limit}`).then((e) => !stale && setExisting(e)).catch((e) => setError(e.message))
    return () => { stale = true }
  }, [limit, area?.id])

  if (!area || !form) return <main className="loading">{error ? <p className="error" role="alert">{error}</p> : <p>Loading…</p>}</main>

  const set = (key) => (value) => setForm({ ...form, [key]: value })

  async function run(methods) {
    setError('')
    try {
      const made = []
      for (const method of methods) {
        made.unshift(await api('scenarios', { ...form, p: Number(form.p), threshold_m: Number(form.threshold_m), method }))
      }
      setScenarios((old) => [...made, ...old])
      setSelected(made.at(-1).id)
    } catch (e) {
      setError(e.message)
    }
  }

  async function remove(id) {
    if (!window.confirm('Delete this run?')) return
    try {
      await api(`scenarios/${id}`, null, 'DELETE')
      setScenarios((old) => old.filter((s) => s.id !== id))
    } catch (e) {
      if (e.status === 401) setUser(null)
      setError(e.message)
    }
  }

  return (
    <>
      <header className="top"><h1>Waste Collection Point Placement Tool</h1><span>{area.name} <button className="link light" aria-expanded={adminOpen} onClick={() => setAdminOpen(!adminOpen)}>Admin</button></span></header>
      {area.placeholder && (
        <p className="warning"><strong>Test data.</strong> Some or all of the collection points and candidate sites are made-up placeholders. Do not use these results.</p>
      )}
      <main className="layout">
        {adminOpen && !user && <Login onUser={setUser} onClose={() => setAdminOpen(false)} />}
        {adminOpen && user && <Admin user={user} onUser={(u) => { setUser(u); setAdminOpen(false) }} onData={load} />}
        <form className="panel" onSubmit={(e) => { e.preventDefault(); run([form.method]) }}>
          <h2>Settings</h2>
          <label>
            Number of points
            <input type="number" min="1" max={area.max_p} step="1" required value={form.p} onChange={(e) => set('p')(e.target.value)} />
          </label>
          <label>
            Walking limit (metres)
            <input type="number" min="50" max="5000" step="50" required value={form.threshold_m} onChange={(e) => set('threshold_m')(e.target.value)} />
          </label>
          <Choice label="Method" options={METHODS} value={form.method} onChange={set('method')} />
          <Choice label="Goal" options={GOALS} value={form.objective} onChange={set('objective')} disabled={form.method === 'kmeans'} />
          <Choice label="Plan using distance" options={MODELS} value={form.distance_model} onChange={set('distance_model')} />
          <button className="primary" disabled={waiting}>{waiting ? 'Working…' : 'Run placement'}</button>
          <button type="button" disabled={waiting} onClick={(e) => e.target.form.reportValidity() && run(['local_search', 'greedy', 'kmeans', 'exact'])}>Run all methods</button>
          {error && <p className="error" role="alert">{error}</p>}
          <p className="hint">Results are always measured along streets.</p>
        </form>
        <MapView key={area.id} area={area} background={background} result={current?.result} threshold={limit} />
        <section className="panel"><h2>Results</h2><Results scenario={current} existing={existing} /></section>
        <Comparison scenarios={scenarios} selected={selected} onSelect={setSelected} onDelete={user && remove} />
      </main>
    </>
  )
}
