import { useState } from 'react'
import { api } from './api.js'

export default function Admin({ user, onUser, onData }) {
  const [message, setMessage] = useState(null) // { good, text }
  const [working, setWorking] = useState(false)

  async function attempt(action) {
    setWorking(true)
    setMessage(null)
    try {
      await action()
    } catch (e) {
      if (e.status === 401) onUser(null)
      setMessage({ good: false, text: e.message })
    } finally {
      setWorking(false)
    }
  }

  function upload(event) {
    event.preventDefault()
    const form = event.target
    attempt(async () => {
      const r = await api('survey', new FormData(form))
      await onData()
      form.reset()
      const outside = r.points_outside_town
      setMessage({
        good: true,
        text: `Done. ${r.existing_points} existing points and ${r.candidate_sites} possible sites are in use.` +
          (outside ? ` ${outside} of them lie outside the town boundary; please check those.` : ''),
      })
    })
  }

  const note = message && (
    <p className={message.good ? 'good' : 'error'} role={message.good ? 'status' : 'alert'}>{message.text}</p>
  )

  return (
    <section className="panel admin">
      <header>
        <h2>Update survey data</h2>
        <span>
          Logged in as {user}{' '}
          <button className="link" onClick={() => attempt(async () => { await api('logout', {}); onUser(null) })}>Log out</button>
        </span>
      </header>
      <p>
        Upload one or both CSV files. Each needs the columns <code>point_id,lat,lon</code>, and can have a <code>name</code> column for the place.
        A new file replaces the old one, and earlier runs are no longer listed because they used the old data.
      </p>
      <form onSubmit={upload}>
        <label>Existing collection points<input name="existing" type="file" accept=".csv" /></label>
        <label>Candidate sites<input name="candidates" type="file" accept=".csv" /></label>
        <button className="primary" disabled={working}>{working ? 'Working… this can take a minute' : 'Upload and rebuild'}</button>
      </form>
      {note}
    </section>
  )
}
