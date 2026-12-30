import { useEffect, useRef, useState } from 'react'
import { api } from './api.js'

export default function Login({ onUser, onClose }) {
  const dialog = useRef(null)
  const [error, setError] = useState('')
  const [working, setWorking] = useState(false)
  const [visible, setVisible] = useState(false)

  useEffect(() => {
    const box = dialog.current
    box.showModal()
    box.querySelector('[name=username]').focus()
    return () => box.close()
  }, [])

  async function submit(event) {
    event.preventDefault()
    const form = event.target
    setWorking(true)
    setError('')
    try {
      const { username } = await api('login', Object.fromEntries(new FormData(form)))
      onUser(username)
    } catch (e) {
      setError(e.message)
      setWorking(false)
      form.elements.password.select()
    }
  }

  return (
    <dialog
      ref={dialog}
      className="login"
      aria-labelledby="login-title"
      onCancel={(e) => { e.preventDefault(); onClose() }}
      onMouseDown={(e) => e.target === dialog.current && onClose()}
    >
      <form onSubmit={submit}>
        <button type="button" className="close" aria-label="Close" onClick={onClose}>×</button>
        <svg className="badge" viewBox="0 0 24 24" aria-hidden="true">
          <rect x="5" y="11" width="14" height="9" rx="2" />
          <path d="M8 11V8a4 4 0 0 1 8 0v3" />
        </svg>
        <h2 id="login-title">Administrator login</h2>
        <p className="hint">Log in to upload survey data or delete runs.</p>
        <label>
          Username
          <input name="username" autoComplete="username" autoCapitalize="none" spellCheck="false" required />
        </label>
        <label htmlFor="login-password">Password</label>
        <div className="password">
          <input id="login-password" name="password" type={visible ? 'text' : 'password'} autoComplete="current-password" required />
          <button type="button" aria-label={visible ? 'Hide password' : 'Show password'} onClick={() => setVisible(!visible)}>
            {visible ? 'Hide' : 'Show'}
          </button>
        </div>
        {error && <p className="error" role="alert">{error}</p>}
        <button className="primary" disabled={working}>{working ? 'Checking…' : 'Log in'}</button>
      </form>
    </dialog>
  )
}
