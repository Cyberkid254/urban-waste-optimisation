export async function api(path, body, method = body ? 'POST' : 'GET') {
  const form = body instanceof FormData
  let response
  try {
    response = await fetch(`/api/${path}`, {
      method,
      headers: body && !form ? { 'Content-Type': 'application/json' } : {},
      body: form ? body : body && JSON.stringify(body),
    })
  } catch {
    throw new Error('Cannot reach the server. Is serve.py running?')
  }
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({}))
    const error = new Error(
      Array.isArray(detail)
        ? detail.map((d) => `${d.loc.at(-1)}: ${d.msg}`).join('; ')
        : detail || `Server error ${response.status}`,
    )
    error.status = response.status
    throw error
  }
  return response.json()
}
