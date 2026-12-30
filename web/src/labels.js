// Text is set as text, never as HTML, because names come from outside data.
export function labelElement(text, rank, extra = '') {
  const el = document.createElement('span')
  el.className = `map-label ${extra}`
  el.dataset.rank = rank
  el.textContent = text
  return el
}

// "Mama Ngina Street, 80 m north of Embu Market" is too long to print on the
// map, so use the surveyor's own name, or "Near Embu Market".
export function shortName(site) {
  const given = /^(.+?) \((?:[^()]*, )?(?:\d+ m |next to )/i.exec(site.place)
  if (given) return given[1]
  const near = /(?:^|, )(?:\d+ m [a-z-]+ of|next to) (.+)$/i.exec(site.place)
  return near ? `Near ${near[1]}` : site.place || site.site_id
}

// Shows labels in order of importance and hides any that would cover another
// label or a collection point.
export function declutter(container) {
  const taken = [...container.querySelectorAll('.leaflet-marker-icon .mark')].map((e) => e.getBoundingClientRect())
  const labels = [...container.querySelectorAll('.map-label')].sort((a, b) => a.dataset.rank - b.dataset.rank)
  const boxes = labels.map((e) => e.getBoundingClientRect())
  labels.forEach((el, i) => {
    const b = boxes[i]
    const clash = taken.some((t) => b.left < t.right + 3 && b.right > t.left - 3 && b.top < t.bottom + 1 && b.bottom > t.top - 1)
    el.classList.toggle('covered', clash)
    if (!clash) taken.push(b)
  })
}
