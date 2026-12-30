import L from 'leaflet'
import { CircleMarker, GeoJSON, LayerGroup, LayersControl, MapContainer, Marker, Pane, Popup, TileLayer, Tooltip, useMap, useMapEvents } from 'react-leaflet'
import { useEffect, useMemo, useRef, useState } from 'react'
import { declutter, labelElement, shortName } from './labels.js'

const CREDIT = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors, population: WorldPop'
const icon = (shape, size) =>
  L.divIcon({ className: '', html: `<span class="mark ${shape}"></span>`, iconSize: [size, size] })
const TRIANGLE = icon('existing', 20)
const SQUARE = icon('proposed', 16)
const KEPT = icon('proposed kept', 20)

const BASE = {
  wood: { stroke: false, fillColor: '#cfe3c4', fillOpacity: 1 },
  water: { stroke: false, fillColor: '#a9cfe6', fillOpacity: 1 },
  river: { color: '#a9cfe6', weight: 3 },
  path: { color: '#c3b9a6', weight: 1, dashArray: '3 3' },
  minor: { color: '#c4c8cd', weight: 1.5 },
  major: { color: '#e2b169', weight: 4 },
}
const ORDER = [...Object.keys(BASE), 'landmark', 'place']

const RANK = { proposed: 0, existing: 1, place: 2, major: 3, river: 4, landmark: 5 }

// Runs after every change to the map, once the labels are in place.
function Labels({ refresh }) {
  const tidy = () => requestAnimationFrame(() => declutter(map.getContainer()))
  const map = useMapEvents({ zoomend: tidy, moveend: tidy, resize: tidy, baselayerchange: tidy })
  useEffect(() => { tidy() }, [map, refresh])
  return null
}

// Redraws the map when its box changes size. If the whole town was in view it is
// fitted to the new size; otherwise the place being looked at stays in the middle.
function FitToBox({ bounds }) {
  const map = useMap()
  useEffect(() => {
    const watch = new ResizeObserver(() => {
      const whole = map.getBounds().contains(bounds.current)
      map.invalidateSize({ animate: false })
      if (whole) map.fitBounds(bounds.current, { animate: false })
    })
    watch.observe(map.getContainer())
    return () => watch.disconnect()
  }, [map, bounds])
  return null
}

// The map covers the page, and the whole screen where the browser allows it
// (iPhones do not).
function useFullScreen() {
  const box = useRef(null)
  const [full, setFull] = useState(false)
  useEffect(() => {
    if (!full) return
    const left = () => document.fullscreenElement || setFull(false)
    const key = (e) => e.key === 'Escape' && setFull(false)
    document.addEventListener('fullscreenchange', left)
    document.addEventListener('keydown', key)
    return () => {
      document.removeEventListener('fullscreenchange', left)
      document.removeEventListener('keydown', key)
      if (document.fullscreenElement) document.exitFullscreen()
    }
  }, [full])
  function toggle() {
    setFull(!full)
    if (!full) box.current.requestFullscreen?.().catch(() => {})
  }
  return { box, full, toggle }
}

function SiteLabel({ site, kind }) {
  const icon = useMemo(
    () => L.divIcon({ className: 'label-anchor', html: labelElement(shortName(site), RANK[kind], 'site'), iconSize: [0, 0] }),
    [site, kind],
  )
  return <Marker position={[site.lat, site.lon]} icon={icon} interactive={false} keyboard={false} pane="names" />
}

// Drawn from saved data, so it works without internet.
function SavedMap({ data }) {
  const kind = (f) => f.properties.kind
  const features = [...data.features].sort((a, b) => ORDER.indexOf(kind(a)) - ORDER.indexOf(kind(b)))
  const named = new Set()
  return (
    <GeoJSON
      data={{ type: 'FeatureCollection', features }}
      style={(f) => BASE[kind(f)]}
      interactive={false}
      pointToLayer={(_, at) => L.circleMarker(at, { pane: 'saved', radius: 3, stroke: false, fillColor: '#444', fillOpacity: 1, interactive: false })}
      onEachFeature={(f, layer) => {
        const { name } = f.properties
        if (!name || !(kind(f) in RANK) || named.has(name)) return
        named.add(name)
        layer.bindTooltip(labelElement(name, RANK[kind(f)], kind(f)), { permanent: true, direction: 'right', className: 'place-name', pane: 'names' })
      }}
      attribution={CREDIT}
      pane="saved"
    />
  )
}

// The same details on hover, and on tap or click for phones and copying.
function SiteInfo({ site, title }) {
  const details = (
    <>
      <strong>{site.place || site.site_id}</strong>
      <br />
      {title} · {site.site_id}
    </>
  )
  return (
    <>
      <Tooltip direction="top" offset={[0, -10]} className="site-info">{details}</Tooltip>
      <Popup>
        {details}
        <br />
        {site.lat.toFixed(5)}, {site.lon.toFixed(5)}
      </Popup>
    </>
  )
}

export default function MapView({ area, background, result, threshold }) {
  const bounds = L.geoJSON(area.boundary).getBounds()
  const far = new Set(result?.underserved_ids)
  const most = Math.max(...area.demand.map((d) => d[2]))
  const chosen = result?.sites ?? []
  const [names, setNames] = useState(true)
  const { box, full, toggle } = useFullScreen()
  const town = useRef(bounds)

  return (
    <div ref={box} className={`map${names ? '' : ' no-names'}${full ? ' full' : ''}`}>
      <button type="button" className="full-button" onClick={toggle}>{full ? 'Exit full screen' : 'Full screen'}</button>
      <MapContainer bounds={bounds} preferCanvas trackResize={false} zoomSnap={0.25}>
        <FitToBox bounds={town} />
        <Labels refresh={result} />
        <Pane name="saved" style={{ zIndex: 250 }} />
        <Pane name="names" style={{ zIndex: 450, pointerEvents: 'none' }} />
        <LayersControl position="bottomleft">
          <LayersControl.BaseLayer checked name="Saved map (works offline)">
            <LayerGroup><SavedMap data={background} /></LayerGroup>
          </LayersControl.BaseLayer>
          <LayersControl.BaseLayer name="OpenStreetMap (needs internet)">
            <TileLayer url="https://tile.openstreetmap.org/{z}/{x}/{y}.png" attribution={CREDIT} opacity={0.6} />
          </LayersControl.BaseLayer>
        </LayersControl>
        <GeoJSON data={area.boundary} style={{ color: '#333', weight: 2, fill: false }} />
        {area.demand.map(([lat, lon, people], i) => (
          <CircleMarker
            key={i}
            center={[lat, lon]}
            radius={2 + 4 * Math.sqrt(people / most)}
            // Hollow as well as orange, so colour is not the only signal.
            pathOptions={
              far.has(i)
                ? { color: '#b86e00', weight: 2, fillColor: '#fff', fillOpacity: 0.9 }
                : { weight: 0, color: '#5b6875', fillColor: '#5b6875', fillOpacity: 0.7 }
            }
          >
            <Popup>
              About {Math.round(people)} people
              {result && (far.has(i) ? `, farther than ${threshold} m` : `, within ${threshold} m`)}
            </Popup>
          </CircleMarker>
        ))}
        {area.sites.map((s) => s.is_existing && (
          <Marker key={s.site_id} position={[s.lat, s.lon]} icon={TRIANGLE} alt={`Existing point: ${s.place || s.site_id}`}>
            <SiteInfo site={s} title="Existing point" />
          </Marker>
        ))}
        {chosen.map((j) => {
          const s = area.sites[j]
          return (
            <Marker key={`new-${j}`} position={[s.lat, s.lon]} icon={s.is_existing ? KEPT : SQUARE} zIndexOffset={1000} alt={`Proposed point: ${s.place || s.site_id}`}>
              <SiteInfo site={s} title={s.is_existing ? 'Existing point, kept' : 'Proposed point'} />
            </Marker>
          )
        })}
        {area.sites.map((s, j) => {
          const kind = chosen.includes(j) ? 'proposed' : s.is_existing && 'existing'
          return kind && <SiteLabel key={`${kind}-${j}`} site={s} kind={kind} />
        })}
      </MapContainer>
      <ul className="legend">
        <li><span className="mark proposed" /> Proposed point</li>
        <li><span className="mark existing" /> Existing point</li>
        {chosen.some((j) => area.sites[j].is_existing) && (
          <li><span className="mark proposed kept" /> Existing point, kept</li>
        )}
        <li><span className="dot" /> People{result && ` within ${threshold} m`}</li>
        {result && <li><span className="dot far" /> People farther away</li>}
        <li><label><input type="checkbox" checked={names} onChange={(e) => setNames(e.target.checked)} /> Show names</label></li>
      </ul>
    </div>
  )
}
