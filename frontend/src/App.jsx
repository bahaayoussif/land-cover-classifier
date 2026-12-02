import React, { useState } from 'react'
import { upload, streamUrl } from './api'
import { Bars } from './ui'

export default function App() {
  const [preview, setPreview] = useState(null)
  const [map, setMap] = useState(null)
  const [tile, setTile] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  async function analyse(file) {
    setPreview(URL.createObjectURL(file))
    setMap(null); setTile(null); setError(''); setBusy(true)
    try {
      // Large images become a land cover map; a single small tile gets one label.
      try { setMap(await upload('/map', file)) } catch { /* too small for a map */ }
      setTile(await upload('/classify', file))
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }

  async function trySample() {
    const blob = await fetch(streamUrl('/sample-scene')).then((r) => r.blob())
    analyse(new File([blob], 'sample-scene.png', { type: 'image/png' }))
  }

  return (
    <div className="page">
      <h1>Land Cover Classifier</h1>
      <p className="sub">Upload a satellite image. Each 64-pixel tile is labelled by land cover type.</p>
      <div className="card row">
        <input type="file" accept="image/*" onChange={(e) => e.target.files[0] && analyse(e.target.files[0])} />
        <button className="ghost" onClick={trySample}>Try the sample scene</button>
        {busy && <span>Analysing...</span>}
        {error && <span className="error">{error}</span>}
      </div>
      {preview && (
        <div className="grid">
          <div className="card"><h2>Image</h2><img src={preview} alt="Uploaded satellite" /></div>
          {map && (
            <div className="card">
              <h2>Land cover map ({map.rows} x {map.cols} tiles)</h2>
              <div style={{ display: 'grid', gridTemplateColumns: `repeat(${map.cols}, 1fr)`, gap: 1 }}>
                {map.grid.flat().map((label, i) => (
                  <div key={i} title={label} style={{ background: map.palette[label], aspectRatio: '1' }} />
                ))}
              </div>
              <div className="legend">
                {map.shares.map((s) => <span key={s.label} style={{ '--c': s.color }}>{s.label}</span>)}
              </div>
            </div>
          )}
        </div>
      )}
      {map && (
        <div className="card"><h2>Share of area</h2>
          <Bars rows={map.shares.map((s) => ({ label: s.label, value: s.percent }))} format={(v) => `${v.toFixed(1)}%`} />
        </div>
      )}
      {tile && !map && (
        <div className="card"><h2>Tile prediction: {tile.label}</h2>
          <Bars rows={tile.probabilities.map((p) => ({ label: p.label, value: p.probability }))} format={(v) => `${(v * 100).toFixed(1)}%`} />
        </div>
      )}
    </div>
  )
}
