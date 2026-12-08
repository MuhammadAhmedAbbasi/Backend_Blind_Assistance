export function Brand({ compact = false }: { compact?: boolean }) {
  return (
    <span className={`brand ${compact ? 'brand-compact' : ''}`}>
      <span className="brand-symbol" aria-hidden="true">
        <i />
        <i />
        <i />
      </span>
      <span>
        LUMORA
        <span className="brand-dot" aria-hidden="true">
          ✳
        </span>
      </span>
    </span>
  )
}

export function Waveform({ active = false }: { active?: boolean }) {
  return (
    <div
      className={`waveform ${active ? 'wave-active' : ''}`}
      aria-hidden="true"
    >
      {Array.from({ length: 32 }, (_, i) => (
        <i
          key={i}
          style={{
            height: `${12 + Math.sin(i * 1.7) ** 2 * 29}px`,
            animationDelay: `${i * 45}ms`,
          }}
        />
      ))}
    </div>
  )
}
