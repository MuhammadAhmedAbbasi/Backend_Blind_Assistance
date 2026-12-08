import { ArrowLeft, ArrowUpRight, Check, Mail, UserRound } from 'lucide-react'
import { useState, type FormEvent } from 'react'
import { Brand } from './Brand'
import type { Profile } from '../types'

export default function Login({
  onLogin,
}: {
  onLogin: (profile: Profile) => void
}) {
  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const submit = (event: FormEvent) => {
    event.preventDefault()
    if (name.trim() && email.trim())
      onLogin({
        name: name.trim().slice(0, 60),
        email: email.trim().slice(0, 120),
      })
  }
  return (
    <main className="login-page">
      <section className="login-art">
        <a href="#/" aria-label="LUMORA home">
          <Brand />
        </a>
        <div className="login-art-copy">
          <span className="eyebrow">A PERSONAL PERSPECTIVE</span>
          <h1>
            The world is
            <br />
            full of <span>possibility.</span>
          </h1>
          <p>Let’s give it a voice.</p>
        </div>
        <div className="login-orbit" />
        <img src="/images/pico4-headset.webp" alt="PICO 4 headset" />
        <div className="login-art-footer">
          <span className="signal-dot" /> HUMAN POSSIBILITY, POWERED BY AI.
        </div>
      </section>
      <section className="login-form-panel">
        <a href="#/" className="text-button login-back">
          <ArrowLeft size={16} /> Back to the experience
        </a>
        <div className="login-form-wrap">
          <span className="pill">
            <span className="signal-dot" /> PORTFOLIO DEMO
          </span>
          <h2>
            Your perspective.
            <br />
            <span>Your workspace.</span>
          </h2>
          <p>A place to explore, test, and hear your surroundings.</p>
          <form onSubmit={submit}>
            <label htmlFor="name">Your name</label>
            <div className="input-icon">
              <UserRound size={17} />
              <input
                id="name"
                autoComplete="given-name"
                placeholder="Alex Morgan"
                required
                maxLength={60}
                value={name}
                onChange={(event) => setName(event.target.value)}
              />
            </div>
            <label htmlFor="email">Email address</label>
            <div className="input-icon">
              <Mail size={17} />
              <input
                id="email"
                type="email"
                autoComplete="email"
                placeholder="alex@example.com"
                required
                maxLength={120}
                value={email}
                onChange={(event) => setEmail(event.target.value)}
              />
            </div>
            <p className="demo-privacy">
              <Check size={14} /> Demo identity only. No password or account is
              created. Details stay in this browser tab.
            </p>
            <button type="submit" className="button button-lime full-width">
              Enter my workspace <ArrowUpRight size={18} />
            </button>
          </form>
          <div className="login-divider">
            <span /> or take a look around <span />
          </div>
          <button
            className="button button-outline full-width"
            onClick={() =>
              onLogin({ name: 'Alex Morgan', email: 'demo@lumora.local' })
            }
          >
            Continue as a demo guest <ArrowUpRight size={17} />
          </button>
          <p className="login-note">
            Built for exploration. Real AI testing is available inside; showcase
            scenes are clearly marked as simulated.
          </p>
        </div>
        <span className="login-bottom">LUMORA / SEE BEYOND SIGHT.</span>
      </section>
    </main>
  )
}
