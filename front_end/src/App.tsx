import { useEffect, useState } from 'react'
import Landing from './components/Landing'
import Login from './components/Login'
import Workspace from './components/Workspace'
import {
  defaultPreferences,
  type Preferences,
  type Profile,
  type View,
} from './types'
import { readStorage, writeStorage } from './lib/storage'

function currentView(): View {
  if (location.hash.startsWith('#/workspace')) return 'workspace'
  if (location.hash.startsWith('#/login')) return 'login'
  return 'home'
}

export default function App() {
  const [view, setView] = useState<View>(currentView)
  const [profile, setProfile] = useState<Profile | null>(() => {
    const value = readStorage<unknown>(sessionStorage, 'lumora-profile', null)
    if (
      value &&
      typeof value === 'object' &&
      'name' in value &&
      typeof value.name === 'string' &&
      value.name.trim()
    )
      return value as Profile
    return null
  })
  const [preferences, updatePreferences] = useState<Preferences>(() => {
    const value = readStorage<Partial<Preferences>>(
      localStorage,
      'lumora-preferences',
      {},
    )
    return {
      ...defaultPreferences,
      ...(value && typeof value === 'object' ? value : {}),
    }
  })
  useEffect(() => {
    const navigate = () => {
      setView(currentView())
      if (location.hash.startsWith('#/'))
        window.scrollTo({ top: 0, behavior: 'instant' })
    }
    window.addEventListener('hashchange', navigate)
    return () => window.removeEventListener('hashchange', navigate)
  }, [])
  useEffect(() => {
    document.title =
      view === 'home'
        ? 'LUMORA — See beyond sight.'
        : view === 'login' || !profile
          ? 'Your workspace awaits — LUMORA'
          : 'Your perspective — LUMORA'
  }, [view, profile])
  const setPreferences = (value: Preferences) => {
    updatePreferences(value)
    writeStorage(localStorage, 'lumora-preferences', value)
  }
  const login = (value: Profile) => {
    setProfile(value)
    writeStorage(sessionStorage, 'lumora-profile', value)
    location.hash = '/workspace'
  }
  return (
    <div
      className={`${preferences.largeText ? 'large-text' : ''} ${preferences.highContrast ? 'high-contrast' : ''}`}
    >
      {view === 'home' && (
        <Landing
          enter={() => {
            location.hash = profile ? '/workspace' : '/login'
          }}
          showcase={() => {
            if (!profile)
              login({ name: 'Alex Morgan', email: 'demo@lumora.local' })
            else location.hash = '/workspace'
          }}
        />
      )}
      {(view === 'login' || (view === 'workspace' && !profile)) && (
        <Login onLogin={login} />
      )}
      {view === 'workspace' && profile && (
        <Workspace
          profile={profile}
          preferences={preferences}
          setPreferences={setPreferences}
          onLogout={() => {
            setProfile(null)
            writeStorage(sessionStorage, 'lumora-profile', null)
            location.hash = '/'
          }}
        />
      )}
    </div>
  )
}
