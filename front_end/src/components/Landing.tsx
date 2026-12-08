import {
  ArrowDown,
  ArrowRight,
  ArrowUpRight,
  AudioLines,
  BrainCircuit,
  ChevronRight,
  Focus,
  Layers3,
  Menu,
  MoveUpRight,
  Play,
  Radio,
  ScanLine,
  X,
} from 'lucide-react'
import { useState } from 'react'
import { Brand, Waveform } from './Brand'

export default function Landing({
  enter,
  showcase,
}: {
  enter: () => void
  showcase: () => void
}) {
  const [menu, setMenu] = useState(false)
  return (
    <div className="landing">
      <a className="skip-link" href="#main">
        Skip to content
      </a>
      <header className="site-header wrap">
        <a href="#/" aria-label="LUMORA home">
          <Brand />
        </a>
        <nav
          aria-label="Main navigation"
          className={menu ? 'site-nav menu-open' : 'site-nav'}
        >
          <a href="#technology" onClick={() => setMenu(false)}>
            The technology
          </a>
          <a href="#hardware" onClick={() => setMenu(false)}>
            The wearable
          </a>
          <a href="#experience" onClick={() => setMenu(false)}>
            The experience <span className="nav-dot" />
          </a>
        </nav>
        <button className="button button-outline header-cta" onClick={enter}>
          Enter workspace <ArrowUpRight size={16} />
        </button>
        <button
          className="icon-button mobile-menu"
          aria-label={menu ? 'Close navigation' : 'Open navigation'}
          aria-expanded={menu}
          onClick={() => setMenu(!menu)}
        >
          {menu ? <X /> : <Menu />}
        </button>
      </header>

      <main id="main">
        <section className="hero wrap" aria-labelledby="hero-title">
          <div className="hero-copy">
            <div className="eyebrow">
              <span className="signal-dot" /> A NEW PERSPECTIVE ON INDEPENDENCE
            </div>
            <h1 id="hero-title">
              The world.
              <br />
              Beyond <span className="serif-word">sight.</span>
              <span className="title-star" aria-hidden="true">
                ✳
              </span>
            </h1>
            <p className="hero-description">
              A little intelligence. A new sense of possibility.
              <br />
              Turn the world around you into spoken guidance
              <br className="desktop-break" /> with AI-powered assistive vision.
            </p>
            <div className="hero-actions">
              <button className="button button-lime" onClick={showcase}>
                Experience LUMORA <ArrowUpRight size={19} />
              </button>
              <a className="text-button" href="#technology">
                <span className="play-circle">
                  <Play size={12} fill="currentColor" />
                </span>{' '}
                See how it works
              </a>
            </div>
            <div className="hero-caption">
              <span className="caption-line" /> Designed around people. Powered
              by possibility.
            </div>
          </div>

          <div
            className="hero-visual"
            aria-label="PICO 4 headset with a simulated LUMORA guidance overlay"
          >
            <div className="orbital orbital-one" />
            <div className="orbital orbital-two" />
            <div className="visual-topline">
              <span>
                <span className="signal-dot" /> SPATIAL INTELLIGENCE
              </span>
              <span>01 / 03</span>
            </div>
            <div className="hero-cross cross-one">+</div>
            <div className="hero-cross cross-two">+</div>
            <span className="giant-four" aria-hidden="true">
              4
            </span>
            <img
              className="hero-headset"
              src="/images/pico4-headset.webp"
              alt="PICO 4 headset, front view"
              fetchPriority="high"
            />
            <div className="headset-label">
              <span className="tiny-square" />
              <span>
                PICO 4<span>THE WEARABLE INTERFACE</span>
              </span>
              <div className="label-rule" />
            </div>
            <div className="floating-guidance">
              <span className="guidance-icon">
                <AudioLines size={21} />
              </span>
              <div>
                <span className="micro">A LITTLE CLARITY, IN YOUR EAR.</span>
                <p>“前方有行人，请先确认右侧路况。”</p>
                <span className="simulated-label">
                  Illustrative guidance · not a live scene
                </span>
              </div>
              <div className="mini-bars" aria-hidden="true">
                <i />
                <i />
                <i />
                <i />
                <i />
              </div>
            </div>
            <div className="visual-bottomline">
              <span>VISION → UNDERSTANDING → VOICE</span>
              <span className="lime">LUMORA SYSTEM / V.01</span>
            </div>
          </div>
        </section>

        <div className="capability-strip wrap">
          <span className="strip-title">
            BUILT TO UNDERSTAND
            <br />
            <strong>YOUR EVERYDAY.</strong>
          </span>
          <span>
            <ScanLine /> Object awareness
          </span>
          <span>
            <Layers3 /> Spatial understanding
          </span>
          <span>
            <BrainCircuit /> LLM reasoning
          </span>
          <span>
            <AudioLines /> Spoken guidance
          </span>
          <a href="#technology" aria-label="Explore the technology">
            <ArrowDown size={20} />
          </a>
        </div>

        <section
          className="technology-section wrap section-space"
          id="technology"
        >
          <div className="section-heading">
            <div>
              <span className="eyebrow">01 / THE INTELLIGENCE</span>
              <h2>
                From seeing things.
                <br />
                To <span>understanding them.</span>
              </h2>
            </div>
            <p>
              One connected pipeline. A more meaningful
              <br className="desktop-break" /> picture of what’s around you.
            </p>
          </div>
          <div className="pipeline">
            {[
              {
                no: '01',
                Icon: Focus,
                title: 'Capture the moment',
                text: 'A frame from the wearable or camera becomes the starting point.',
              },
              {
                no: '02',
                Icon: ScanLine,
                title: 'Read the surroundings',
                text: 'Object detection and relative depth organize the scene into vicinity zones.',
              },
              {
                no: '03',
                Icon: BrainCircuit,
                title: 'Make sense of it',
                text: 'An LLM analyzes nearby and outside-vicinity objects to produce an action response.',
              },
              {
                no: '04',
                Icon: AudioLines,
                title: 'Hear what matters',
                text: 'The response becomes spoken guidance, with Chinese object names and clear context.',
              },
            ].map(({ no, Icon, title, text }) => (
              <article className="pipeline-item" key={no}>
                <div className="pipeline-top">
                  <Icon size={26} strokeWidth={1.3} />
                  <span>{no}</span>
                </div>
                <h3>{title}</h3>
                <p>{text}</p>
                <ArrowRight className="pipeline-arrow" size={19} />
              </article>
            ))}
          </div>
        </section>

        <section className="hardware-section" id="hardware">
          <div className="hardware-inner wrap">
            <div className="hardware-image">
              <span className="eyebrow">02 / THE WEARABLE</span>
              <img
                src="/images/pico4-headset.webp"
                alt="PICO 4 wearable used with the LUMORA project"
                loading="lazy"
              />
              <div className="hardware-coordinate">
                PICO 4 <span>×</span> LUMORA
              </div>
            </div>
            <div className="hardware-copy">
              <span className="eyebrow">
                <Radio size={14} /> HUMAN-CENTERED. SPATIALLY AWARE.
              </span>
              <h2>
                Familiar hardware.
                <br />
                <span>A different purpose.</span>
              </h2>
              <p>
                We pair the PICO 4 wearable interface with an assistive-vision
                backend. The result: an exploration of how spatial computing can
                make everyday information more accessible.
              </p>
              <ul>
                <li>
                  <span>01</span> Camera-frame understanding{' '}
                  <ChevronRight size={16} />
                </li>
                <li>
                  <span>02</span> Context-aware spoken responses{' '}
                  <ChevronRight size={16} />
                </li>
                <li>
                  <span>03</span> A workspace to see it all unfold{' '}
                  <ChevronRight size={16} />
                </li>
              </ul>
              <button className="text-button lime" onClick={enter}>
                Meet your workspace <ArrowUpRight size={18} />
              </button>
              <p className="fine-print">
                Independent portfolio project. PICO hardware imagery belongs to
                PICO. No affiliation or endorsement is implied.
              </p>
            </div>
          </div>
        </section>

        <section
          className="experience-section wrap section-space"
          id="experience"
        >
          <div className="section-heading">
            <div>
              <span className="eyebrow">03 / THE EXPERIENCE</span>
              <h2>
                A new way
                <br />
                to <span>take it all in.</span>
              </h2>
            </div>
            <button className="button button-outline" onClick={showcase}>
              Open interactive demo <ArrowUpRight size={17} />
            </button>
          </div>
          <div className="experience-grid">
            <div className="experience-photo">
              <img
                src="/images/showcase-street.webp"
                alt="A city street used as an illustrative showcase scene"
                loading="lazy"
              />
              <div className="photo-shade" />
              <span className="photo-label">
                <span className="signal-dot" /> ILLUSTRATIVE SCENE
              </span>
              <div className="demo-box demo-box-person">
                <span>PEDESTRIAN · NEARBY</span>
              </div>
              <div className="experience-photo-caption">
                <span>THE EVERYDAY JOURNEY</span>
                <h3>
                  More context.
                  <br />
                  One moment at a time.
                </h3>
                <span className="circle-arrow">
                  <MoveUpRight />
                </span>
              </div>
            </div>
            <div className="experience-note">
              <span className="note-icon">
                <AudioLines size={28} />
              </span>
              <span className="eyebrow">INFORMATION, MADE AUDIBLE.</span>
              <h3>
                A voice.
                <br />A little perspective.
                <br />
                <span>A next step.</span>
              </h3>
              <Waveform active />
              <p>
                See the scene, follow the reasoning, and hear the response in
                one personal workspace.
              </p>
              <button className="text-button" onClick={showcase}>
                Try a showcase session <ArrowUpRight size={18} />
              </button>
            </div>
          </div>
        </section>

        <section className="closing-section wrap">
          <span className="eyebrow">THE NEXT PERSPECTIVE IS YOURS.</span>
          <div>
            <h2>
              Let’s see
              <br />
              <span>what’s possible.</span>
            </h2>
            <button
              className="round-cta"
              onClick={enter}
              aria-label="Enter the LUMORA workspace"
            >
              <ArrowUpRight size={40} />
            </button>
          </div>
          <p>
            Explore the experience. Test the intelligence. Make it your own.
          </p>
        </section>
      </main>
      <footer className="site-footer wrap">
        <a href="#/" aria-label="LUMORA home">
          <Brand compact />
        </a>
        <p>Assistive vision. Human possibility.</p>
        <span>PORTFOLIO PROJECT · 2026</span>
        <a href="#main" className="footer-top">
          Back to top <ArrowUpRight size={14} />
        </a>
      </footer>
    </div>
  )
}
