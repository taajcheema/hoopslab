import type { ReactNode } from 'react'
import { Link, NavLink, useLocation } from 'react-router'
import {
  BarChart3,
  GitBranch,
  Layers,
  LayoutGrid,
  Moon,
  Radio,
  SlidersHorizontal,
  Sun,
  Target,
  Trophy,
} from 'lucide-react'
import { useTheme } from '@/context/theme-context'
import { cn } from '@/lib/utils'

const NAV_ITEMS = [
  { to: '/', label: 'Home', end: true, icon: LayoutGrid },
  { to: '/bets', label: 'Bets', end: false, icon: Target },
  { to: '/predict', label: 'Predict', end: false, icon: SlidersHorizontal },
  { to: '/series', label: 'Series', end: false, icon: GitBranch },
  { to: '/live', label: 'Live', end: false, icon: Radio },
  { to: '/playoffs', label: 'Playoffs', end: false, icon: Trophy },
  { to: '/arena', label: 'Arena', end: false, icon: Layers },
  { to: '/scorecard', label: 'Scorecard', end: false, icon: BarChart3 },
] as const

export function Layout({ children }: { children: ReactNode }) {
  const { theme, toggleTheme } = useTheme()
  const location = useLocation()

  return (
    <div className="min-h-screen bg-canvas text-fg flex flex-col">
      {/* Quiet 48px Sticky Top Bar */}
      <header className="sticky top-0 z-40 h-12 border-b border-hairline bg-shell/95 backdrop-blur-sm">
        <div className="mx-auto flex h-full max-w-[1280px] items-center justify-between px-4 sm:px-6">
          <div className="flex h-full items-center gap-6">
            <Link
              to="/"
              className="inline-flex items-baseline gap-1.5 text-[14px] font-semibold tracking-tight text-fg transition-opacity duration-150 hover:opacity-85"
            >
              <span>HoopsLab</span>
              <span className="font-mono text-[11px] font-normal text-fg-muted">v10</span>
            </Link>

            {/* Text-only desktop navigation with straight border-b-2 */}
            <nav className="hidden h-full items-center gap-1 md:flex" aria-label="Primary">
              {NAV_ITEMS.map((item) => {
                const isTeamSubroute =
                  item.to === '/' && location.pathname.startsWith('/teams/')
                return (
                  <NavLink
                    key={item.to}
                    to={item.to}
                    end={item.end}
                    className={({ isActive }) =>
                      cn(
                        'inline-flex h-full items-center border-b-2 px-3 text-[13px] font-medium transition-[color,border-color] duration-150',
                        isActive || isTeamSubroute
                          ? 'border-accent text-fg'
                          : 'border-transparent text-fg-secondary hover:text-fg',
                      )
                    }
                  >
                    {item.label}
                  </NavLink>
                )
              })}
            </nav>
          </div>

          <div className="flex items-center gap-2">
            <span className="hidden font-mono text-[11px] text-fg-muted lg:inline">
              NBA · 2026–27
            </span>
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
              title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}
              className="inline-flex h-8 w-8 items-center justify-center rounded-md text-fg-secondary transition-[color,background-color] duration-150 hover:bg-hover hover:text-fg"
            >
              {theme === 'dark' ? (
                <Sun className="h-4 w-4" />
              ) : (
                <Moon className="h-4 w-4" />
              )}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-[1280px] flex-1 px-4 pt-5 pb-20 sm:px-6 md:pb-10">
        {children}
      </main>

      {/* Quiet Desktop Footer */}
      <footer className="hidden border-t border-hairline bg-shell/60 py-3 md:block">
        <div className="mx-auto flex max-w-[1280px] items-center justify-between px-6 font-mono text-[11px] text-fg-muted">
          <span>HoopsLab v10 · Quantitative NBA Engine</span>
          <span>Pure-JSON Inference · Zero-Leakage Walk-Forward Validation</span>
        </div>
      </footer>

      {/* Mobile Bottom Navigation Bar (icons on mobile only) */}
      <nav
        aria-label="Mobile navigation"
        className="fixed inset-x-0 bottom-0 z-40 grid h-14 grid-cols-8 border-t border-hairline bg-shell/95 backdrop-blur-sm md:hidden"
      >
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon
          const isTeamSubroute =
            item.to === '/' && location.pathname.startsWith('/teams/')
          return (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) =>
                cn(
                  'flex flex-col items-center justify-center gap-0.5 text-[10px] font-medium transition-colors duration-150',
                  isActive || isTeamSubroute
                    ? 'text-accent'
                    : 'text-fg-secondary hover:text-fg',
                )
              }
            >
              <Icon className="h-4 w-4" />
              <span className="max-w-full truncate px-0.5">{item.label}</span>
            </NavLink>
          )
        })}
      </nav>
    </div>
  )
}
