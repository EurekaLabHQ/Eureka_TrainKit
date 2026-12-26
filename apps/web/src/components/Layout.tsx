import { useCallback, useState } from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import { api } from '../api/client';
import { useResource } from '../hooks/useResource';

const navigation = [
  { to: '/', label: 'Overview', end: true },
  { to: '/datasets', label: 'Dataset Manager' },
  { to: '/pipeline', label: 'Pipeline Configuration' },
  { to: '/models', label: 'Model Studio' },
  { to: '/training', label: 'Live Training' },
  { to: '/evaluation', label: 'Evaluation Center' },
  { to: '/experiments', label: 'Experiment History' },
  { to: '/registry', label: 'Model Registry' },
  { to: '/cloud', label: 'Cloud Jobs' },
];

export default function Layout() {
  const [menuOpen, setMenuOpen] = useState(false);
  const healthLoader = useCallback(() => api.health(), []);
  const health = useResource(healthLoader);
  const apiLabel = health.loading ? 'Connecting' : health.error ? 'API unavailable' : 'API online';

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-slate-800 bg-slate-950/95 px-4 backdrop-blur lg:pl-64">
        <div className="flex items-center gap-3">
          <button
            type="button"
            className="rounded-md border border-slate-700 px-3 py-2 text-sm lg:hidden"
            onClick={() => setMenuOpen((value) => !value)}
            aria-expanded={menuOpen}
          >
            Menu
          </button>
          <div>
            <p className="text-sm font-semibold tracking-tight">Eureka TrainKit</p>
            <p className="text-xs text-slate-500">Build. Train. Evaluate. Improve.</p>
          </div>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <span
            className={`h-2 w-2 rounded-full ${health.error ? 'bg-red-400' : health.data?.status === 'ok' ? 'bg-emerald-400' : 'bg-amber-400'}`}
          />
          {apiLabel}
        </div>
      </header>

      <aside className="fixed inset-y-0 left-0 z-40 hidden w-64 border-r border-slate-800 bg-slate-900/80 p-4 lg:block">
        <Navigation onNavigate={() => setMenuOpen(false)} />
      </aside>
      {menuOpen && (
        <div className="fixed inset-x-0 top-16 z-40 border-b border-slate-800 bg-slate-900 p-3 lg:hidden">
          <Navigation onNavigate={() => setMenuOpen(false)} />
        </div>
      )}

      <main className="px-4 py-6 sm:px-6 lg:pl-72 lg:pr-8 lg:py-8">
        <div className="mx-auto max-w-7xl">
          <Outlet />
        </div>
      </main>
    </div>
  );
}

function Navigation({ onNavigate }: { onNavigate: () => void }) {
  return (
    <nav className="space-y-1" aria-label="Dashboard navigation">
      <p className="mb-3 px-3 text-xs font-semibold uppercase tracking-wider text-slate-500">
        Workspace
      </p>
      {navigation.map((item) => (
        <NavLink
          key={item.to}
          to={item.to}
          end={item.end}
          onClick={onNavigate}
          className={({ isActive }) =>
            `block rounded-md px-3 py-2 text-sm transition ${
              isActive
                ? 'bg-cyan-500/15 text-cyan-300'
                : 'text-slate-400 hover:bg-slate-800 hover:text-slate-100'
            }`
          }
        >
          {item.label}
        </NavLink>
      ))}
    </nav>
  );
}
