import { Navigate, Route, Routes } from 'react-router'
import { Layout } from '@/components/layout'
import { HomePage } from '@/pages/home'
import { BetsPage } from '@/pages/bets'
import { PredictPage } from '@/pages/predict'
import { SeriesPage } from '@/pages/series'
import { LivePage } from '@/pages/live'
import { PlayoffsPage } from '@/pages/playoffs'
import { ArenaPage } from '@/pages/arena'
import { ScorecardPage } from '@/pages/scorecard'
import { TeamDetailPage } from '@/pages/team-detail'

export function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<HomePage />} />
        <Route path="/bets" element={<BetsPage />} />
        <Route path="/predict" element={<PredictPage />} />
        <Route path="/series" element={<SeriesPage />} />
        <Route path="/live" element={<LivePage />} />
        <Route path="/playoffs" element={<PlayoffsPage />} />
        <Route path="/arena" element={<ArenaPage />} />
        <Route path="/scorecard" element={<ScorecardPage />} />
        <Route path="/teams/:teamId" element={<TeamDetailPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Layout>
  )
}
