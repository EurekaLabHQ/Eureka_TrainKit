import { Suspense, lazy, type ReactNode } from 'react';
import { BrowserRouter, Route, Routes } from 'react-router-dom';
import Layout from './components/Layout';
import { LoadingState } from './components/ui';

const OverviewPage = lazy(() => import('./pages/OverviewPage'));
const DatasetManagerPage = lazy(() => import('./pages/DatasetManagerPage'));
const PipelineConfigurationPage = lazy(() => import('./pages/PipelineConfigurationPage'));
const ModelStudioPage = lazy(() => import('./pages/ModelStudioPage'));
const LiveTrainingPage = lazy(() => import('./pages/LiveTrainingPage'));
const EvaluationCenterPage = lazy(() => import('./pages/EvaluationCenterPage'));
const ExperimentHistoryPage = lazy(() => import('./pages/ExperimentHistoryPage'));
const ModelRegistryPage = lazy(() => import('./pages/ModelRegistryPage'));
const CloudJobsPage = lazy(() => import('./pages/CloudJobsPage'));

function withLoading(node: ReactNode) {
  return <Suspense fallback={<LoadingState label="Loading dashboard page..." />}>{node}</Suspense>;
}

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={withLoading(<OverviewPage />)} />
          <Route path="datasets" element={withLoading(<DatasetManagerPage />)} />
          <Route path="pipeline" element={withLoading(<PipelineConfigurationPage />)} />
          <Route path="models" element={withLoading(<ModelStudioPage />)} />
          <Route path="training" element={withLoading(<LiveTrainingPage />)} />
          <Route path="evaluation" element={withLoading(<EvaluationCenterPage />)} />
          <Route path="experiments" element={withLoading(<ExperimentHistoryPage />)} />
          <Route path="registry" element={withLoading(<ModelRegistryPage />)} />
          <Route path="cloud" element={withLoading(<CloudJobsPage />)} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
