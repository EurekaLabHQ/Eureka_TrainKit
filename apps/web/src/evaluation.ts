import type { EvaluationLabel, EvaluationReport } from './types';

export interface DisplayLabel {
  key: string;
  text: string;
}

export function formatEvaluationLabel(label: EvaluationLabel): string {
  return label === null ? 'null' : String(label);
}

export function evaluationView(report: EvaluationReport | undefined): {
  chartData: Array<{ label: string; precision: number; recall: number; f1: number }>;
  confusionMatrix: number[][] | undefined;
  labels: DisplayLabel[];
} {
  const rawLabels = report?.labels ?? [];
  const perClass = report?.per_class ?? undefined;

  return {
    confusionMatrix: report?.confusion_matrix ?? undefined,
    labels: rawLabels.map((label, index) => ({
      key: `${index}:${label === null ? 'null' : typeof label}:${formatEvaluationLabel(label)}`,
      text: formatEvaluationLabel(label),
    })),
    chartData: perClass
      ? Object.entries(perClass).map(([label, values]) => ({
          label,
          precision: values.precision,
          recall: values.recall,
          f1: values.f1,
        }))
      : [],
  };
}
