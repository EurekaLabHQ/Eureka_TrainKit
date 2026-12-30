import { describe, expect, it } from 'vitest';
import { evaluationView } from './evaluation';
import type { EvaluationResponse } from './types';

describe('evaluationView', () => {
  it('uses the flat EvalLab API report for labels, matrices, and per-class bars', () => {
    const response: EvaluationResponse = {
      experiment_id: 'experiment-1',
      run_id: 'run-1',
      resumed_from: null,
      metrics: { accuracy: 0.75, f1: 0.7 },
      evaluation: {
        accuracy: 0.75,
        f1: 0.7,
        average: 'macro',
        labels: [null, false, true],
        confusion_matrix: [
          [2, 0, 0],
          [0, 1, 0],
          [0, 0, 3],
        ],
        per_class: {
          null: { precision: 1, recall: 1, f1: 1, support: 2 },
          false: { precision: 1, recall: 1, f1: 1, support: 1 },
          true: { precision: 1, recall: 1, f1: 1, support: 3 },
        },
      },
      training: { history: [], events: [], checkpoints: [], epochs: 1, steps: 1 },
    };

    expect(evaluationView(response.evaluation)).toEqual({
      confusionMatrix: response.evaluation.confusion_matrix,
      labels: [
        { key: '0:null:null', text: 'null' },
        { key: '1:boolean:false', text: 'false' },
        { key: '2:boolean:true', text: 'true' },
      ],
      chartData: [
        { label: 'null', precision: 1, recall: 1, f1: 1 },
        { label: 'false', precision: 1, recall: 1, f1: 1 },
        { label: 'true', precision: 1, recall: 1, f1: 1 },
      ],
    });
  });
});
