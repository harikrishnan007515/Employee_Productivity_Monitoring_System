import { describe, expect, it } from 'vitest';
import { useAnalysisStore } from './analysisStore';

describe('analysis store', () => {
  it('returns zeroed stats without data', () => {
    useAnalysisStore.setState({ analysisResults: null });
    const v1 = useAnalysisStore.getState().getV1Stats();
    expect(v1.avgConfidence).toBe(0);
    expect(v1.working).toBe(0);
  });

  it('computes projected v2 improvement from v1 summary', () => {
    useAnalysisStore.setState({
      analysisResults: {
        status: 'ok',
        video_file: 'sample.mp4',
        frames_processed: 100,
        results: [],
        summary: {
          working_time: 10,
          idle_time: 80,
          absent_time: 10,
          avg_confidence: 0.4,
          low_conf_frames: 20,
          anomalies: 4,
        },
      },
    });

    const v2 = useAnalysisStore.getState().getV2Stats();
    expect(v2.avgConfidence).toBeGreaterThan(0.4);
    expect(v2.working).toBeGreaterThan(10);
  });
});
