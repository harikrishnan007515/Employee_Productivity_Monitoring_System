import axios from 'axios';
import type { AxiosInstance } from 'axios';

interface AnalysisResult {
  frame_id: number;
  state: string;
  confidence: number;
  action: string;
  timestamp: number;
  reason?: string;
}

interface VideoAnalysisResponse {
  status: string;
  video_file: string;
  frames_processed: number;
  results: AnalysisResult[];
  summary: {
    working_time: number;
    idle_time: number;
    absent_time: number;
    avg_confidence: number;
    low_conf_frames: number;
    anomalies: number;
  };
}

interface FirstFrameResponse {
  video_path: string;
  width: number;
  height: number;
  image_base64: string;
  mime_type: string;
}

interface ROISelection {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

interface DeploymentReport {
  status: string;
  version: string;
  deployment_date?: string;
  improvements_deployed: string[];
  key_metrics: {
    confidence_improvement: string;
    low_confidence_reduction: string;
    anomaly_reduction: string;
    false_positive_reduction: string;
    temporal_stability: string;
  };
}

class APIClient {
  private axiosInstance: AxiosInstance;
  private baseURL: string;

  constructor(baseURL: string = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000') {
    this.baseURL = baseURL;
    this.axiosInstance = axios.create({
      baseURL: this.baseURL,
      headers: {
        'Content-Type': 'application/json',
      },
    });
  }

  async uploadVideo(file: File): Promise<{ video_id: string; message: string }> {
    const formData = new FormData();
    formData.append('file', file);

    const response = await axios.post(`${this.baseURL}/api/upload-video`, formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
    return response.data;
  }

  async analyzeVideo(videoPath: string): Promise<VideoAnalysisResponse> {
    const response = await this.axiosInstance.post('/api/analyze-video', {
      video_path: videoPath,
    });
    return response.data;
  }

  async getFirstFrame(videoPath: string): Promise<FirstFrameResponse> {
    const response = await this.axiosInstance.post('/api/video-first-frame', {
      video_path: videoPath,
    });
    return response.data;
  }

  async analyzeVideoWithROI(videoPath: string, roi: ROISelection): Promise<VideoAnalysisResponse> {
    const response = await this.axiosInstance.post('/api/analyze-video', {
      video_path: videoPath,
      roi_x1: roi.x1,
      roi_y1: roi.y1,
      roi_x2: roi.x2,
      roi_y2: roi.y2,
    });
    return response.data;
  }

  async getDeploymentReport(): Promise<DeploymentReport> {
    const response = await this.axiosInstance.get('/api/deployment-report');
    return response.data;
  }

  async getImprovementPlan(): Promise<Record<string, unknown>> {
    const response = await this.axiosInstance.get('/api/improvement-plan');
    return response.data;
  }

  async getAnalysisResults(videoId: string): Promise<VideoAnalysisResponse> {
    const response = await this.axiosInstance.get(`/api/results/${videoId}`);
    return response.data;
  }

  async generateReport(videoId: string): Promise<{ message: string; report_path: string }> {
    const response = await this.axiosInstance.post(`/api/generate-report/${videoId}`);
    return response.data;
  }
}

export default new APIClient();
export type { AnalysisResult, VideoAnalysisResponse, DeploymentReport, ROISelection, FirstFrameResponse };
