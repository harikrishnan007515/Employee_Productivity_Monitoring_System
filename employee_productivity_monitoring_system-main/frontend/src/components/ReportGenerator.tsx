import { useMemo, useState } from 'react';
import type { VideoAnalysisResponse } from '../api/client';
import { FaDownload, FaFileLines } from 'react-icons/fa6';
import { motion } from 'framer-motion';
import toast from 'react-hot-toast';

interface ReportGeneratorProps {
  results: VideoAnalysisResponse;
}

interface TimeSummary {
  totalSeconds: number;
  workingSeconds: number;
  idleSeconds: number;
  nonWorkingSeconds: number;
}

function formatDuration(seconds: number): string {
  const safe = Math.max(0, Math.floor(seconds));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  return `${String(hrs).padStart(2, '0')}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function getVideoDurationSeconds(results: VideoAnalysisResponse): number {
  if (results.results.length > 1) {
    const first = results.results[0]?.timestamp ?? 0;
    const last = results.results[results.results.length - 1]?.timestamp ?? 0;
    if (last > first) {
      return (last - first) / 1000;
    }
  }

  const fallbackFps = 30;
  return results.frames_processed / fallbackFps;
}

export default function ReportGenerator({ results }: ReportGeneratorProps) {
  const [isGenerating, setIsGenerating] = useState(false);

  const summary = useMemo<TimeSummary>(() => {
    const totalFrames = Math.max(results.frames_processed, 1);
    const totalSeconds = getVideoDurationSeconds(results);

    const workingRatio = results.summary.working_time / totalFrames;
    const idleRatio = results.summary.idle_time / totalFrames;
    const nonWorkingRatio = (results.summary.idle_time + results.summary.absent_time) / totalFrames;

    return {
      totalSeconds,
      workingSeconds: totalSeconds * workingRatio,
      idleSeconds: totalSeconds * idleRatio,
      nonWorkingSeconds: totalSeconds * nonWorkingRatio,
    };
  }, [results]);

  const buildReportContent = () => {
    const totalFrames = Math.max(results.frames_processed, 1);
    const workingPct = (results.summary.working_time / totalFrames) * 100;
    const nonWorkingPct = ((results.summary.idle_time + results.summary.absent_time) / totalFrames) * 100;
    const idlePct = (results.summary.idle_time / totalFrames) * 100;

    return `EMPLOYEE TIME REPORT
Generated: ${new Date().toLocaleString()}
Video: ${results.video_file}

TOTAL TIME: ${formatDuration(summary.totalSeconds)}
WORKING HOURS: ${formatDuration(summary.workingSeconds)} (${workingPct.toFixed(1)}%)
NON-WORKING HOURS: ${formatDuration(summary.nonWorkingSeconds)} (${nonWorkingPct.toFixed(1)}%)
IDLE TIME: ${formatDuration(summary.idleSeconds)} (${idlePct.toFixed(1)}%)
`;
  };

  const downloadReport = async () => {
    setIsGenerating(true);
    try {
      await new Promise((resolve) => setTimeout(resolve, 600));
      const reportContent = buildReportContent();
      const blob = new Blob([reportContent], { type: 'text/plain' });
      const url = window.URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = url;
      link.download = `time-report-${Date.now()}.txt`;
      link.click();
      window.URL.revokeObjectURL(url);
      toast.success('Time report downloaded');
    } catch (error) {
      toast.error('Failed to download report');
      console.error(error);
    } finally {
      setIsGenerating(false);
    }
  };

  const totalFrames = Math.max(results.frames_processed, 1);
  const workingPct = (results.summary.working_time / totalFrames) * 100;
  const nonWorkingPct = ((results.summary.idle_time + results.summary.absent_time) / totalFrames) * 100;
  const idlePct = (results.summary.idle_time / totalFrames) * 100;

  return (
    <div className="space-y-6">
      <motion.div
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        className="p-6 bg-slate-800/40 border border-slate-700 rounded-xl"
      >
        <div className="flex items-center gap-3 mb-2">
          <FaFileLines className="w-5 h-5 text-blue-400" />
          <h2 className="text-2xl font-bold text-white">Video Time Report</h2>
        </div>
        <p className="text-slate-400 text-sm">Only essential time metrics are shown below.</p>
      </motion.div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
        <TimeCard label="Total Time" value={formatDuration(summary.totalSeconds)} subtitle="100%" />
        <TimeCard label="Working Hours" value={formatDuration(summary.workingSeconds)} subtitle={`${workingPct.toFixed(1)}%`} />
        <TimeCard label="Non-Working Hours" value={formatDuration(summary.nonWorkingSeconds)} subtitle={`${nonWorkingPct.toFixed(1)}%`} />
        <TimeCard label="Idle Time" value={formatDuration(summary.idleSeconds)} subtitle={`${idlePct.toFixed(1)}%`} />
      </div>

      <motion.button
        initial={{ opacity: 0, y: 12 }}
        animate={{ opacity: 1, y: 0 }}
        onClick={downloadReport}
        disabled={isGenerating}
        className={`w-full py-4 rounded-xl font-semibold flex items-center justify-center gap-2 transition-all ${
          isGenerating
            ? 'bg-slate-700 text-slate-400 cursor-not-allowed'
            : 'bg-gradient-to-r from-blue-500 to-cyan-600 text-white hover:shadow-lg hover:shadow-blue-500/40'
        }`}
      >
        <FaDownload className="w-5 h-5" />
        {isGenerating ? 'Preparing report...' : 'Download Time Report'}
      </motion.button>
    </div>
  );
}

interface TimeCardProps {
  label: string;
  value: string;
  subtitle: string;
}

function TimeCard({ label, value, subtitle }: TimeCardProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      className="p-5 rounded-xl border border-slate-700 bg-slate-800/30"
    >
      <p className="text-sm text-slate-400 mb-2">{label}</p>
      <p className="text-2xl font-bold text-white">{value}</p>
      <p className="text-sm text-cyan-300 mt-1">{subtitle}</p>
    </motion.div>
  );
}
