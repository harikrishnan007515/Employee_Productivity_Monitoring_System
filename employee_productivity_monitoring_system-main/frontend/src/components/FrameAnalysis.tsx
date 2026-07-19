import { useState } from 'react';
import type { VideoAnalysisResponse } from '../api/client';
import { FaPlay, FaChevronLeft, FaChevronRight } from 'react-icons/fa6';
import { motion } from 'framer-motion';

interface FrameAnalysisProps {
  results: VideoAnalysisResponse;
}

export default function FrameAnalysis({ results }: FrameAnalysisProps) {
  const [selectedFrameIndex, setSelectedFrameIndex] = useState(0);
  const [filterState, setFilterState] = useState<string | null>(null);

  const frames = results.results;
  const filteredFrames = filterState
    ? frames.filter((f) => f.state === filterState)
    : frames;
  const maxIndex = Math.max(filteredFrames.length - 1, 0);
  const currentIndex = Math.min(selectedFrameIndex, maxIndex);

  const currentFrame = filteredFrames[currentIndex];
  const stateColors: Record<string, string> = {
    WORKING: 'bg-green-500/20 border-green-500/50 text-green-400',
    IDLE: 'bg-yellow-500/20 border-yellow-500/50 text-yellow-400',
    ABSENT: 'bg-red-500/20 border-red-500/50 text-red-400',
  };

  const confidenceScore = currentFrame?.confidence ?? 0;
  const confidenceColor =
    confidenceScore > 0.7
      ? 'text-green-400'
      : confidenceScore > 0.4
      ? 'text-yellow-400'
      : 'text-red-400';

  const getConfidenceBar = (confidence: number) => {
    return (
      <div className="w-full bg-slate-700 rounded-full h-2">
        <div
          className={`h-2 rounded-full transition-all ${
            confidence > 0.7 ? 'bg-green-500' : confidence > 0.4 ? 'bg-yellow-500' : 'bg-red-500'
          }`}
          style={{ width: `${confidence * 100}%` }}
        />
      </div>
    );
  };

  return (
    <div className="space-y-6">
      {/* Header */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="p-6 bg-gradient-to-r from-purple-500/10 to-pink-600/10 border border-purple-500/30 rounded-xl"
      >
        <div className="flex items-center gap-3 mb-3">
          <FaPlay className="w-5 h-5 text-purple-400" />
          <h2 className="text-2xl font-bold text-white">Frame-by-Frame Analysis</h2>
        </div>
        <p className="text-slate-400">
          Detailed view of each frame with state predictions, confidence scores, and detected actions
        </p>
      </motion.div>

      {/* State Filter */}
      <div className="flex gap-2">
        <button
          onClick={() => setFilterState(null)}
          className={`px-4 py-2 rounded-lg transition ${
            filterState === null
              ? 'bg-blue-500 text-white'
              : 'bg-slate-700 text-slate-300 hover:bg-slate-600'
          }`}
        >
          All Frames ({frames.length})
        </button>
        <button
          onClick={() => setFilterState('WORKING')}
          className={`px-4 py-2 rounded-lg transition flex items-center gap-2 ${
            filterState === 'WORKING'
              ? 'bg-green-500 text-white'
              : 'bg-slate-700 text-slate-300 hover:bg-slate-600'
          }`}
        >
          <span className="w-2 h-2 bg-green-400 rounded-full" />
          Working ({frames.filter((f) => f.state === 'WORKING').length})
        </button>
        <button
          onClick={() => setFilterState('IDLE')}
          className={`px-4 py-2 rounded-lg transition flex items-center gap-2 ${
            filterState === 'IDLE'
              ? 'bg-yellow-500 text-white'
              : 'bg-slate-700 text-slate-300 hover:bg-slate-600'
          }`}
        >
          <span className="w-2 h-2 bg-yellow-400 rounded-full" />
          Idle ({frames.filter((f) => f.state === 'IDLE').length})
        </button>
        <button
          onClick={() => setFilterState('ABSENT')}
          className={`px-4 py-2 rounded-lg transition flex items-center gap-2 ${
            filterState === 'ABSENT'
              ? 'bg-red-500 text-white'
              : 'bg-slate-700 text-slate-300 hover:bg-slate-600'
          }`}
        >
          <span className="w-2 h-2 bg-red-400 rounded-full" />
          Absent ({frames.filter((f) => f.state === 'ABSENT').length})
        </button>
      </div>

      {/* Frame Details */}
      {currentFrame && (
        <motion.div
          key={selectedFrameIndex}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: 0.2 }}
          className="grid grid-cols-1 md:grid-cols-3 gap-6"
        >
          {/* Main Frame Info */}
          <div className="md:col-span-2 space-y-4">
            {/* Frame Header */}
            <div className="p-6 bg-slate-800/30 border border-slate-700 rounded-xl">
              <div className="flex items-center justify-between mb-4">
                <span className="text-sm text-slate-400">Frame #{currentFrame.frame_id}</span>
                <span className="text-xs text-slate-500">
                  Timestamp: {(currentFrame.timestamp / 1000).toFixed(2)}s
                </span>
              </div>

              <div className="space-y-4">
                {/* State Badge */}
                <div>
                  <span className="text-xs text-slate-400 mb-2 block">State</span>
                  <span className={`inline-block px-4 py-2 rounded-lg border ${
                    stateColors[currentFrame.state] || 'bg-slate-600 border-slate-500 text-slate-300'
                  }`}>
                    {currentFrame.state}
                  </span>
                </div>

                {/* Confidence Score */}
                <div>
                  <div className="flex justify-between items-center mb-2">
                    <span className="text-xs text-slate-400">Confidence Score</span>
                    <span className={`text-sm font-mono font-semibold ${confidenceColor}`}>
                      {(confidenceScore * 100).toFixed(1)}%
                    </span>
                  </div>
                  {getConfidenceBar(confidenceScore)}
                </div>

                {/* Action Detected */}
                <div>
                  <span className="text-xs text-slate-400 mb-2 block">Action Detected</span>
                  <span className="text-white font-mono">{currentFrame.action}</span>
                </div>

                {/* Reason */}
                {currentFrame.reason && (
                  <div>
                    <span className="text-xs text-slate-400 mb-2 block">Reason</span>
                    <p className="text-sm text-slate-300 bg-slate-900/50 p-3 rounded border border-slate-700">
                      {currentFrame.reason}
                    </p>
                  </div>
                )}
              </div>
            </div>

            {/* v2.0 Improvements Applied */}
            <div className="p-6 bg-gradient-to-r from-green-500/10 to-emerald-500/10 border border-green-500/30 rounded-xl">
              <h4 className="text-sm font-semibold text-green-300 mb-3">✨ v2.0 Improvements Applied</h4>
              <ul className="space-y-2 text-xs text-slate-300">
                <li className="flex items-center gap-2">
                  <span className="w-1.5 h-1.5 bg-green-400 rounded-full" />
                  Confidence filtering: {confidenceScore > 0.4 ? '✓' : '✗'} (threshold: 0.40)
                </li>
                <li className="flex items-center gap-2">
                  <span className="w-1.5 h-1.5 bg-green-400 rounded-full" />
                  Ensemble voting: Combined HAR + Motion detection
                </li>
                <li className="flex items-center gap-2">
                  <span className="w-1.5 h-1.5 bg-green-400 rounded-full" />
                  Temporal smoothing: 30-frame exponential weighting applied
                </li>
              </ul>
            </div>
          </div>

          {/* Frame Confidence Distribution */}
          <div className="p-6 bg-slate-800/30 border border-slate-700 rounded-xl">
            <h4 className="text-sm font-semibold text-white mb-4">Confidence Distribution</h4>
            <div className="space-y-3">
              {['WORKING', 'IDLE', 'ABSENT'].map((state) => {
                const stateFrames = frames.filter((f) => f.state === state);
                const avgConf =
                  stateFrames.length > 0
                    ? stateFrames.reduce((sum, f) => sum + f.confidence, 0) / stateFrames.length
                    : 0;
                return (
                  <div key={state}>
                    <div className="flex justify-between items-center mb-1">
                      <span className="text-xs text-slate-400">{state}</span>
                      <span className="text-xs text-slate-300">
                        {(avgConf * 100).toFixed(0)}%
                      </span>
                    </div>
                    {getConfidenceBar(avgConf)}
                  </div>
                );
              })}
            </div>
          </div>
        </motion.div>
      )}

      {/* Navigation */}
      <div className="flex items-center justify-between p-4 bg-slate-800/30 border border-slate-700 rounded-xl">
        <button
          onClick={() => setSelectedFrameIndex(Math.max(0, currentIndex - 1))}
          disabled={currentIndex === 0}
          className="p-2 rounded-lg hover:bg-slate-700 disabled:opacity-50 disabled:cursor-not-allowed transition"
        >
          <FaChevronLeft className="w-5 h-5" />
        </button>

        <div className="text-center">
          <span className="text-sm text-slate-300">
            Frame {currentIndex + 1} of {filteredFrames.length}
          </span>
          <input
            type="range"
            min="0"
            max={Math.max(0, filteredFrames.length - 1)}
            value={currentIndex}
            onChange={(e) => setSelectedFrameIndex(parseInt(e.target.value))}
            className="w-64 mt-2 cursor-pointer"
          />
        </div>

        <button
          onClick={() => setSelectedFrameIndex(Math.min(maxIndex, currentIndex + 1))}
          disabled={currentIndex === maxIndex}
          className="p-2 rounded-lg hover:bg-slate-700 disabled:opacity-50 disabled:cursor-not-allowed transition"
        >
          <FaChevronRight className="w-5 h-5" />
        </button>
      </div>
    </div>
  );
}
