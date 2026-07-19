import { useRef } from 'react';
import { useAnalysisStore } from '../store/analysisStore';
import { FaUpload, FaPlay } from 'react-icons/fa6';
import { motion } from 'framer-motion';
import toast from 'react-hot-toast';

interface VideoUploadProps {
  onAnalyze: () => void;
  isAnalyzing: boolean;
  hasResults: boolean;
}

export default function VideoUpload({ onAnalyze, isAnalyzing, hasResults }: VideoUploadProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const { currentVideo, setCurrentVideo, setUploadedVideoPath, setFirstFrameData, setSelectedROI } = useAnalysisStore();

  const resetSelectionFlow = () => {
    setUploadedVideoPath(null);
    setFirstFrameData(null);
    setSelectedROI(null);
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    // Validate file type
    if (!file.type.startsWith('video/')) {
      toast.error('Please select a valid video file');
      return;
    }

    // Validate file size (max 500MB)
    if (file.size > 500 * 1024 * 1024) {
      toast.error('File size must be less than 500MB');
      return;
    }

    setCurrentVideo(file);
    resetSelectionFlow();
    toast.success(`Video loaded: ${file.name}`);
  };

  const handleDragDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();

    const file = e.dataTransfer.files?.[0];
    if (!file) return;

    if (!file.type.startsWith('video/')) {
      toast.error('Please drop a valid video file');
      return;
    }

    setCurrentVideo(file);
    resetSelectionFlow();
    toast.success(`Video loaded: ${file.name}`);
  };

  return (
    <div className="space-y-6">
      {/* Upload Area */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.3 }}
        onDragOver={(e) => e.preventDefault()}
        onDrop={handleDragDrop}
        className="p-12 border-2 border-dashed border-slate-600 rounded-xl bg-slate-800/30 hover:bg-slate-800/50 hover:border-slate-500 transition-all cursor-pointer group"
        onClick={() => fileInputRef.current?.click()}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept="video/*"
          onChange={handleFileChange}
          className="hidden"
        />

        <div className="text-center">
          <div className="inline-block p-4 bg-blue-500/10 rounded-lg mb-4 group-hover:bg-blue-500/20 transition">
            <FaUpload className="w-8 h-8 text-blue-400" />
          </div>
          <h3 className="text-xl font-semibold text-white mb-2">Upload Video</h3>
          <p className="text-slate-400 mb-4">
            Drag and drop your video or click to browse
          </p>
          <p className="text-sm text-slate-500">
            Supported formats: MP4, WebM, AVI (Max 500MB)
          </p>
        </div>
      </motion.div>

      {/* Current Video Info */}
      {currentVideo && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="p-6 bg-slate-800/50 border border-slate-700 rounded-xl"
        >
          <div className="flex items-center justify-between">
            <div>
              <h4 className="font-semibold text-white">{currentVideo.name}</h4>
              <p className="text-sm text-slate-400 mt-1">
                Size: {(currentVideo.size / (1024 * 1024)).toFixed(2)} MB
              </p>
            </div>
            <div className="text-right">
              <button
                onClick={() => {
                  setCurrentVideo(null);
                  resetSelectionFlow();
                }}
                className="text-xs text-red-400 hover:text-red-300 px-3 py-1 bg-red-500/10 rounded border border-red-500/30 hover:border-red-500/50 transition"
              >
                Clear
              </button>
            </div>
          </div>
        </motion.div>
      )}

      {/* Analysis Button */}
      <button
        onClick={onAnalyze}
        disabled={!currentVideo || isAnalyzing}
        className={`w-full py-4 rounded-xl font-semibold flex items-center justify-center gap-2 transition-all ${
          isAnalyzing || !currentVideo
            ? 'bg-slate-700 text-slate-400 cursor-not-allowed'
            : 'bg-gradient-to-r from-blue-500 to-purple-600 text-white hover:shadow-lg hover:shadow-blue-500/50'
        }`}
      >
        <FaPlay className="w-5 h-5" />
        {isAnalyzing ? 'Analyzing...' : 'Analyze Video'}
      </button>

      {hasResults && (
        <div className="rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-300">
          Report is ready. Open the Report tab to view total and working-time summary.
        </div>
      )}
    </div>
  );
}
