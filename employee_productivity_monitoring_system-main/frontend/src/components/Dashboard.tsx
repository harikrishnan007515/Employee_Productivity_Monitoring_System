import { useState } from 'react';
import { useAnalysisStore } from '../store/analysisStore';
import APIClient from '../api/client';
import { FaUpload, FaFileLines } from 'react-icons/fa6';
import { motion } from 'framer-motion';
import toast from 'react-hot-toast';
import VideoUpload from './VideoUpload';
import ReportGenerator from './ReportGenerator.tsx';
import RoiSelector from './RoiSelector';

interface TabType {
  id: string;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}

const tabs: TabType[] = [
  { id: 'upload', label: 'Upload & Analyze', icon: FaUpload },
  { id: 'report', label: 'Report', icon: FaFileLines },
];

export default function Dashboard() {
  const [activeTab, setActiveTab] = useState('upload');
  const {
    currentVideo,
    analysisResults,
    isAnalyzing,
    uploadedVideoPath,
    firstFrameData,
    selectedROI,
    setIsAnalyzing,
    setAnalysisResults,
    setUploadedVideoPath,
    setFirstFrameData,
    setSelectedROI,
  } = useAnalysisStore();

  const handleAnalyze = async () => {
    if (!currentVideo) {
      toast.error('Please upload a video first');
      return;
    }

    setIsAnalyzing(true);
    try {
      let videoPath = uploadedVideoPath;
      if (!videoPath) {
        const uploadResponse = await APIClient.uploadVideo(currentVideo);
        videoPath = uploadResponse.video_id;
        setUploadedVideoPath(videoPath);
        toast.success('Video uploaded. Select ROI on frame 1.');
      }

      if (!firstFrameData && videoPath) {
        const frame = await APIClient.getFirstFrame(videoPath);
        setFirstFrameData({
          videoPath: frame.video_path,
          width: frame.width,
          height: frame.height,
          imageUrl: `data:${frame.mime_type};base64,${frame.image_base64}`,
        });
      }

      if (!selectedROI) {
        toast.error('Please select target ROI before analysis');
        return;
      }

      if (!videoPath) {
        toast.error('Video upload failed. Please retry.');
        return;
      }

      const analysisResponse = await APIClient.analyzeVideoWithROI(videoPath, selectedROI);
      setAnalysisResults(analysisResponse);
      toast.success('Video analyzed successfully!');
      setActiveTab('report');
    } catch (error) {
      toast.error('Failed to analyze video');
      console.error(error);
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-slate-800 to-slate-900">
      {/* Header */}
      <div className="sticky top-0 z-40 backdrop-blur-md bg-slate-900/80 border-b border-slate-700">
        <div className="max-w-7xl mx-auto px-4 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 bg-gradient-to-br from-blue-500 to-purple-600 rounded-lg flex items-center justify-center">
                <span className="text-white font-bold text-lg">EMS</span>
              </div>
              <h1 className="text-2xl font-bold text-white">Employee Monitoring Report</h1>
            </div>
            <div className="flex items-center gap-2 px-4 py-2 bg-green-500/10 border border-green-500/30 rounded-lg">
              <div className="w-2 h-2 bg-green-500 rounded-full animate-pulse" />
              <span className="text-sm text-green-400">Live</span>
            </div>
          </div>
          <p className="text-slate-400 text-sm mt-2">Upload a video and view only essential working-time reports.</p>
        </div>
      </div>

      {/* Navigation Tabs */}
      <div className="max-w-7xl mx-auto px-4 mt-8">
        <div className="grid grid-cols-2 gap-2 p-2 bg-slate-800/50 rounded-xl backdrop-blur border border-slate-700">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`py-3 px-4 rounded-lg font-medium transition-all duration-200 flex items-center justify-center gap-2 ${
                  activeTab === tab.id
                    ? 'bg-gradient-to-r from-blue-500 to-purple-600 text-white shadow-lg'
                    : 'text-slate-300 hover:bg-slate-700/50'
                }`}
              >
                <Icon className="w-4 h-4" />
                <span className="hidden sm:inline">{tab.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Content */}
      <div className="max-w-7xl mx-auto px-4 py-8">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.3 }}
          key={activeTab}
        >
          {activeTab === 'upload' && (
            <div className="space-y-6">
              <VideoUpload onAnalyze={handleAnalyze} isAnalyzing={isAnalyzing} hasResults={!!analysisResults} />
              {firstFrameData && (
                <RoiSelector
                  imageUrl={firstFrameData.imageUrl}
                  imageWidth={firstFrameData.width}
                  imageHeight={firstFrameData.height}
                  initialROI={selectedROI}
                  onConfirm={(roi) => {
                    setSelectedROI(roi);
                    toast.success('ROI selected. Click Analyze to process selected person only.');
                  }}
                />
              )}
            </div>
          )}
          {activeTab === 'report' && analysisResults && (
            <ReportGenerator results={analysisResults} />
          )}
          {activeTab !== 'upload' && !analysisResults && (
            <div className="text-center py-12">
              <p className="text-slate-400">Please upload and analyze a video first</p>
            </div>
          )}
        </motion.div>
      </div>
    </div>
  );
}
