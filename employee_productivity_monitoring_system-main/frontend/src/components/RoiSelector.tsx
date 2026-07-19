import { useMemo, useRef, useState } from 'react';
import { motion } from 'framer-motion';

interface ROISelection {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

interface RoiSelectorProps {
  imageUrl: string;
  imageWidth: number;
  imageHeight: number;
  onConfirm: (roi: ROISelection) => void;
  initialROI?: ROISelection | null;
}

export default function RoiSelector({
  imageUrl,
  imageWidth,
  imageHeight,
  onConfirm,
  initialROI,
}: RoiSelectorProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const imageRef = useRef<HTMLImageElement>(null);
  const pointerIdRef = useRef<number | null>(null);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [dragCurrent, setDragCurrent] = useState<{ x: number; y: number } | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [selectedRect, setSelectedRect] = useState<ROISelection | null>(null);
  const [zoom, setZoom] = useState(1);

  const activeRect = useMemo(() => {
    if (isDragging && dragStart && dragCurrent) {
      return {
        x1: Math.min(dragStart.x, dragCurrent.x),
        y1: Math.min(dragStart.y, dragCurrent.y),
        x2: Math.max(dragStart.x, dragCurrent.x),
        y2: Math.max(dragStart.y, dragCurrent.y),
      };
    }
    return selectedRect || initialROI || null;
  }, [isDragging, dragStart, dragCurrent, selectedRect, initialROI]);

  const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value));

  const toImageCoords = (clientX: number, clientY: number) => {
    const img = imageRef.current;
    if (!img) return null;

    const rect = img.getBoundingClientRect();
    const x = clamp(clientX - rect.left, 0, rect.width);
    const y = clamp(clientY - rect.top, 0, rect.height);

    const scaleX = imageWidth / rect.width;
    const scaleY = imageHeight / rect.height;

    return {
      x: Math.round(x * scaleX),
      y: Math.round(y * scaleY),
    };
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const p = toImageCoords(e.clientX, e.clientY);
    if (!p) return;

    pointerIdRef.current = e.pointerId;
    e.currentTarget.setPointerCapture(e.pointerId);
    setIsDragging(true);
    setSelectedRect(null);
    setDragStart(p);
    setDragCurrent(p);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDragging || !dragStart) return;
    const p = toImageCoords(e.clientX, e.clientY);
    if (!p) return;
    setDragCurrent(p);
  };

  const finalizeDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!isDragging || !dragStart) return;
    const p = toImageCoords(e.clientX, e.clientY);
    const end = p || dragCurrent || dragStart;
    const rect = {
      x1: Math.min(dragStart.x, end.x),
      y1: Math.min(dragStart.y, end.y),
      x2: Math.max(dragStart.x, end.x),
      y2: Math.max(dragStart.y, end.y),
    };

    setSelectedRect(rect);
    setIsDragging(false);
    setDragStart(null);
    setDragCurrent(null);

    if (pointerIdRef.current !== null) {
      try {
        e.currentTarget.releasePointerCapture(pointerIdRef.current);
      } catch {
        // Ignore release errors when pointer capture is already cleared.
      }
      pointerIdRef.current = null;
    }
  };

  const minBoxSize = 12;
  const canConfirm =
    !!activeRect &&
    activeRect.x2 - activeRect.x1 >= minBoxSize &&
    activeRect.y2 - activeRect.y1 >= minBoxSize;

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      className="space-y-4 p-4 bg-slate-800/50 border border-slate-700 rounded-xl"
    >
      <div>
        <h3 className="text-lg font-semibold text-white">Select Target Person (Frame 1)</h3>
        <p className="text-sm text-slate-400">
          Draw a rectangle around only one person. Analysis will track and evaluate this target.
        </p>
      </div>

      <div className="flex items-center justify-between gap-4 text-sm">
        <label className="text-slate-300 flex items-center gap-3">
          Zoom
          <input
            type="range"
            min={0.5}
            max={2}
            step={0.1}
            value={zoom}
            onChange={(e) => setZoom(parseFloat(e.target.value))}
            className="w-40"
          />
          <span className="text-slate-400 w-10">{zoom.toFixed(1)}x</span>
        </label>
        <button
          type="button"
          onClick={() => {
            setDragStart(null);
            setDragCurrent(null);
            setIsDragging(false);
            setSelectedRect(null);
          }}
          className="px-3 py-1 rounded-md border border-slate-600 text-slate-300 hover:bg-slate-700/60"
        >
          Reset Box
        </button>
      </div>

      <div
        ref={containerRef}
        className="relative overflow-auto rounded-lg border border-slate-600 bg-slate-900/70 max-h-[72vh]"
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={finalizeDrag}
        onPointerCancel={finalizeDrag}
      >
        <div className="w-full flex justify-center p-2">
          <img
            ref={imageRef}
            src={imageUrl}
            alt="First frame"
            className="h-auto block cursor-crosshair max-w-none"
            style={{
              width: `${Math.max(320, Math.round(imageWidth * zoom))}px`,
            }}
            draggable={false}
          />
        </div>

        {activeRect && (
          <div
            className="absolute border-2 border-emerald-400 bg-emerald-400/20"
            style={{
              left: imageRef.current
                ? `${imageRef.current.offsetLeft + (activeRect.x1 / imageWidth) * imageRef.current.clientWidth}px`
                : '0px',
              top: imageRef.current
                ? `${imageRef.current.offsetTop + (activeRect.y1 / imageHeight) * imageRef.current.clientHeight}px`
                : '0px',
              width: imageRef.current
                ? `${((activeRect.x2 - activeRect.x1) / imageWidth) * imageRef.current.clientWidth}px`
                : '0px',
              height: imageRef.current
                ? `${((activeRect.y2 - activeRect.y1) / imageHeight) * imageRef.current.clientHeight}px`
                : '0px',
            }}
          />
        )}
      </div>

      <div className="flex items-center justify-between">
        <p className="text-xs text-slate-400">
          ROI size: {activeRect ? `${activeRect.x2 - activeRect.x1} x ${activeRect.y2 - activeRect.y1}` : 'not selected'}
        </p>
        <button
          disabled={!canConfirm}
          onClick={() => {
            if (!activeRect || !canConfirm) return;
            onConfirm(activeRect);
          }}
          className={`px-4 py-2 rounded-lg font-semibold transition ${
            canConfirm
              ? 'bg-emerald-500 text-white hover:bg-emerald-400'
              : 'bg-slate-700 text-slate-400 cursor-not-allowed'
          }`}
        >
          Confirm ROI
        </button>
      </div>
    </motion.div>
  );
}
