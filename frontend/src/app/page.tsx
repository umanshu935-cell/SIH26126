"use client";

import React, { useState, useEffect, useRef } from "react";
import {
  Compass,
  Eye,
  Layers,
  ShieldAlert,
  Cpu,
  Video,
  FileText,
  BarChart3,
  CheckCircle2,
  AlertTriangle,
  Play,
  Download,
  Info,
  Sliders,
  Car
} from "lucide-react";

import {
  ImageJobResponse,
  SampleImage,
  VideoJobStatus,
  BenchmarkMetrics,
  NavigationState
} from "@/types/navigation";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL ||
  (process.env.NODE_ENV === "development" ? "http://localhost:8000" : "");
const IS_API_CONFIGURED = Boolean(API_BASE);
const MAX_IMAGE_SIZE_MB = 15;
const MAX_VIDEO_SIZE_MB = 100;

interface SystemHealth {
  status?: string;
  hardware?: {
    cpu_cores?: number;
  };
  model?: {
    weights_loaded?: boolean;
    integrity_verified?: boolean;
    error?: string;
  };
}

type LayerKey =
  | "hud_overlay"
  | "original_image"
  | "segmentation_mask"
  | "segmentation_overlay"
  | "traversability_map"
  | "obstacle_map";

export default function Home() {
  const [activeTab, setActiveTab] = useState<"image" | "video" | "benchmark" | "policy">("image");
  const [systemHealth, setSystemHealth] = useState<SystemHealth | null>(null);
  const [healthCheckState, setHealthCheckState] = useState<"checking" | "online" | "degraded" | "offline">(
    IS_API_CONFIGURED ? "checking" : "offline"
  );
  const [samples, setSamples] = useState<SampleImage[]>([]);

  // Image Analysis State
  const [selectedSample, setSelectedSample] = useState<SampleImage | null>(null);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  const [activeLayer, setActiveLayer] = useState<LayerKey>("hud_overlay");
  const [imageResult, setImageResult] = useState<ImageJobResponse | null>(null);
  const [isAnalyzingImage, setIsAnalyzingImage] = useState(false);
  const [imageError, setImageError] = useState<string | null>(null);

  // Video Analysis State
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [maxFrames, setMaxFrames] = useState(100);
  const [videoJob, setVideoJob] = useState<VideoJobStatus | null>(null);
  const [isProcessingVideo, setIsProcessingVideo] = useState(false);
  const [videoError, setVideoError] = useState<string | null>(null);
  const pollIntervalRef = useRef<NodeJS.Timeout | null>(null);

  // Benchmark State
  const [benchmarkData, setBenchmarkData] = useState<BenchmarkMetrics | null>(null);

  // Fetch initial health, samples, and benchmark
  useEffect(() => {
    if (!IS_API_CONFIGURED) return;
    let cancelled = false;

    const loadInitial = async () => {
      try {
        const [healthRes, samplesRes, benchRes] = await Promise.all([
          fetch(`${API_BASE}/api/v1/health`).catch(() => null),
          fetch(`${API_BASE}/api/v1/samples`).catch(() => null),
          fetch(`${API_BASE}/api/v1/benchmark/summary`).catch(() => null),
        ]);

        if (cancelled) return;

        if (healthRes && (healthRes.ok || healthRes.status === 503)) {
          const healthJson: SystemHealth = await healthRes.json();
          setSystemHealth(healthJson);
          if (healthRes.ok && healthJson.status === "online" && healthJson.model?.weights_loaded) {
            setHealthCheckState("online");
          } else {
            setHealthCheckState("degraded");
          }
        } else {
          setSystemHealth(null);
          setHealthCheckState("offline");
        }
        if (samplesRes?.ok) {
          const data = await samplesRes.json();
          setSamples(data.samples || []);
          if (data.samples && data.samples.length > 0) {
            setSelectedSample(data.samples[0]);
          }
        }
        if (benchRes?.ok) {
          setBenchmarkData(await benchRes.json());
        }
      } catch (err) {
        console.warn("Initial API fetch error:", err);
        if (!cancelled) {
          setHealthCheckState("offline");
        }
      }
    };

    void loadInitial();

    return () => {
      cancelled = true;
      if (pollIntervalRef.current) clearInterval(pollIntervalRef.current);
    };
  }, []);

  // Image Upload & Analysis Handlers
  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      const ext = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
      if (![".png", ".jpg", ".jpeg"].includes(ext)) {
        setImageError("Unsupported image format. Allowed: .png, .jpg, .jpeg");
        return;
      }
      if (file.size > MAX_IMAGE_SIZE_MB * 1024 * 1024) {
        setImageError(`Image exceeds maximum allowed size of ${MAX_IMAGE_SIZE_MB} MB.`);
        return;
      }
      setUploadedFile(file);
      setSelectedSample(null);
      setImageError(null);
      const reader = new FileReader();
      reader.onload = () => setImagePreview(reader.result as string);
      reader.readAsDataURL(file);
    }
  };

  const handleSelectSample = (sample: SampleImage) => {
    setSelectedSample(sample);
    setUploadedFile(null);
    setImagePreview(null);
    setImageError(null);
  };

  const runImageAnalysis = async () => {
    setIsAnalyzingImage(true);
    setImageError(null);
    try {
      const formData = new FormData();
      if (uploadedFile) {
        formData.append("file", uploadedFile);
      } else if (selectedSample) {
        formData.append("sample_path", selectedSample.image_path);
      } else {
        throw new Error("Select an authentic sample image or upload a custom image.");
      }

      const res = await fetch(`${API_BASE}/api/v1/jobs/image`, {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const errJson = await res.json();
        throw new Error(errJson.detail || "Image analysis failed.");
      }

      const data: ImageJobResponse = await res.json();
      setImageResult(data);
    } catch (err: unknown) {
      setImageError(err instanceof Error ? err.message : "Failed to process image.");
    } finally {
      setIsAnalyzingImage(false);
    }
  };

  // Video Job Handlers
  const startVideoJob = async () => {
    if (!videoFile) {
      setVideoError("Please select a genuine outdoor video file (.mp4 or .avi) before submitting.");
      return;
    }

    setIsProcessingVideo(true);
    setVideoError(null);
    setVideoJob(null);

    try {
      const formData = new FormData();
      formData.append("file", videoFile);
      formData.append("max_frames", maxFrames.toString());

      const res = await fetch(`${API_BASE}/api/v1/jobs/video`, {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || "Failed to start video processing.");
      }

      const jobInit = await res.json();
      const jobId = jobInit.job_id;

      // Start polling status
      pollIntervalRef.current = setInterval(async () => {
        try {
          const statusRes = await fetch(`${API_BASE}/api/v1/jobs/${jobId}`);
          if (statusRes.ok) {
            const statusData: VideoJobStatus = await statusRes.json();
            setVideoJob(statusData);

            if (statusData.status === "completed" || statusData.status === "failed") {
              if (pollIntervalRef.current) clearInterval(pollIntervalRef.current);
              setIsProcessingVideo(false);
            }
          }
        } catch (pollErr) {
          console.error("Polling error:", pollErr);
        }
      }, 1500);
    } catch (err: unknown) {
      setVideoError(err instanceof Error ? err.message : "Failed to initiate video job.");
      setIsProcessingVideo(false);
    }
  };

  // Helper State Badge Color
  const getStateBadge = (state?: NavigationState) => {
    switch (state) {
      case "PATH_CLEAR":
        return {
          bg: "bg-emerald-500/20 text-emerald-400 border-emerald-500/50",
          icon: <CheckCircle2 className="w-4 h-4 text-emerald-400" />,
          label: "PATH CLEAR",
        };
      case "PATH_PARTIALLY_BLOCKED":
        return {
          bg: "bg-yellow-500/20 text-yellow-300 border-yellow-500/50",
          icon: <AlertTriangle className="w-4 h-4 text-yellow-300" />,
          label: "PARTIALLY BLOCKED",
        };
      case "PATH_BLOCKED":
        return {
          bg: "bg-red-500/20 text-red-400 border-red-500/50",
          icon: <ShieldAlert className="w-4 h-4 text-red-400" />,
          label: "PATH BLOCKED",
        };
      case "NO_SUITABLE_PATH":
        return {
          bg: "bg-orange-500/20 text-orange-400 border-orange-500/50",
          icon: <AlertTriangle className="w-4 h-4 text-orange-400" />,
          label: "NO SUITABLE PATH",
        };
      case "LOW_CONFIDENCE":
        return {
          bg: "bg-purple-500/20 text-purple-300 border-purple-500/50",
          icon: <AlertTriangle className="w-4 h-4 text-purple-300" />,
          label: "LOW CONFIDENCE",
        };
      default:
        return {
          bg: "bg-gray-500/20 text-gray-400 border-gray-500/50",
          icon: <Info className="w-4 h-4 text-gray-400" />,
          label: state || "STANDBY",
        };
    }
  };

  return (
    <div className="min-h-screen bg-neutral-950 text-neutral-100 font-sans flex flex-col">
      {/* Top Autonomous Navigation Header */}
      <header className="border-b border-neutral-800 bg-neutral-900/60 backdrop-blur-md sticky top-0 z-50 px-6 py-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="p-2.5 bg-emerald-500/10 border border-emerald-500/30 rounded-xl text-emerald-400 shadow-inner">
            <Car className="w-6 h-6 animate-pulse" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-lg font-bold tracking-tight text-white">
                SIH26126 – RGB-Based Vision Autonomous Navigation
              </h1>
              <span className="text-xs px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 font-mono">
                RUGD 25-Class
              </span>
            </div>
            <p className="text-xs text-neutral-400">
              Rural & Unstructured Environment Semantic Segmentation & Free-Space Corridor Estimation
            </p>
          </div>
        </div>

        {/* System Hardware Status */}
        <div className="flex items-center gap-4 text-xs font-mono">
          <div className="flex items-center gap-2 bg-neutral-800/80 px-3 py-1.5 rounded-lg border border-neutral-700">
            <Cpu className="w-3.5 h-3.5 text-sky-400" />
            <span className="text-neutral-400">CPU Cores:</span>
            <span className="text-white font-bold">{systemHealth?.hardware?.cpu_cores ?? "—"}</span>
          </div>
          <div className="flex items-center gap-2 bg-neutral-800/80 px-3 py-1.5 rounded-lg border border-neutral-700">
            <Layers className={`w-3.5 h-3.5 ${healthCheckState === "degraded" ? "text-amber-400" : healthCheckState === "offline" ? "text-red-400" : "text-emerald-400"}`} />
            <span className="text-neutral-400">Model:</span>
            <span className={`font-bold ${healthCheckState === "degraded" ? "text-amber-300" : healthCheckState === "offline" ? "text-red-300" : "text-emerald-300"}`}>
              {healthCheckState === "degraded"
                ? "Unavailable"
                : healthCheckState === "offline"
                ? "Unreachable"
                : "LRASPP-MobileNetV3"}
            </span>
          </div>
          <div
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg border ${
              healthCheckState === "online"
                ? "bg-emerald-500/10 border-emerald-500/30"
                : healthCheckState === "degraded"
                ? "bg-amber-500/10 border-amber-500/30"
                : healthCheckState === "offline"
                ? "bg-red-500/10 border-red-500/30"
                : "bg-neutral-800/80 border-neutral-700"
            }`}
          >
            <span
              className={`w-2 h-2 rounded-full ${
                healthCheckState === "online"
                  ? "bg-emerald-400 animate-ping"
                  : healthCheckState === "degraded"
                  ? "bg-amber-400"
                  : healthCheckState === "offline"
                  ? "bg-red-400"
                  : "bg-neutral-400 animate-pulse"
              }`}
            ></span>
            <span
              className={
                healthCheckState === "online"
                  ? "text-emerald-300"
                  : healthCheckState === "degraded"
                  ? "text-amber-300"
                  : healthCheckState === "offline"
                  ? "text-red-300"
                  : "text-neutral-300"
              }
            >
              {healthCheckState === "online"
                ? "Live API (Model Verified)"
                : healthCheckState === "degraded"
                ? "API Degraded (Model Offline)"
                : healthCheckState === "offline"
                ? "API Offline"
                : "Checking API..."}
            </span>
          </div>
        </div>
      </header>

      {/* Navigation Tabs Bar */}
      <nav className="bg-neutral-900 border-b border-neutral-800 px-6 flex space-x-2">
        <button
          onClick={() => setActiveTab("image")}
          className={`flex items-center gap-2 py-3 px-4 text-sm font-medium border-b-2 transition-colors ${
            activeTab === "image"
              ? "border-emerald-500 text-emerald-400 bg-emerald-500/5"
              : "border-transparent text-neutral-400 hover:text-neutral-200"
          }`}
        >
          <Eye className="w-4 h-4" />
          Live Visual Analysis
        </button>
        <button
          onClick={() => setActiveTab("video")}
          className={`flex items-center gap-2 py-3 px-4 text-sm font-medium border-b-2 transition-colors ${
            activeTab === "video"
              ? "border-emerald-500 text-emerald-400 bg-emerald-500/5"
              : "border-transparent text-neutral-400 hover:text-neutral-200"
          }`}
        >
          <Video className="w-4 h-4" />
          Video Stream Processing
        </button>
        <button
          onClick={() => setActiveTab("benchmark")}
          className={`flex items-center gap-2 py-3 px-4 text-sm font-medium border-b-2 transition-colors ${
            activeTab === "benchmark"
              ? "border-emerald-500 text-emerald-400 bg-emerald-500/5"
              : "border-transparent text-neutral-400 hover:text-neutral-200"
          }`}
        >
          <BarChart3 className="w-4 h-4" />
          Model Benchmark & Evaluation
        </button>
        <button
          onClick={() => setActiveTab("policy")}
          className={`flex items-center gap-2 py-3 px-4 text-sm font-medium border-b-2 transition-colors ${
            activeTab === "policy"
              ? "border-emerald-500 text-emerald-400 bg-emerald-500/5"
              : "border-transparent text-neutral-400 hover:text-neutral-200"
          }`}
        >
          <Sliders className="w-4 h-4" />
          Traversability Policy & Constraints
        </button>
      </nav>

      {/* Main Content Body */}
      <main className="flex-1 p-6 max-w-7xl mx-auto w-full">
        {!IS_API_CONFIGURED && (
          <div className="mb-6 p-4 bg-red-500/10 border border-red-500/40 rounded-xl text-xs text-red-300 flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-red-400 flex-shrink-0 mt-0.5" />
            <div>
              <div className="font-bold text-red-200 mb-1">Backend API URL Not Configured</div>
              <div>
                Set the <code className="font-mono bg-neutral-900 px-1.5 py-0.5 rounded">NEXT_PUBLIC_API_URL</code> environment variable in your production deployment to connect to the FastAPI inference server.
              </div>
            </div>
          </div>
        )}
        {IS_API_CONFIGURED && healthCheckState === "degraded" && (
          <div className="mb-6 p-4 bg-amber-500/10 border border-amber-500/40 rounded-xl text-xs text-amber-300 flex items-start gap-3">
            <AlertTriangle className="w-5 h-5 text-amber-400 flex-shrink-0 mt-0.5" />
            <div>
              <div className="font-bold text-amber-200 mb-1">Backend Degraded: Trained Model Unavailable</div>
              <div>
                {systemHealth?.model?.error || "The inference server is reachable, but trained model weights failed loading or SHA256 verification."}
              </div>
            </div>
          </div>
        )}
        {/* ================= TAB 1: LIVE IMAGE ANALYSIS ================= */}
        {activeTab === "image" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* Left Controls & Sample Picker (4 cols) */}
            <div className="lg:col-span-4 space-y-5">
              {/* Authentic Dataset Sample Picker */}
              <div className="bg-neutral-900 border border-neutral-800 rounded-xl p-4 shadow-sm">
                <h3 className="text-sm font-semibold text-white mb-2 flex items-center gap-2">
                  <Compass className="w-4 h-4 text-emerald-400" />
                  Authentic RUGD Test Samples
                </h3>
                <p className="text-xs text-neutral-400 mb-3">
                  Select a genuine recorded outdoor test frame from the isolated RUGD benchmark:
                </p>

                <div className="grid grid-cols-2 gap-2">
                  {samples.map((s) => (
                    <button
                      key={s.sample_id}
                      onClick={() => handleSelectSample(s)}
                      className={`text-left p-2 rounded-lg border text-xs transition-all ${
                        selectedSample?.sample_id === s.sample_id
                          ? "border-emerald-500 bg-emerald-500/10 text-emerald-300 font-semibold"
                          : "border-neutral-800 bg-neutral-950/60 text-neutral-400 hover:border-neutral-700"
                      }`}
                    >
                      <div className="font-mono text-white capitalize">{s.sequence}</div>
                      <div className="text-[10px] text-neutral-500 uppercase">{s.split} sequence</div>
                    </button>
                  ))}
                </div>
              </div>

              {/* Upload Custom Image Option */}
              <div className="bg-neutral-900 border border-neutral-800 rounded-xl p-4 shadow-sm">
                <h3 className="text-sm font-semibold text-white mb-2 flex items-center gap-2">
                  <FileText className="w-4 h-4 text-sky-400" />
                  Upload Custom Outdoor Image
                </h3>
                <label className="border-2 border-dashed border-neutral-800 hover:border-neutral-700 rounded-lg p-4 text-center cursor-pointer flex flex-col items-center justify-center transition-colors">
                  <span className="text-xs text-neutral-400 mb-1">Click to select genuine photo (PNG / JPG / JPEG)</span>
                  <span className="text-[10px] text-neutral-500">Max size: {MAX_IMAGE_SIZE_MB} MB</span>
                  <input
                    type="file"
                    accept=".png,.jpg,.jpeg"
                    onChange={handleFileUpload}
                    className="hidden"
                  />
                </label>
                {uploadedFile && (
                  <div className="mt-2 text-xs text-sky-400 font-mono truncate">
                    Selected: {uploadedFile.name}
                  </div>
                )}
              </div>

              {/* Action Button */}
              <button
                onClick={runImageAnalysis}
                disabled={
                  isAnalyzingImage ||
                  (!selectedSample && !uploadedFile) ||
                  healthCheckState === "degraded" ||
                  healthCheckState === "offline"
                }
                className="w-full py-3 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white font-semibold text-sm shadow-lg shadow-emerald-900/30 flex items-center justify-center gap-2 transition-all cursor-pointer"
              >
                {isAnalyzingImage ? (
                  <>
                    <div className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin"></div>
                    Inferring 25-Class Segmentation...
                  </>
                ) : (
                  <>
                    <Play className="w-4 h-4 fill-white" />
                    Analyze Navigation Scene
                  </>
                )}
              </button>

              {imageError && (
                <div className="p-3 bg-red-500/10 border border-red-500/30 rounded-lg text-xs text-red-400 flex items-start gap-2">
                  <AlertTriangle className="w-4 h-4 flex-shrink-0 mt-0.5" />
                  <span>{imageError}</span>
                </div>
              )}

              {/* Class Legend Preview */}
              <div className="bg-neutral-900 border border-neutral-800 rounded-xl p-4">
                <h4 className="text-xs font-semibold uppercase tracking-wider text-neutral-400 mb-2">
                  Key Traversability Legend
                </h4>
                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div className="flex items-center gap-2">
                    <span className="w-3 h-3 rounded-sm bg-[#2ECC71]"></span>
                    <span className="text-neutral-300">Traversable Road</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-3 h-3 rounded-sm bg-[#F1C40F]"></span>
                    <span className="text-neutral-300">Conditional Grass</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-3 h-3 rounded-sm bg-[#E74C3C]"></span>
                    <span className="text-neutral-300">Obstacle / Tree</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-3 h-3 rounded-sm bg-[#34495E]"></span>
                    <span className="text-neutral-300">Sky / Void</span>
                  </div>
                </div>
              </div>
            </div>

            {/* Right Display Area: Visuals & Telemetry HUD (8 cols) */}
            <div className="lg:col-span-8 space-y-4">
              {/* Layer Selection Buttons */}
              <div className="bg-neutral-900 border border-neutral-800 rounded-xl p-2 flex flex-wrap gap-1.5 text-xs">
                {(
                  [
                    { id: "hud_overlay", label: "Autonomous HUD" },
                    { id: "original_image", label: "Raw RGB Input" },
                    { id: "segmentation_mask", label: "25-Class Mask" },
                    { id: "segmentation_overlay", label: "Semantic Overlay" },
                    { id: "traversability_map", label: "Traversability Map" },
                    { id: "obstacle_map", label: "Obstacle Contours" },
                  ] as { id: LayerKey; label: string }[]
                ).map((l) => (
                  <button
                    key={l.id}
                    onClick={() => setActiveLayer(l.id)}
                    className={`px-3 py-1.5 rounded-lg font-medium transition-all ${
                      activeLayer === l.id
                        ? "bg-emerald-500/20 text-emerald-400 border border-emerald-500/40"
                        : "text-neutral-400 hover:text-white border border-transparent"
                    }`}
                  >
                    {l.label}
                  </button>
                ))}
              </div>

              {/* Main Image Frame Display */}
              <div className="relative bg-neutral-950 border border-neutral-800 rounded-xl overflow-hidden min-h-[380px] flex items-center justify-center shadow-inner">
                {imageResult ? (
                  <img
                    src={imageResult.visuals[activeLayer]}
                    alt="Scene Analysis Output"
                    className="w-full h-auto max-h-[520px] object-contain"
                  />
                ) : imagePreview ? (
                  <img
                    src={imagePreview}
                    alt="Preview"
                    className="w-full h-auto max-h-[520px] object-contain opacity-80"
                  />
                ) : (
                  <div className="text-center p-8 text-neutral-500">
                    <Layers className="w-12 h-12 mx-auto mb-3 opacity-30 text-emerald-400" />
                    <p className="text-sm font-medium text-neutral-400">No Image Analysis Active</p>
                    <p className="text-xs text-neutral-500 mt-1">
                      Pick an authentic RUGD test sample or upload a photo and click &ldquo;Analyze Navigation Scene&rdquo;.
                    </p>
                  </div>
                )}
              </div>

              {/* Real-Time Navigation Telemetry Cards */}
              {imageResult && (
                <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                  {/* Card 1: Navigation State */}
                  <div className="bg-neutral-900 border border-neutral-800 p-3 rounded-xl">
                    <div className="text-[11px] uppercase tracking-wider text-neutral-400 font-mono mb-1">
                      Decision State
                    </div>
                    {(() => {
                      const badge = getStateBadge(imageResult.navigation.state);
                      return (
                        <div className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-xs font-bold ${badge.bg}`}>
                          {badge.icon}
                          {badge.label}
                        </div>
                      );
                    })()}
                    <div className="text-[10px] text-neutral-400 mt-1 line-clamp-1">
                      {imageResult.navigation.status_reason}
                    </div>
                  </div>

                  {/* Card 2: Steering Heading */}
                  <div className="bg-neutral-900 border border-neutral-800 p-3 rounded-xl">
                    <div className="text-[11px] uppercase tracking-wider text-neutral-400 font-mono mb-1">
                      Steering Heading
                    </div>
                    <div className="flex items-center gap-2">
                      <Compass
                        className="w-5 h-5 text-emerald-400 transition-transform duration-300"
                        style={{ transform: `rotate(${imageResult.navigation.heading_degrees}deg)` }}
                      />
                      <span className="text-lg font-bold text-white font-mono">
                        {imageResult.navigation.heading_degrees > 0 ? "+" : ""}
                        {imageResult.navigation.heading_degrees}°
                      </span>
                    </div>
                    <div className="text-[10px] text-neutral-400 font-mono mt-0.5">
                      Target: {imageResult.navigation.turn_direction}
                    </div>
                  </div>

                  {/* Card 3: Free-Space Corridor */}
                  <div className="bg-neutral-900 border border-neutral-800 p-3 rounded-xl">
                    <div className="text-[11px] uppercase tracking-wider text-neutral-400 font-mono mb-1">
                      Corridor Width
                    </div>
                    <div className="text-lg font-bold text-white font-mono">
                      {imageResult.navigation.min_corridor_width_px} px
                    </div>
                    <div className="text-[10px] text-neutral-400 font-mono mt-0.5">
                      Area: {imageResult.navigation.corridor_area_pixels.toLocaleString()} px²
                    </div>
                  </div>

                  {/* Card 4: Inference Latency & FPS */}
                  <div className="bg-neutral-900 border border-neutral-800 p-3 rounded-xl">
                    <div className="text-[11px] uppercase tracking-wider text-neutral-400 font-mono mb-1">
                      CPU Inference
                    </div>
                    <div className="text-lg font-bold text-emerald-400 font-mono">
                      {imageResult.latency_ms} ms
                    </div>
                    <div className="text-[10px] text-neutral-400 font-mono mt-0.5">
                      {imageResult.fps} FPS ({systemHealth?.hardware?.cpu_cores ?? "—"} Cores)
                    </div>
                  </div>
                </div>
              )}

              {/* Class Distribution Breakdown */}
              {imageResult && (
                <div className="bg-neutral-900 border border-neutral-800 rounded-xl p-4">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-neutral-400 mb-3 flex items-center justify-between">
                    <span>Scene Semantic Composition (25 RUGD Classes)</span>
                    <span className="font-mono text-neutral-500">
                      Mean Confidence: {(imageResult.navigation.mean_confidence * 100).toFixed(1)}%
                    </span>
                  </h4>
                  <div className="space-y-2">
                    {imageResult.class_distribution.slice(0, 5).map((cls) => (
                      <div key={cls.class_id} className="text-xs">
                        <div className="flex justify-between mb-1">
                          <span className="flex items-center gap-1.5 font-medium text-neutral-300 capitalize">
                            <span
                              className="w-2.5 h-2.5 rounded-full"
                              style={{ backgroundColor: `rgb(${cls.color_rgb.join(",")})` }}
                            ></span>
                            {cls.class_name}
                          </span>
                          <span className="font-mono text-neutral-400">
                            {cls.percentage}% ({cls.pixel_count.toLocaleString()} px)
                          </span>
                        </div>
                        <div className="w-full bg-neutral-800 h-1.5 rounded-full overflow-hidden">
                          <div
                            className="h-full rounded-full transition-all duration-500"
                            style={{
                              width: `${cls.percentage}%`,
                              backgroundColor: `rgb(${cls.color_rgb.join(",")})`,
                            }}
                          ></div>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* ================= TAB 2: VIDEO STREAM PROCESSING ================= */}
        {activeTab === "video" && (
          <div className="max-w-4xl mx-auto space-y-6">
            <div className="bg-neutral-900 border border-neutral-800 rounded-xl p-6">
              <h3 className="text-base font-semibold text-white mb-2 flex items-center gap-2">
                <Video className="w-5 h-5 text-emerald-400" />
                Authentic Off-Road Video Stream Processing
              </h3>
              <p className="text-xs text-neutral-400 mb-4">
                Upload a genuine outdoor video file recorded with an RGB camera. The pipeline extracts sequential frames, performs 25-class segmentation, computes temporal corridor smoothing, tracks bottlenecks, and exports an annotated HUD MP4 video with frame-by-frame telemetry logs.
              </p>

              {/* Render Free Tier Resource Guard Notice */}
              <div className="mb-5 p-3.5 bg-amber-500/10 border border-amber-500/30 rounded-xl text-xs text-amber-200/90 flex items-start gap-2.5">
                <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0 mt-0.5" />
                <div>
                  <span className="font-semibold text-amber-300">Render Free Tier Resource Guard (512 MB RAM & Ephemeral Disk):</span>{" "}
                  Video jobs reuse the loaded model, allow only <strong>one active job at a time</strong> (HTTP 429 when busy), and are strictly capped at <strong>1–100 frames</strong> to prevent OOM termination. Generated video/CSV artifacts use ephemeral container storage and do not persist across Render Free restarts or idle spin-downs.
                </div>
              </div>

              {/* File Upload — genuine video required */}
              <div className="mb-5 p-4 border border-dashed border-neutral-700 rounded-xl bg-neutral-950/50">
                <p className="text-xs font-semibold text-white mb-2 flex items-center gap-2">
                  <FileText className="w-4 h-4 text-sky-400" />
                  Upload Genuine Outdoor Video
                </p>
                <p className="text-[11px] text-neutral-500 mb-3">
                  Provide authentic MP4, AVI, MOV, or MKV footage recorded in an outdoor environment. Synthetic or generated video files are not supported.
                </p>
                <input
                  type="file"
                  accept=".mp4,.avi,.mov,.mkv"
                  onChange={(e) => {
                    const selected = e.target.files?.[0] || null;
                    if (selected) {
                      const ext = selected.name.slice(selected.name.lastIndexOf(".")).toLowerCase();
                      if (![".mp4", ".avi", ".mov", ".mkv"].includes(ext)) {
                        setVideoError("Unsupported video format. Allowed: .mp4, .avi, .mov, .mkv");
                        setVideoFile(null);
                        return;
                      }
                      if (selected.size > MAX_VIDEO_SIZE_MB * 1024 * 1024) {
                        setVideoError(`Video exceeds maximum allowed size of ${MAX_VIDEO_SIZE_MB} MB.`);
                        setVideoFile(null);
                        return;
                      }
                    }
                    setVideoFile(selected);
                    setVideoError(null);
                  }}
                  className="block w-full text-xs text-neutral-400 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:text-xs file:font-semibold file:bg-neutral-800 file:text-white hover:file:bg-neutral-700 cursor-pointer"
                />
                {videoFile ? (
                  <p className="text-xs text-sky-400 font-mono mt-2">✓ Selected: {videoFile.name} ({(videoFile.size / (1024 * 1024)).toFixed(1)} MB)</p>
                ) : (
                  <p className="text-[11px] text-neutral-500 mt-2">No file selected. Allowed: .mp4, .avi, .mov, .mkv (Max size: {MAX_VIDEO_SIZE_MB} MB).</p>
                )}
              </div>

              {/* Slider for Frame Count */}
              <div className="mb-6">
                <div className="flex justify-between text-xs mb-2">
                  <span className="text-neutral-400">Frame Limit (Free Tier Max: 100):</span>
                  <span className="font-mono text-emerald-400 font-bold">{maxFrames} frames</span>
                </div>
                <input
                  type="range"
                  min="10"
                  max="100"
                  step="10"
                  value={maxFrames}
                  onChange={(e) => setMaxFrames(Math.min(100, Number(e.target.value)))}
                  className="w-full h-1.5 bg-neutral-800 rounded-lg appearance-none cursor-pointer accent-emerald-500"
                />
              </div>

              {/* Start Button */}
              <button
                onClick={startVideoJob}
                disabled={
                  isProcessingVideo ||
                  !videoFile ||
                  healthCheckState === "degraded" ||
                  healthCheckState === "offline"
                }
                className="w-full py-3 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white font-semibold text-sm shadow-lg shadow-emerald-900/30 flex items-center justify-center gap-2 cursor-pointer transition-all"
              >
                {isProcessingVideo ? (
                  <>
                    <div className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin"></div>
                    Processing Video Frames on CPU...
                  </>
                ) : (
                  <>
                    <Play className="w-4 h-4 fill-white" />
                    Start Video Navigation Job
                  </>
                )}
              </button>

              {videoError && (
                <div className="mt-4 p-3 bg-red-500/10 border border-red-500/30 rounded-lg text-xs text-red-400">
                  {videoError}
                </div>
              )}
            </div>

            {/* Live Progress Card */}
            {videoJob && (
              <div className="bg-neutral-900 border border-neutral-800 rounded-xl p-5 space-y-4">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span className="text-xs uppercase font-mono text-neutral-400">Job Status:</span>
                    <span className="text-xs font-bold text-white font-mono uppercase bg-neutral-800 px-2 py-0.5 rounded">
                      {videoJob.status}
                    </span>
                  </div>
                  <span className="text-xs font-mono text-emerald-400 font-bold">
                    {videoJob.progress_percent}%
                  </span>
                </div>

                <div className="w-full bg-neutral-800 h-2 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-emerald-500 rounded-full transition-all duration-300"
                    style={{ width: `${videoJob.progress_percent}%` }}
                  ></div>
                </div>

                <div className="grid grid-cols-3 gap-3 text-center text-xs font-mono">
                  <div className="bg-neutral-950 p-2 rounded-lg border border-neutral-800">
                    <div className="text-[10px] text-neutral-500">Processed</div>
                    <div className="font-bold text-white">
                      {videoJob.processed_frames} / {videoJob.total_frames}
                    </div>
                  </div>
                  <div className="bg-neutral-950 p-2 rounded-lg border border-neutral-800">
                    <div className="text-[10px] text-neutral-500">Speed</div>
                    <div className="font-bold text-emerald-400">{videoJob.current_fps} FPS</div>
                  </div>
                  <div className="bg-neutral-950 p-2 rounded-lg border border-neutral-800">
                    <div className="text-[10px] text-neutral-500">Engine</div>
                    <div className="font-bold text-neutral-300">{systemHealth?.hardware?.cpu_cores ?? "—"} CPU Cores</div>
                  </div>
                </div>

                {/* Job Completed Downloads */}
                {videoJob.status === "completed" && (
                  <div className="pt-3 border-t border-neutral-800 flex flex-wrap gap-3">
                    {videoJob.video_url && (
                      <a
                        href={`${API_BASE}${videoJob.video_url}`}
                        target="_blank"
                        rel="noreferrer"
                        className="flex-1 py-2 px-3 bg-emerald-600 hover:bg-emerald-500 text-white font-semibold text-xs rounded-lg flex items-center justify-center gap-2 shadow"
                      >
                        <Download className="w-3.5 h-3.5" />
                        Download Annotated MP4 Video
                      </a>
                    )}
                    {videoJob.log_url && (
                      <a
                        href={`${API_BASE}${videoJob.log_url}`}
                        target="_blank"
                        rel="noreferrer"
                        className="py-2 px-4 bg-neutral-800 hover:bg-neutral-700 text-neutral-200 text-xs rounded-lg flex items-center justify-center gap-2"
                      >
                        <FileText className="w-3.5 h-3.5" />
                        Download Telemetry CSV
                      </a>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* ================= TAB 3: BENCHMARK & EVALUATION ================= */}
        {activeTab === "benchmark" && (
          <div className="max-w-5xl mx-auto space-y-6">
            <div className="bg-neutral-900 border border-neutral-800 rounded-xl p-6">
              <h3 className="text-base font-semibold text-white mb-2 flex items-center gap-2">
                <BarChart3 className="w-5 h-5 text-emerald-400" />
                Experimental Benchmark: Colour-Threshold Baseline vs AI Semantic Segmentation
              </h3>
              <p className="text-xs text-neutral-400 mb-6">
                Objective evaluation performed on authentic RUGD rural dataset sequences. Demonstrates the empirical superiority of deep neural semantic understanding over traditional colour heuristics.
              </p>

              {/* Side-by-Side Metric Cards */}
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-6">
                {/* Baseline Card */}
                <div className="bg-neutral-950 border border-neutral-800 rounded-xl p-4">
                  <div className="flex items-center justify-between mb-3">
                    <span className="text-xs font-bold text-neutral-400 uppercase font-mono">
                      Traditional Baseline
                    </span>
                    <span className="text-[10px] px-2 py-0.5 rounded bg-neutral-800 text-neutral-400 font-mono">
                      HSV + Bottom ROI
                    </span>
                  </div>
                  <div className="text-xl font-bold text-white mb-1">
                    {benchmarkData?.baseline_hsv?.iou != null ? (benchmarkData.baseline_hsv.iou * 100).toFixed(2) + "%" : "N/A"}
                    <span className="text-xs font-normal text-neutral-400 ml-1">Path IoU</span>
                  </div>

                  <div className="grid grid-cols-3 gap-2 mt-4 text-xs font-mono border-t border-neutral-800 pt-3">
                    <div>
                      <div className="text-[10px] text-neutral-500">Precision</div>
                      <div className="font-bold text-neutral-200">
                        {benchmarkData?.baseline_hsv?.precision != null ? (benchmarkData.baseline_hsv.precision * 100).toFixed(1) + "%" : "N/A"}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-neutral-500">Recall</div>
                      <div className="font-bold text-neutral-200">
                        {benchmarkData?.baseline_hsv?.recall != null ? (benchmarkData.baseline_hsv.recall * 100).toFixed(1) + "%" : "N/A"}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-neutral-500">F1-Score</div>
                      <div className="font-bold text-neutral-200">
                        {benchmarkData?.baseline_hsv?.f1_score != null ? (benchmarkData.baseline_hsv.f1_score * 100).toFixed(1) + "%" : "N/A"}
                      </div>
                    </div>
                  </div>
                  <p className="text-[11px] text-neutral-500 mt-3">
                    High false positives caused by grass shadows, tree trunks, and foliage having similar hue/saturation values to dirt roads.
                  </p>
                </div>

                {/* AI Deep Learning Card */}
                <div className="bg-emerald-950/20 border border-emerald-500/30 rounded-xl p-4">
                  <div className="flex items-center justify-between mb-3">
                    <span className="text-xs font-bold text-emerald-400 uppercase font-mono">
                      AI Deep Learning
                    </span>
                    <span className="text-[10px] px-2 py-0.5 rounded bg-emerald-500/20 text-emerald-300 font-mono border border-emerald-500/30">
                      LRASPP MobileNetV3 (25 Classes)
                    </span>
                  </div>
                  <div className="text-xl font-bold text-white mb-1">
                    {benchmarkData?.ai_segmentation?.pixel_accuracy != null ? (benchmarkData.ai_segmentation.pixel_accuracy * 100).toFixed(2) + "%" : "N/A"}
                    <span className="text-xs font-normal text-neutral-400 ml-1">Overall Pixel Accuracy</span>
                  </div>

                  <div className="grid grid-cols-3 gap-2 mt-4 text-xs font-mono border-t border-emerald-500/20 pt-3">
                    <div>
                      <div className="text-[10px] text-neutral-400">Mean IoU</div>
                      <div className="font-bold text-emerald-300">
                        {benchmarkData?.ai_segmentation?.mean_iou != null ? (benchmarkData.ai_segmentation.mean_iou * 100).toFixed(1) + "%" : "N/A"}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-neutral-400">CPU Latency</div>
                      <div className="font-bold text-emerald-300">
                        {benchmarkData?.ai_segmentation?.latency_ms != null ? benchmarkData.ai_segmentation.latency_ms + " ms" : "N/A"}
                      </div>
                    </div>
                    <div>
                      <div className="text-[10px] text-neutral-400">Processing Rate</div>
                      <div className="font-bold text-emerald-300">
                        {benchmarkData?.ai_segmentation?.fps != null ? benchmarkData.ai_segmentation.fps + " FPS" : "N/A"}
                      </div>
                    </div>
                  </div>
                  <p className="text-[11px] text-emerald-400/80 mt-3">
                    Learns multi-scale contextual features across all 25 rural categories, distinguishing trees, skies, and roads regardless of lighting.
                  </p>
                </div>
              </div>

              {/* Apples-to-Apples Binary Traversability Comparison (Validation Split, 733 images) */}
              {benchmarkData?.binary_traversability_comparison && (
                <div className="mt-6 bg-neutral-950 border border-neutral-800 rounded-xl p-4">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-neutral-300 mb-1">
                    Apples-to-Apples Binary Traversability Comparison ({benchmarkData.binary_traversability_comparison.split ?? "validation"})
                  </h4>
                  <p className="text-[11px] text-neutral-500 mb-3">
                    Both models evaluated on the same {benchmarkData.binary_traversability_comparison.baseline_samples ?? "733"}-image validation split for binary traversable ground (Dirt, Asphalt, Concrete).
                  </p>
                  <div className="grid grid-cols-2 md:grid-cols-4 gap-3 text-xs font-mono">
                    <div className="bg-neutral-900 p-3 rounded-lg border border-neutral-800">
                      <div className="text-[10px] text-neutral-500">HSV Binary IoU</div>
                      <div className="font-bold text-neutral-200">
                        {benchmarkData.binary_traversability_comparison.baseline_iou != null
                          ? (benchmarkData.binary_traversability_comparison.baseline_iou * 100).toFixed(2) + "%"
                          : "N/A"}
                      </div>
                    </div>
                    <div className="bg-neutral-900 p-3 rounded-lg border border-emerald-500/30">
                      <div className="text-[10px] text-emerald-400">AI Binary IoU</div>
                      <div className="font-bold text-emerald-300">
                        {benchmarkData.binary_traversability_comparison.ai_traversability_iou != null
                          ? (benchmarkData.binary_traversability_comparison.ai_traversability_iou * 100).toFixed(2) + "%"
                          : "N/A"}
                      </div>
                    </div>
                    <div className="bg-neutral-900 p-3 rounded-lg border border-neutral-800">
                      <div className="text-[10px] text-neutral-500">HSV Binary F1</div>
                      <div className="font-bold text-neutral-200">
                        {benchmarkData.binary_traversability_comparison.baseline_f1 != null
                          ? (benchmarkData.binary_traversability_comparison.baseline_f1 * 100).toFixed(2) + "%"
                          : "N/A"}
                      </div>
                    </div>
                    <div className="bg-neutral-900 p-3 rounded-lg border border-emerald-500/30">
                      <div className="text-[10px] text-emerald-400">AI Binary F1</div>
                      <div className="font-bold text-emerald-300">
                        {benchmarkData.binary_traversability_comparison.ai_traversability_f1 != null
                          ? (benchmarkData.binary_traversability_comparison.ai_traversability_f1 * 100).toFixed(2) + "%"
                          : "N/A"}
                      </div>
                    </div>
                  </div>
                </div>
              )}

              {/* Per Class Performance Table */}
              {benchmarkData?.per_class_metrics && (
                <div className="mt-6">
                  <h4 className="text-xs font-semibold uppercase tracking-wider text-neutral-400 mb-3">
                    Per-Class Performance on Isolated Test Sequences (creek, park-1, trail-7, trail-13)
                  </h4>
                  <div className="overflow-x-auto border border-neutral-800 rounded-xl">
                    <table className="w-full text-left text-xs font-mono">
                      <thead className="bg-neutral-950 text-neutral-400 border-b border-neutral-800">
                        <tr>
                          <th className="p-3">ID</th>
                          <th className="p-3">Class Name</th>
                          <th className="p-3">GT Pixels</th>
                          <th className="p-3">IoU</th>
                          <th className="p-3">Precision</th>
                          <th className="p-3">Recall</th>
                          <th className="p-3">F1-Score</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-neutral-800/60">
                        {benchmarkData.per_class_metrics.map((row) => (
                          <tr key={row.class_id} className="hover:bg-neutral-800/30">
                            <td className="p-3 text-neutral-500">{row.class_id}</td>
                            <td className="p-3 font-semibold text-white capitalize">{row.class_name}</td>
                            <td className="p-3 text-neutral-400">{row.ground_truth_pixels.toLocaleString()}</td>
                            <td className="p-3 text-emerald-400 font-bold">{(row.iou * 100).toFixed(1)}%</td>
                            <td className="p-3 text-neutral-300">{(row.precision * 100).toFixed(1)}%</td>
                            <td className="p-3 text-neutral-300">{(row.recall * 100).toFixed(1)}%</td>
                            <td className="p-3 text-neutral-300">{(row.f1_score * 100).toFixed(1)}%</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {/* ================= TAB 4: POLICY & CONSTRAINTS ================= */}
        {activeTab === "policy" && (
          <div className="max-w-4xl mx-auto space-y-6">
            {/* Traversability Matrix */}
            <div className="bg-neutral-900 border border-neutral-800 rounded-xl p-6">
              <h3 className="text-base font-semibold text-white mb-2 flex items-center gap-2">
                <Sliders className="w-5 h-5 text-emerald-400" />
                4-Tier Traversability Policy
              </h3>
              <p className="text-xs text-neutral-400 mb-5">
                The autonomous navigation engine maps 25 semantic categories into operational cost tiers. This decouples perception from planning without falsely claiming physical vehicle safety.
              </p>

              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="bg-neutral-950 p-4 rounded-xl border border-emerald-500/30">
                  <div className="flex items-center gap-2 mb-2">
                    <span className="w-3 h-3 rounded-full bg-emerald-400"></span>
                    <h4 className="text-xs font-bold text-emerald-400 uppercase font-mono">
                      Tier 1: Traversable (Cost: 0.0)
                    </h4>
                  </div>
                  <p className="text-xs text-neutral-300 font-medium mb-1">
                    Dirt (1), Asphalt (10), Concrete (23)
                  </p>
                  <p className="text-[11px] text-neutral-500">
                    Primary ground surfaces capable of supporting autonomous traversal under clear visibility.
                  </p>
                </div>

                <div className="bg-neutral-950 p-4 rounded-xl border border-yellow-500/30">
                  <div className="flex items-center gap-2 mb-2">
                    <span className="w-3 h-3 rounded-full bg-yellow-400"></span>
                    <h4 className="text-xs font-bold text-yellow-400 uppercase font-mono">
                      Tier 2: Conditional (Cost: 0.4)
                    </h4>
                  </div>
                  <p className="text-xs text-neutral-300 font-medium mb-1">
                    Sand (2), Grass (3), Gravel (11), Mulch (13), Rock-bed (14), Bridge (22)
                  </p>
                  <p className="text-[11px] text-neutral-500">
                    Variable friction surfaces. Traversed with caution when no primary path is available.
                  </p>
                </div>

                <div className="bg-neutral-950 p-4 rounded-xl border border-red-500/30">
                  <div className="flex items-center gap-2 mb-2">
                    <span className="w-3 h-3 rounded-full bg-red-400"></span>
                    <h4 className="text-xs font-bold text-red-400 uppercase font-mono">
                      Tier 3: Obstacle (Cost: 1.0)
                    </h4>
                  </div>
                  <p className="text-xs text-neutral-300 font-medium mb-1">
                    Tree (4), Pole (5), Water (6), Vehicle (8), Object (9), Building (12), Log (15), Bicycle (16), Person (17), Fence (18), Bush (19), Sign (20), Rock (21), Picnic-table (24)
                  </p>
                  <p className="text-[11px] text-neutral-500">
                    Strict collision and immersion hazards. Triggers path avoidance or emergency stop.
                  </p>
                </div>

                <div className="bg-neutral-950 p-4 rounded-xl border border-neutral-700">
                  <div className="flex items-center gap-2 mb-2">
                    <span className="w-3 h-3 rounded-full bg-slate-500"></span>
                    <h4 className="text-xs font-bold text-neutral-400 uppercase font-mono">
                      Tier 4: Ignored / Background
                    </h4>
                  </div>
                  <p className="text-xs text-neutral-300 font-medium mb-1">
                    Void (0), Sky (7)
                  </p>
                  <p className="text-[11px] text-neutral-500">
                    Non-ground pixels masked from corridor searches.
                  </p>
                </div>
              </div>
            </div>

            {/* Non-Negotiable System Constraints & Safety Notice */}
            <div className="bg-neutral-900 border border-neutral-800 rounded-xl p-6">
              <h3 className="text-base font-semibold text-white mb-2 flex items-center gap-2">
                <ShieldAlert className="w-5 h-5 text-amber-400" />
                Non-Negotiable System Constraints & Safety Disclosure
              </h3>
              <div className="space-y-3 text-xs text-neutral-300 leading-relaxed">
                <p>
                  <strong className="text-white">Purely Vision-Based:</strong> Operates entirely on monocular RGB visual input. No LiDAR, GPS coordinates, or depth cameras are required.
                </p>
                <p>
                  <strong className="text-white">Software Navigation Estimation:</strong> This application is a visual analysis and navigation estimation system. It does not physically actuate vehicle controls (throttle, steering, brakes) or claim that visually clear regions are physically load-bearing.
                </p>
                <p>
                  <strong className="text-white">Authentic Dataset Integrity:</strong> Trained and benchmarked exclusively on genuine outdoor video and imagery from the RUGD dataset. No synthetic, AI-generated, or simulated images are used.
                </p>
                <p>
                  <strong className="text-white">RUGD Dataset Provenance:</strong> The RUGD dataset was published by Wigness et al. (IEEE/RSJ IROS 2019: &ldquo;A RUGD Dataset for Autonomous Navigation and Visual Perception in Unstructured Outdoor Environments&rdquo;). Refer to <span className="font-mono text-emerald-400">rugd.vision</span> for official access terms. Raw dataset files are not redistributed in this deployment.
                </p>
              </div>
            </div>
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="border-t border-neutral-800 py-4 px-6 text-center text-xs text-neutral-500 font-mono">
        SIH26126 Autonomous Vision System • RUGD 25-Class Semantic Segmentation • Production Deployment on Vercel
      </footer>
    </div>
  );
}
