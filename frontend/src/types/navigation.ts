export type NavigationState =
  | "PATH_CLEAR"
  | "PATH_PARTIALLY_BLOCKED"
  | "PATH_BLOCKED"
  | "NO_SUITABLE_PATH"
  | "LOW_CONFIDENCE"
  | "INSUFFICIENT_INFORMATION";

export interface DetectedObstacle {
  bbox: [number, number, number, number];
  centroid: [number, number];
  area_pixels: number;
  class_id: number;
  class_name: string;
}

export interface ClassDistributionItem {
  class_id: number;
  class_name: string;
  pixel_count: number;
  percentage: number;
  color_rgb: [number, number, number];
}

export interface ImageJobResponse {
  status: string;
  source: string;
  image_dimensions: [number, number];
  latency_ms: number;
  fps: number;
  navigation: {
    state: NavigationState;
    status_reason: string;
    heading_degrees: number;
    turn_direction: "LEFT" | "RIGHT" | "STRAIGHT";
    waypoints: [number, number][];
    detected_obstacles: DetectedObstacle[];
    corridor_area_pixels: number;
    min_corridor_width_px: number;
    mean_confidence: number;
  };
  class_distribution: ClassDistributionItem[];
  visuals: {
    original_image: string;
    segmentation_mask: string;
    segmentation_overlay: string;
    traversability_map: string;
    obstacle_map: string;
    hud_overlay: string;
  };
}

export interface SampleImage {
  sample_id: string;
  sequence: string;
  split: string;
  image_path: string;
  filename: string;
}

export interface VideoJobStatus {
  job_id: string;
  status: "queued" | "processing" | "completed" | "failed";
  progress_percent: number;
  processed_frames: number;
  total_frames: number;
  current_fps: number;
  created_at: number;
  video_url: string | null;
  log_url: string | null;
  error_message?: string;
  result_summary?: {
    processed_frames: number;
    total_frames: number;
    mean_fps: number;
    duration_sec: number;
  };
}

export interface BenchmarkMetrics {
  status?: "available" | "partial";
  timestamp?: number;
  evaluation_provenance?: string;
  baseline_hsv?: {
    task?: string;
    split?: string;
    iou?: number | null;
    precision?: number | null;
    recall?: number | null;
    f1_score?: number | null;
    latency_ms?: number | null;
    fps?: number | null;
  };
  ai_segmentation?: {
    task?: string;
    split?: string;
    pixel_accuracy?: number | null;
    mean_iou?: number | null;
    macro_precision?: number | null;
    macro_recall?: number | null;
    macro_f1?: number | null;
    latency_ms?: number | null;
    fps?: number | null;
  };
  binary_traversability_comparison?: {
    task?: string;
    split?: string;
    baseline_samples?: number | null;
    ai_samples?: number | null;
    baseline_iou?: number | null;
    ai_traversability_iou?: number | null;
    baseline_precision?: number | null;
    ai_traversability_precision?: number | null;
    baseline_recall?: number | null;
    ai_traversability_recall?: number | null;
    baseline_f1?: number | null;
    ai_traversability_f1?: number | null;
    ai_latency_ms?: number | null;
    ai_fps?: number | null;
  };
  per_class_metrics?: {
    class_id: number;
    class_name: string;
    ground_truth_pixels: number;
    predicted_pixels: number;
    iou: number;
    precision: number;
    recall: number;
    f1_score: number;
  }[];
}
