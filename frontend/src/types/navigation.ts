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
  baseline_hsv: {
    name: string;
    samples_evaluated: number;
    iou: number;
    precision: number;
    recall: number;
    f1_score: number;
    mean_latency_ms: number;
    fps: number;
    description: string;
  };
  ai_segmentation: {
    name: string;
    samples_evaluated: number;
    mean_iou: number;
    pixel_accuracy: number;
    macro_precision: number;
    macro_recall: number;
    macro_f1: number;
    mean_latency_ms: number;
    fps: number;
    description: string;
  };
  per_class_metrics: {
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
