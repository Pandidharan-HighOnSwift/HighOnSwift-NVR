// Shared types and helpers for the analytics-engine sidecar: its REST API
// (/api/analytics/...) and its live alerts (/ws/alerts), both behind nginx.
import { baseUrl } from "@/api/baseUrl";

export type LogCategory = "person" | "animal" | "face_hidden" | "vehicle_plate";

export type LogEntry = {
  id: number;
  event_id: string;
  category: LogCategory;
  camera: string;
  label: string;
  // the readable sentence, such as "Person detected at cam1 from ..."
  message: string;
  started_at_utc: string;
  ended_at_utc: string;
  // path on Frigate's API, or null when the event has no snapshot
  snapshot_url: string | null;
  metadata_json: string;
};

export type PlateSighting = {
  id: number;
  event_id: string;
  plate: string;
  camera: string;
  vehicle_label: string;
  seen_at_utc: string;
  confidence: number | null;
  raw_text: string | null;
  snapshot_url: string | null;
};

export type JourneyHop = {
  camera: string;
  seen_at_utc: string;
  event_id: string;
  snapshot_url: string | null;
};

export type Journey = {
  person_id: string;
  last_seen_at_utc: string;
  hops: JourneyHop[];
  // "Person #P-001: cam1 (10:14:02) → cam2 (10:15:18)"
  summary: string;
};

// what /ws/alerts sends
export type AlertMessage =
  | { type: "connected" }
  | { type: "log"; entry: LogEntry }
  | { type: "face_hidden"; entry: LogEntry }
  | { type: "vehicle_plate"; plate: string; entry: LogEntry }
  | {
      type: "cross_camera";
      person_id: string;
      camera: string;
      previous_camera: string;
      event_id: string;
      seen_at_utc: string;
      similarity: number;
      summary: string;
      hops: JourneyHop[];
    };

// the alert listener announces every alert on window, so open pages can refresh
export const ANALYTICS_ALERT_EVENT = "analytics-alert";

export function analyticsApiUrl(path: string): string {
  return new URL(`api/analytics/${path}`, baseUrl).toString();
}

export function analyticsSocketUrl(): string {
  const url = new URL("ws/alerts", baseUrl);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  return url.toString();
}

export async function analyticsFetcher<T>(url: string): Promise<T> {
  const response = await fetch(url, { headers: { Accept: "application/json" } });
  if (!response.ok) {
    throw new Error(`${response.status} ${response.statusText}`);
  }
  return (await response.json()) as T;
}

// a small crop of the event's best snapshot, from Frigate's own API
export function snapshotThumbnailUrl(path: string | null): string | undefined {
  if (!path) {
    return undefined;
  }
  const url = new URL(path.replace(/^\//, ""), baseUrl);
  url.search = "crop=1&bbox=0&timestamp=0&height=120&quality=70";
  return url.toString();
}

// a UTC timestamp from the sidecar, in the viewer's own timezone
export function formatTimestamp(utc: string): string {
  const moment = new Date(utc);
  if (Number.isNaN(moment.getTime())) {
    return utc;
  }
  return moment.toLocaleString(undefined, {
    year: "numeric",
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  });
}
