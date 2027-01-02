// Shared types and helpers for the analytics-engine sidecar: its REST API
// (/api/analytics/...) and its live alerts (/ws/alerts), both behind nginx.
import { baseUrl } from "@/api/baseUrl";

export type LogCategory =
  | "person"
  | "animal"
  | "face_hidden"
  | "vehicle_plate"
  // a person already seen on another camera
  | "cross_camera";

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
  zones?: string[];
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
      previous_seen_at_utc: string;
      event_id: string;
      seen_at_utc: string;
      similarity: number;
      summary: string;
      hops: JourneyHop[];
      entry: LogEntry;
    };

// what a cross_camera entry's metadata says about the earlier sighting
export type SeenAgain = {
  person_id: string;
  previous_camera: string;
  previous_seen_at_utc: string;
  previous_snapshot_url: string | null;
  similarity: number;
};

type LogMetadata = Partial<SeenAgain> & {
  score?: number | null;
  zones?: string[];
  plate?: string;
};

// everything the detail dialog shows about one log, sighting or journey
export type Detail = {
  title: string;
  description: string;
  // two images are compared side by side, more are picked from a strip
  images: { caption: string; path: string | null }[];
  // the image shown first
  selected?: number;
  facts: [string, string][];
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
  const response = await fetch(url, {
    headers: { Accept: "application/json" },
  });
  if (!response.ok) {
    throw new Error(`${response.status} ${response.statusText}`);
  }
  return (await response.json()) as T;
}

function frigateSnapshotUrl(
  path: string | null,
  query: string,
): string | undefined {
  if (!path) {
    return undefined;
  }
  const url = new URL(path.replace(/^\//, ""), baseUrl);
  url.search = query;
  return url.toString();
}

// a small crop of the event's best snapshot, from Frigate's own API
export function snapshotThumbnailUrl(path: string | null): string | undefined {
  return frigateSnapshotUrl(
    path,
    "crop=1&bbox=0&timestamp=0&height=120&quality=70",
  );
}

// the same snapshot at full size: just the object, or the whole camera frame
// with a box around it
export function snapshotUrl(
  path: string | null,
  view: "closeup" | "full",
): string | undefined {
  return frigateSnapshotUrl(
    path,
    view === "closeup"
      ? "crop=1&bbox=0&timestamp=0&quality=95"
      : "bbox=1&timestamp=0&quality=95",
  );
}

function logMetadata(log: LogEntry): LogMetadata {
  try {
    return JSON.parse(log.metadata_json) as LogMetadata;
  } catch {
    return {};
  }
}

export function seenAgain(log: LogEntry): SeenAgain | undefined {
  if (log.category !== "cross_camera") {
    return undefined;
  }
  const metadata = logMetadata(log);
  return metadata.person_id &&
    metadata.previous_camera &&
    metadata.previous_seen_at_utc
    ? (metadata as SeenAgain)
    : undefined;
}

// how long between two sightings, such as "2 min 53 s"
export function formatGap(fromUtc: string, toUtc: string): string {
  const seconds = Math.max(
    0,
    Math.round((Date.parse(toUtc) - Date.parse(fromUtc)) / 1000),
  );
  if (seconds < 60) {
    return `${seconds} s`;
  }
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) {
    return `${minutes} min ${seconds % 60} s`;
  }
  return `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

export function formatPercent(fraction: number): string {
  return `${Math.round(fraction * 100)}%`;
}

const CATEGORY_TITLES: Record<LogCategory, string> = {
  person: "Person",
  animal: "Animal",
  face_hidden: "Face hidden",
  vehicle_plate: "Vehicle plate",
  cross_camera: "Person seen again",
};

export function logDetail(log: LogEntry): Detail {
  const again = seenAgain(log);
  if (again) {
    return {
      title: `Person #${again.person_id} seen again`,
      description: log.message,
      images: [
        {
          caption: `Before: ${again.previous_camera}, ${formatTimestamp(again.previous_seen_at_utc)}`,
          path: again.previous_snapshot_url,
        },
        {
          caption: `Now: ${log.camera}, ${formatTimestamp(log.started_at_utc)}`,
          path: log.snapshot_url,
        },
      ],
      facts: [
        ["Now at", log.camera],
        ["Before at", again.previous_camera],
        [
          "Time between",
          formatGap(again.previous_seen_at_utc, log.started_at_utc),
        ],
        ["Similarity", formatPercent(again.similarity)],
      ],
    };
  }

  const metadata = logMetadata(log);
  const facts: Detail["facts"] = [
    ["Camera", log.camera],
    ["Time", formatTimestamp(log.started_at_utc)],
  ];
  if (log.ended_at_utc !== log.started_at_utc) {
    facts.push(["Until", formatTimestamp(log.ended_at_utc)]);
  }
  if (metadata.plate) {
    facts.push(["Plate", metadata.plate]);
  }
  if (typeof metadata.score === "number") {
    facts.push(["Detection score", formatPercent(metadata.score)]);
  }
  // entries logged before zones had their own column keep them in the metadata
  const zones = log.zones?.length ? log.zones : metadata.zones;
  if (zones?.length) {
    facts.push(["Zones", zones.join(", ")]);
  }
  return {
    title: CATEGORY_TITLES[log.category] ?? "Event",
    description: log.message,
    images: [{ caption: log.camera, path: log.snapshot_url }],
    facts,
  };
}

export function plateDetail(sighting: PlateSighting): Detail {
  const facts: Detail["facts"] = [
    ["Plate", sighting.plate],
    ["Vehicle", sighting.vehicle_label],
    ["Camera", sighting.camera],
    ["Time", formatTimestamp(sighting.seen_at_utc)],
  ];
  if (sighting.confidence !== null) {
    facts.push(["Plate confidence", formatPercent(sighting.confidence)]);
  }
  return {
    title: `Vehicle ${sighting.plate}`,
    description: `Seen at ${sighting.camera}`,
    images: [{ caption: sighting.camera, path: sighting.snapshot_url }],
    facts,
  };
}

// a journey opened at one of its hops
export function journeyDetail(journey: Journey, hop: number): Detail {
  return {
    title: `Person #${journey.person_id}`,
    description: journey.summary,
    images: journey.hops.map((step) => ({
      caption: `${step.camera}, ${formatTimestamp(step.seen_at_utc)}`,
      path: step.snapshot_url,
    })),
    selected: hop,
    facts: [
      ["Cameras", String(new Set(journey.hops.map((s) => s.camera)).size)],
      ["Last seen", formatTimestamp(journey.last_seen_at_utc)],
    ],
  };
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
