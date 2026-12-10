import { useEffect, useMemo, useState } from "react";
import useSWR, { SWRConfiguration } from "swr";
import DetailDialog from "@/components/intelligence/DetailDialog";
import { Input } from "@/components/ui/input";
import { cn } from "@/lib/utils";
import {
  ANALYTICS_ALERT_EVENT,
  Detail,
  Journey,
  LogEntry,
  PlateSighting,
  analyticsApiUrl,
  analyticsFetcher,
  formatGap,
  formatPercent,
  formatTimestamp,
  journeyDetail,
  logDetail,
  plateDetail,
  seenAgain,
  snapshotThumbnailUrl,
} from "@/lib/analytics";

type Filter =
  | "all"
  | "person"
  | "animal"
  | "face_hidden"
  | "vehicle_plate"
  | "cross_camera";

const FILTERS: { id: Filter; label: string }[] = [
  { id: "all", label: "All" },
  { id: "person", label: "Person" },
  { id: "animal", label: "Animal" },
  { id: "face_hidden", label: "Face Hidden" },
  { id: "vehicle_plate", label: "Vehicle Plate" },
  { id: "cross_camera", label: "Cross-Camera" },
];

const LOG_LIMIT = 100;
const JOURNEY_LIMIT = 50;
const PLATE_LIMIT = 100;
const SEARCH_DEBOUNCE_MS = 300;
// alerts refresh the page at once; this only covers a missed alert
const FALLBACK_REFRESH_MS = 30000;

type OpenDetail = (detail: Detail) => void;

// loads from the analytics-engine, and again whenever it sends an alert
function useAnalytics<T>(url: string, options?: SWRConfiguration) {
  const result = useSWR<T>(url, analyticsFetcher, {
    refreshInterval: FALLBACK_REFRESH_MS,
    ...options,
  });
  const { mutate } = result;

  useEffect(() => {
    const refresh = () => void mutate();
    window.addEventListener(ANALYTICS_ALERT_EVENT, refresh);
    return () => window.removeEventListener(ANALYTICS_ALERT_EVENT, refresh);
  }, [mutate]);

  return result;
}

function logsUrl(filter: Filter): string {
  const category = filter === "all" ? "" : `category=${filter}&`;
  return analyticsApiUrl(`logs?${category}limit=${LOG_LIMIT}`);
}

function Thumbnail({
  path,
  alt,
  className,
}: {
  path: string | null;
  alt: string;
  className?: string;
}) {
  const [failed, setFailed] = useState(false);
  const src = snapshotThumbnailUrl(path);

  if (!src || failed) {
    return (
      <div
        className={cn(
          "flex h-12 w-12 items-center justify-center rounded bg-secondary text-[10px] text-muted-foreground",
          className,
        )}
      >
        No image
      </div>
    );
  }

  return (
    <img
      src={src}
      alt={alt}
      loading="lazy"
      onError={() => setFailed(true)}
      className={cn("h-12 w-auto rounded object-cover", className)}
    />
  );
}

function CameraBadge({ camera }: { camera: string }) {
  return (
    <span className="inline-block whitespace-nowrap rounded-md bg-secondary px-2 py-0.5 text-xs font-medium text-primary">
      {camera}
    </span>
  );
}

function SeenAgainBadge() {
  return (
    <span className="mr-2 inline-block whitespace-nowrap rounded-md bg-selected px-2 py-0.5 text-xs font-semibold text-white">
      Seen again
    </span>
  );
}

// a table row that opens its details on click or Enter
function ClickableRow({
  onOpen,
  className,
  children,
}: {
  onOpen: () => void;
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <tr
      tabIndex={0}
      onClick={onOpen}
      onKeyDown={(event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          onOpen();
        }
      }}
      className={cn(
        "cursor-pointer border-t border-secondary-highlight align-middle hover:bg-secondary focus-visible:bg-secondary focus-visible:outline-none",
        className,
      )}
    >
      {children}
    </tr>
  );
}

function Section({
  title,
  description,
  children,
}: {
  title: string;
  description?: string;
  children: React.ReactNode;
}) {
  return (
    <section className="mb-8">
      <h2 className="text-lg font-semibold text-primary">{title}</h2>
      {description && (
        <p className="mb-3 text-sm text-muted-foreground">{description}</p>
      )}
      {!description && <div className="mb-3" />}
      {children}
    </section>
  );
}

function Message({ children }: { children: React.ReactNode }) {
  return (
    <div className="rounded-md border border-secondary-highlight p-4 text-sm text-muted-foreground">
      {children}
    </div>
  );
}

function LoadError() {
  return (
    <Message>
      Could not reach the analytics engine. Check that the analytics-engine
      container is running.
    </Message>
  );
}

function FilterPills({
  value,
  onChange,
}: {
  value: Filter;
  onChange: (filter: Filter) => void;
}) {
  return (
    <div className="mb-6 flex flex-wrap gap-2" role="tablist">
      {FILTERS.map((filter) => (
        <button
          key={filter.id}
          type="button"
          role="tab"
          aria-selected={value === filter.id}
          onClick={() => onChange(filter.id)}
          className={cn(
            "rounded-full border px-4 py-1.5 text-sm transition-colors",
            value === filter.id
              ? "border-selected bg-selected text-white"
              : "border-secondary-highlight bg-secondary text-primary hover:bg-secondary-highlight",
          )}
        >
          {filter.label}
        </button>
      ))}
    </div>
  );
}

function EventLogs({ filter, onOpen }: { filter: Filter; onOpen: OpenDetail }) {
  const { data, error } = useAnalytics<{ logs: LogEntry[] }>(logsUrl(filter));

  if (error) {
    return <LoadError />;
  }
  if (!data) {
    return <Message>Loading…</Message>;
  }
  if (data.logs.length === 0) {
    return <Message>No events yet.</Message>;
  }

  return (
    <div className="overflow-x-auto rounded-md border border-secondary-highlight">
      <table className="w-full text-left text-sm">
        <thead className="bg-secondary text-xs uppercase text-muted-foreground">
          <tr>
            <th className="px-3 py-2 font-medium">Time</th>
            <th className="px-3 py-2 font-medium">Camera</th>
            <th className="px-3 py-2 font-medium">Event</th>
            <th className="px-3 py-2 font-medium">Snapshot</th>
          </tr>
        </thead>
        <tbody>
          {data.logs.map((log) => {
            const again = seenAgain(log);
            return (
              <ClickableRow
                key={log.id}
                onOpen={() => onOpen(logDetail(log))}
                className={cn(again && "bg-selected/10")}
              >
                <td className="whitespace-nowrap px-3 py-2 text-muted-foreground">
                  {formatTimestamp(log.started_at_utc)}
                </td>
                <td className="px-3 py-2">
                  <CameraBadge camera={log.camera} />
                </td>
                <td className="px-3 py-2 text-primary">
                  {again && <SeenAgainBadge />}
                  {log.message}
                </td>
                <td className="px-3 py-2">
                  <div className="flex items-center gap-1">
                    {again && (
                      <>
                        <Thumbnail
                          path={again.previous_snapshot_url}
                          alt={`Before, at ${again.previous_camera}`}
                          className="opacity-70"
                        />
                        <span className="text-muted-foreground">→</span>
                      </>
                    )}
                    <Thumbnail path={log.snapshot_url} alt={log.message} />
                  </div>
                </td>
              </ClickableRow>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function Sighting({
  when,
  camera,
  time,
  path,
}: {
  when: string;
  camera: string;
  time: string;
  path: string | null;
}) {
  return (
    <div className="flex flex-col items-center gap-1">
      <span className="text-xs font-medium uppercase text-muted-foreground">
        {when}
      </span>
      <Thumbnail path={path} alt={`${when}, at ${camera}`} className="h-24" />
      <CameraBadge camera={camera} />
      <span className="whitespace-nowrap text-xs text-muted-foreground">
        {formatTimestamp(time)}
      </span>
    </div>
  );
}

// each time someone already seen turned up on another camera, newest first
function SeenAgainList({ onOpen }: { onOpen: OpenDetail }) {
  const { data, error } = useAnalytics<{ logs: LogEntry[] }>(
    logsUrl("cross_camera"),
  );

  if (error) {
    return <LoadError />;
  }
  if (!data) {
    return <Message>Loading…</Message>;
  }
  if (data.logs.length === 0) {
    return (
      <Message>
        No one has been seen again on another camera yet. This needs the Re-ID
        model to be installed.
      </Message>
    );
  }

  return (
    <div className="grid gap-3 xl:grid-cols-2">
      {data.logs.map((log) => {
        const again = seenAgain(log);
        if (!again) {
          return null;
        }
        return (
          <button
            key={log.id}
            type="button"
            onClick={() => onOpen(logDetail(log))}
            className="flex flex-wrap items-center gap-4 rounded-md border border-secondary-highlight p-3 text-left hover:border-selected hover:bg-secondary"
          >
            <Sighting
              when="Before"
              camera={again.previous_camera}
              time={again.previous_seen_at_utc}
              path={again.previous_snapshot_url}
            />
            <span className="text-2xl text-muted-foreground">→</span>
            <Sighting
              when="Now"
              camera={log.camera}
              time={log.started_at_utc}
              path={log.snapshot_url}
            />
            <div className="min-w-[10rem] flex-1">
              <div className="font-semibold text-primary">
                Person #{again.person_id} seen again
              </div>
              <div className="text-sm text-primary">
                {again.previous_camera} → {log.camera}
              </div>
              <div className="text-xs text-muted-foreground">
                {formatGap(again.previous_seen_at_utc, log.started_at_utc)}{" "}
                later · {formatPercent(again.similarity)} similar
              </div>
            </div>
          </button>
        );
      })}
    </div>
  );
}

function JourneyCard({
  journey,
  onOpen,
}: {
  journey: Journey;
  onOpen: OpenDetail;
}) {
  const path = journey.hops.map((hop) => hop.camera).join(" → ");

  return (
    <div className="rounded-md border border-secondary-highlight p-4">
      <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <span className="font-semibold text-primary">
            Person #{journey.person_id}
          </span>
          <span className="ml-3 text-sm text-muted-foreground">{path}</span>
        </div>
        <span className="text-xs text-muted-foreground">
          Last seen {formatTimestamp(journey.last_seen_at_utc)}
        </span>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        {journey.hops.map((hop, index) => (
          <div key={`${hop.event_id}-${index}`} className="flex items-center">
            {index > 0 && (
              <span className="mr-2 text-lg text-muted-foreground">→</span>
            )}
            <button
              type="button"
              onClick={() => onOpen(journeyDetail(journey, index))}
              className="flex flex-col items-center gap-1 rounded-md bg-secondary p-2 hover:bg-secondary-highlight"
            >
              <Thumbnail
                path={hop.snapshot_url}
                alt={`Person #${journey.person_id} at ${hop.camera}`}
              />
              <CameraBadge camera={hop.camera} />
              <span className="whitespace-nowrap text-xs text-muted-foreground">
                {formatTimestamp(hop.seen_at_utc)}
              </span>
            </button>
          </div>
        ))}
      </div>
      <p className="mt-3 text-xs text-muted-foreground">{journey.summary}</p>
    </div>
  );
}

function Journeys({ onOpen }: { onOpen: OpenDetail }) {
  const { data, error } = useAnalytics<{ journeys: Journey[] }>(
    analyticsApiUrl(`journeys?limit=${JOURNEY_LIMIT}`),
  );

  if (error) {
    return <LoadError />;
  }
  if (!data) {
    return <Message>Loading…</Message>;
  }
  if (data.journeys.length === 0) {
    return (
      <Message>
        No one has been seen on more than one camera yet. This needs the Re-ID
        model to be installed.
      </Message>
    );
  }

  return (
    <div className="flex flex-col gap-3">
      {data.journeys.map((journey) => (
        <JourneyCard
          key={journey.person_id}
          journey={journey}
          onOpen={onOpen}
        />
      ))}
    </div>
  );
}

function VehicleSightings({ onOpen }: { onOpen: OpenDetail }) {
  const [search, setSearch] = useState("");
  const [query, setQuery] = useState("");

  useEffect(() => {
    const timer = setTimeout(() => setQuery(search.trim()), SEARCH_DEBOUNCE_MS);
    return () => clearTimeout(timer);
  }, [search]);

  const url = useMemo(() => {
    const params = new URLSearchParams({ limit: String(PLATE_LIMIT) });
    if (query) {
      params.set("plate", query);
    }
    return analyticsApiUrl(`plates?${params.toString()}`);
  }, [query]);

  const { data, error } = useAnalytics<{ plates: PlateSighting[] }>(url, {
    keepPreviousData: true,
  });

  return (
    <>
      <Input
        type="search"
        value={search}
        onChange={(event) => setSearch(event.target.value)}
        placeholder="Search a plate, such as TN09 or 1234"
        aria-label="Search number plates"
        className="mb-3 max-w-sm"
      />
      {error ? (
        <LoadError />
      ) : !data ? (
        <Message>Loading…</Message>
      ) : data.plates.length === 0 ? (
        <Message>
          {query ? `No vehicle matches “${query}”.` : "No vehicles seen yet."}
        </Message>
      ) : (
        <div className="overflow-x-auto rounded-md border border-secondary-highlight">
          <table className="w-full text-left text-sm">
            <thead className="bg-secondary text-xs uppercase text-muted-foreground">
              <tr>
                <th className="px-3 py-2 font-medium">Plate</th>
                <th className="px-3 py-2 font-medium">Camera</th>
                <th className="px-3 py-2 font-medium">Vehicle</th>
                <th className="px-3 py-2 font-medium">Time</th>
                <th className="px-3 py-2 font-medium">Snapshot</th>
              </tr>
            </thead>
            <tbody>
              {data.plates.map((sighting) => (
                <ClickableRow
                  key={sighting.id}
                  onOpen={() => onOpen(plateDetail(sighting))}
                >
                  <td className="whitespace-nowrap px-3 py-2 font-mono font-semibold text-primary">
                    {sighting.plate}
                  </td>
                  <td className="px-3 py-2">
                    <CameraBadge camera={sighting.camera} />
                  </td>
                  <td className="px-3 py-2 capitalize text-muted-foreground">
                    {sighting.vehicle_label}
                  </td>
                  <td className="whitespace-nowrap px-3 py-2 text-muted-foreground">
                    {formatTimestamp(sighting.seen_at_utc)}
                  </td>
                  <td className="px-3 py-2">
                    <Thumbnail
                      path={sighting.snapshot_url}
                      alt={`Vehicle ${sighting.plate}`}
                    />
                  </td>
                </ClickableRow>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}

export default function Intelligence() {
  const [filter, setFilter] = useState<Filter>("all");
  const [detail, setDetail] = useState<Detail>();

  return (
    <div className="scrollbar-container size-full overflow-y-auto p-4 md:p-6">
      <h1 className="mb-4 text-2xl font-bold text-primary">Intelligence</h1>

      <FilterPills value={filter} onChange={setFilter} />

      {filter === "cross_camera" ? (
        <Section
          title="Seen Again"
          description="People who turned up on another camera. Click one to compare the two pictures."
        >
          <SeenAgainList onOpen={setDetail} />
        </Section>
      ) : (
        <Section title="Live Event Logs" description="Click a row to open it.">
          <EventLogs filter={filter} onOpen={setDetail} />
        </Section>
      )}

      <Section
        title="Cross-Camera Journeys"
        description="The path each person took from camera to camera."
      >
        <Journeys onOpen={setDetail} />
      </Section>

      {filter !== "cross_camera" && (
        <Section
          title="Vehicle Sightings"
          description="Number plates read from vehicles."
        >
          <VehicleSightings onOpen={setDetail} />
        </Section>
      )}

      <DetailDialog detail={detail} onClose={() => setDetail(undefined)} />
    </div>
  );
}
