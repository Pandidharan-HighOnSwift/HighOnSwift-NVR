import { useCallback, useState } from "react";
import useSWR, { useSWRConfig } from "swr";
import axios from "axios";
import { LuRefreshCw, LuSearch } from "react-icons/lu";
import { toast } from "sonner";
import { baseUrl } from "@/api/baseUrl";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from "@/components/ui/tooltip";
import { useAllowedCameras } from "@/hooks/use-allowed-cameras";
import { analyticsApiUrl } from "@/lib/analytics";
import { cn } from "@/lib/utils";
import { FrigateConfig } from "@/types/frigateConfig";
import { isReplayCamera } from "@/utils/cameraUtil";

const DEMO_QUERIES = [
  "a guy in red T-shirt",
  "person carrying backpack",
  "white car",
];
const RESULT_LIMIT = 60;
// the most events the filters can hand to a search, as the backend allows
const MAX_FILTERED_EVENTS = 100_000;
const SEARCH_KEY = "semantic-search";
// sightings indexed per backfill request, so that no request runs for long
const BACKFILL_BATCH = 100;
const SYNC_HINT = "Sync unindexed sightings for semantic search";
// the tracked object cut out of its snapshot, as it was indexed
const CROP_QUERY = "crop=1&bbox=0&timestamp=0&h=360";

type SearchResult = {
  event_id: string;
  person_id: string | null;
  camera: string;
  label: string;
  timestamp_utc: string;
  score: number;
  match_pct: number;
  snapshot_url: string;
  clip_url: string;
};

type SearchResponse = {
  query: string;
  results: SearchResult[];
  // the filters left no events to search
  nothingRecorded?: boolean;
};

// [SEARCH_KEY, query, filters as JSON, timezone]
type SearchKey = [string, string, string, string | undefined];

type Position = "before" | "selected" | "after";

type TimelineSighting = {
  event_id: string;
  camera: string;
  timestamp_utc: string;
  label: string;
  match_source: "Face" | "Re-ID";
  snapshot_url: string;
  clip_url: string;
  is_selected: boolean;
  position: Position | null;
};

type Timeline = {
  person_id: string;
  total_sightings: number;
  sightings: TimelineSighting[];
};

type BackfillResponse = {
  indexed: number;
  no_snapshot: number;
  failed: number;
  remaining: number;
};

const GROUPS: { position: Position; title: string }[] = [
  { position: "before", title: "Earlier sightings (Before)" },
  { position: "selected", title: "Selected sighting" },
  { position: "after", title: "Later sightings (After)" },
];

const getData = <T,>(url: string): Promise<T> =>
  axios.get<T>(url).then((response) => response.data);

// the engine gives paths from the root; Frigate may be served below one
function mediaUrl(path: string): string {
  return `${baseUrl}${path.replace(/^\//, "")}`;
}

function formatDateTime(utc: string): string {
  return new Date(utc).toLocaleString(undefined, {
    day: "2-digit",
    month: "short",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function errorText(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const detail: unknown = error.response?.data?.detail;
    if (typeof detail === "string") {
      return detail;
    }
  }
  return "Could not reach the analytics engine.";
}

function Message({ children }: { children: React.ReactNode }) {
  return (
    <div className="rounded-md border border-secondary-highlight p-4 text-sm text-muted-foreground">
      {children}
    </div>
  );
}

function CameraBadge({ camera }: { camera: string }) {
  return (
    <span className="inline-block whitespace-nowrap rounded-md bg-secondary px-2 py-0.5 text-xs font-medium text-primary">
      {camera}
    </span>
  );
}

function MatchBadge({
  result,
  className,
}: {
  result: SearchResult;
  className?: string;
}) {
  return (
    <span
      title={`Similarity ${result.score.toFixed(3)}. Ranks results, it is not a probability`}
      className={cn(
        "inline-block whitespace-nowrap rounded-full bg-selected px-2 py-0.5 text-xs font-semibold text-white",
        className,
      )}
    >
      {result.match_pct}% match
    </span>
  );
}

function SourceBadge({ source }: { source: TimelineSighting["match_source"] }) {
  return (
    <span
      title={
        source === "Face"
          ? "Linked by face recognition"
          : "Linked by body Re-ID"
      }
      className={cn(
        "inline-block whitespace-nowrap rounded-full px-2 py-0.5 text-xs font-semibold",
        source === "Face"
          ? "bg-emerald-600 text-white"
          : "border border-selected text-selected",
      )}
    >
      {source}
    </span>
  );
}

function Snapshot({
  src,
  alt,
  className,
}: {
  src: string;
  alt: string;
  className?: string;
}) {
  const [failed, setFailed] = useState<string>();

  if (failed === src) {
    return (
      <div
        className={cn(
          "flex items-center justify-center rounded bg-secondary text-xs text-muted-foreground",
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
      onError={() => setFailed(src)}
      className={cn("rounded bg-black object-contain", className)}
    />
  );
}

function ResultCard({
  result,
  rank,
  onOpen,
}: {
  result: SearchResult;
  rank: number;
  onOpen: () => void;
}) {
  return (
    <button
      type="button"
      onClick={onOpen}
      className="flex flex-col gap-2 rounded-md border border-secondary-highlight p-2 text-left hover:border-selected hover:bg-secondary focus-visible:border-selected focus-visible:outline-none"
    >
      <div className="relative w-full">
        <Snapshot
          src={`${mediaUrl(result.snapshot_url)}?${CROP_QUERY}`}
          alt={`Match ${rank}: ${result.label} at ${result.camera}`}
          className="h-44 w-full"
        />
        <MatchBadge result={result} className="absolute right-1 top-1" />
      </div>
      <div className="flex items-center justify-between gap-2">
        <CameraBadge camera={result.camera} />
        <span className="text-xs font-medium text-primary">
          {result.person_id ?? result.label}
        </span>
      </div>
      <span className="text-xs text-muted-foreground">
        {formatDateTime(result.timestamp_utc)}
      </span>
    </button>
  );
}

function ClipPlayer({
  eventId,
  clipUrl,
  snapshotUrl,
}: {
  eventId: string;
  clipUrl: string;
  snapshotUrl: string;
}) {
  const [failed, setFailed] = useState<string>();

  if (failed === eventId) {
    return (
      <div className="flex flex-col gap-2">
        <Message>
          This clip is still being saved, or its recording is no longer kept.
          The snapshot is shown instead.
          <Button
            size="sm"
            className="ml-3"
            onClick={() => setFailed(undefined)}
          >
            Try again
          </Button>
        </Message>
        <Snapshot
          src={mediaUrl(snapshotUrl)}
          alt="Snapshot of the sighting"
          className="aspect-video w-full"
        />
      </div>
    );
  }

  return (
    <video
      key={eventId}
      controls
      playsInline
      preload="metadata"
      poster={mediaUrl(snapshotUrl)}
      src={mediaUrl(clipUrl)}
      onError={() => setFailed(eventId)}
      className="aspect-video w-full rounded-md bg-black"
    />
  );
}

function TimelineList({
  timeline,
  activeId,
  onSelect,
}: {
  timeline: Timeline;
  activeId: string;
  onSelect: (eventId: string) => void;
}) {
  // brings the sighting that was searched for into view when the list appears
  const showSelected = useCallback((node: HTMLLIElement | null) => {
    const list = node?.closest("ol");
    if (node && list) {
      list.scrollTop =
        node.offsetTop - (list.clientHeight - node.clientHeight) / 2;
    }
  }, []);

  return (
    <ol className="scrollbar-container relative flex max-h-[65vh] flex-col gap-2 overflow-y-auto pr-1">
      {GROUPS.map((group) => {
        const sightings = timeline.sightings.filter(
          (sighting) => sighting.position === group.position,
        );
        return [
          <li
            key={group.position}
            className="pt-1 text-xs font-semibold uppercase text-muted-foreground"
          >
            {group.title}
            {group.position !== "selected" && ` · ${sightings.length}`}
          </li>,
          ...sightings.map((sighting) => (
            <li
              key={sighting.event_id}
              ref={sighting.is_selected ? showSelected : undefined}
            >
              <button
                type="button"
                aria-current={sighting.event_id === activeId}
                onClick={() => onSelect(sighting.event_id)}
                className={cn(
                  "flex w-full items-center gap-3 rounded-md border p-2 text-left hover:bg-secondary",
                  sighting.is_selected
                    ? "border-selected bg-selected/15"
                    : "border-secondary-highlight",
                  sighting.position === "before" && "border-l-4",
                  sighting.event_id === activeId && "ring-2 ring-selected",
                )}
              >
                <Snapshot
                  src={`${mediaUrl(sighting.snapshot_url)}?${CROP_QUERY}`}
                  alt={`Sighting at ${sighting.camera}`}
                  className="h-14 w-16 shrink-0"
                />
                <div className="min-w-0 flex-1">
                  <div className="mb-1 flex flex-wrap items-center gap-2">
                    <CameraBadge camera={sighting.camera} />
                    <SourceBadge source={sighting.match_source} />
                    {sighting.event_id === activeId && (
                      <span className="text-xs font-semibold text-selected">
                        Showing
                      </span>
                    )}
                  </div>
                  <div className="text-sm text-primary">
                    {formatDateTime(sighting.timestamp_utc)}
                  </div>
                </div>
              </button>
            </li>
          )),
        ];
      })}
    </ol>
  );
}

function Fact({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <div>
      <dt className="text-xs uppercase text-muted-foreground">{label}</dt>
      <dd className="text-sm text-primary">{children}</dd>
    </div>
  );
}

// the cameras a role is limited to, comma separated, or "" when it sees them
// all. The analytics-engine knows nothing of roles, so the page applies this
function useCameraLimit(): string {
  const allowed = useAllowedCameras();
  const { data: config } = useSWR<FrigateConfig>("config", {
    revalidateOnFocus: false,
  });
  const limited = Object.keys(config?.cameras ?? {}).some(
    (name) => !isReplayCamera(name) && !allowed.includes(name),
  );
  return limited ? allowed.join(",") : "";
}

// one search result, and every other time the same person was seen
function SightingDetail({
  result,
  results,
}: {
  result: SearchResult;
  results: SearchResult[];
}) {
  const [activeId, setActiveId] = useState(result.event_id);
  const cameraLimit = useCameraLimit();
  const { data: everywhere, error } = useSWR<Timeline>(
    result.person_id
      ? analyticsApiUrl(
          `persons/${encodeURIComponent(result.person_id)}/timeline?anchor_event_id=${encodeURIComponent(result.event_id)}`,
        )
      : null,
    getData,
    { revalidateOnFocus: false },
  );

  let timeline = everywhere;
  if (everywhere && cameraLimit) {
    const cameras = cameraLimit.split(",");
    const sightings = everywhere.sightings.filter((s) =>
      cameras.includes(s.camera),
    );
    timeline = {
      ...everywhere,
      total_sightings: sightings.length,
      sightings,
    };
  }

  const sighting = timeline?.sightings.find((s) => s.event_id === activeId);
  // the clicked result stands in until the timeline has loaded
  const active = sighting ?? result;
  const match = results.find((r) => r.event_id === activeId);

  return (
    <div className="grid gap-4 lg:grid-cols-[3fr_2fr]">
      <div className="flex min-w-0 flex-col gap-3">
        <ClipPlayer
          eventId={activeId}
          clipUrl={active.clip_url}
          snapshotUrl={active.snapshot_url}
        />
        <dl className="grid grid-cols-2 gap-3 sm:grid-cols-3">
          <Fact label="Date & time">
            {formatDateTime(active.timestamp_utc)}
          </Fact>
          <Fact label="Camera">{active.camera}</Fact>
          <Fact label="Match score">
            {match ? (
              <MatchBadge result={match} />
            ) : (
              <span className="text-muted-foreground">
                Not in these results
              </span>
            )}
          </Fact>
          <Fact label="Person">
            {result.person_id ?? (
              <span className="text-muted-foreground">Not linked</span>
            )}
          </Fact>
          <Fact label="Identified by">
            {sighting ? (
              <SourceBadge source={sighting.match_source} />
            ) : (
              <span className="text-muted-foreground">—</span>
            )}
          </Fact>
          <Fact label="Object">{active.label}</Fact>
        </dl>
        <div>
          <h3 className="mb-1 text-xs uppercase text-muted-foreground">
            Sighting snapshot
          </h3>
          <Snapshot
            src={mediaUrl(active.snapshot_url)}
            alt={`${active.label} at ${active.camera}`}
            className="max-h-80 w-full"
          />
        </div>
      </div>

      <div className="min-w-0">
        <h3 className="mb-2 text-sm font-semibold text-primary">
          Person timeline, oldest first
          {timeline && ` (${timeline.total_sightings})`}
        </h3>
        {!result.person_id ? (
          <Message>
            This sighting is not linked to a person, so it has no timeline.
          </Message>
        ) : error ? (
          <Message>{errorText(error)}</Message>
        ) : !timeline ? (
          <Message>Loading…</Message>
        ) : (
          <TimelineList
            timeline={timeline}
            activeId={activeId}
            onSelect={setActiveId}
          />
        )}
      </div>
    </div>
  );
}

export function SemanticSearchBar({
  query,
  onSearch,
  onFocusChange,
}: {
  query: string;
  onSearch: (query: string) => void;
  onFocusChange: (focused: boolean) => void;
}) {
  const [text, setText] = useState(query);
  const [indexing, setIndexing] = useState(false);
  const { mutate } = useSWRConfig();

  const searchAgain = () =>
    void mutate((key) => Array.isArray(key) && key[0] === SEARCH_KEY);

  const submit = (value: string) => {
    const wanted = value.trim();
    setText(value);
    if (wanted && wanted === query) {
      searchAgain();
    }
    // no words leaves the recordings as the filters have them
    onSearch(wanted);
  };

  const backfill = async () => {
    setIndexing(true);
    const id = toast.loading("Indexing sightings…", {
      position: "top-center",
    });
    let total = 0;
    try {
      let batch: BackfillResponse;
      do {
        const response = await axios.post<BackfillResponse>(
          analyticsApiUrl(`semantic/backfill?limit=${BACKFILL_BATCH}`),
        );
        batch = response.data;
        total += batch.indexed;
        toast.loading(`Indexing sightings… ${total} done`, { id });
      } while (batch.indexed === BACKFILL_BATCH);
      toast.success(
        `Indexed ${total} new ${total === 1 ? "sighting" : "sightings"}.` +
          (batch.no_snapshot ? ` ${batch.no_snapshot} have no snapshot.` : "") +
          (batch.failed ? ` ${batch.failed} failed.` : ""),
        { id },
      );
      searchAgain();
    } catch (failure) {
      toast.error(errorText(failure), { id });
    } finally {
      setIndexing(false);
    }
  };

  return (
    <div className="w-full">
      <form
        className="flex gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          submit(text);
        }}
      >
        <div className="relative min-w-0 flex-1">
          <LuSearch className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
          <Input
            type="search"
            value={text}
            onChange={(event) => {
              setText(event.target.value);
              if (!event.target.value) {
                onSearch("");
              }
            }}
            onFocus={() => onFocusChange(true)}
            onBlur={() => onFocusChange(false)}
            placeholder="Describe who or what you are looking for"
            aria-label="Search recordings"
            maxLength={500}
            className="h-10 w-full pl-9 pr-11"
          />
          <Tooltip>
            <TooltipTrigger asChild>
              <Button
                type="button"
                size="icon"
                variant="ghost"
                className="absolute right-1 top-1 size-8"
                aria-label={SYNC_HINT}
                disabled={indexing}
                onClick={() => void backfill()}
              >
                <LuRefreshCw
                  className={cn(
                    "size-4 text-muted-foreground",
                    indexing && "animate-spin",
                  )}
                />
              </Button>
            </TooltipTrigger>
            <TooltipContent>{SYNC_HINT}</TooltipContent>
          </Tooltip>
        </div>
        <Button type="submit" variant="select" className="h-10">
          Search
        </Button>
      </form>

      <div className="mt-2 flex flex-wrap gap-2">
        {DEMO_QUERIES.map((demo) => (
          <button
            key={demo}
            type="button"
            onClick={() => submit(demo)}
            className={cn(
              "rounded-full border px-3 py-1 text-xs transition-colors",
              query === demo
                ? "border-selected bg-selected text-white"
                : "border-secondary-highlight bg-secondary text-primary hover:bg-secondary-highlight",
            )}
          >
            {demo}
          </button>
        ))}
      </div>
    </div>
  );
}

async function runSearch([, q, filterJson, timezone]: SearchKey) {
  if (filterJson === "{}") {
    const params = new URLSearchParams({ q, limit: String(RESULT_LIMIT) });
    return getData<SearchResponse>(
      analyticsApiUrl(`semantic/search?${params.toString()}`),
    );
  }
  // Frigate applies the filters, as it does when there are no words, and the
  // search then looks only among what it kept
  const events = await axios.get<{ id: string }[]>("events", {
    params: {
      ...JSON.parse(filterJson),
      timezone,
      include_thumbnails: 0,
      limit: MAX_FILTERED_EVENTS,
    },
  });
  if (events.data.length === 0) {
    return { query: q, results: [], nothingRecorded: true };
  }
  const response = await axios.post<SearchResponse>(
    analyticsApiUrl("semantic/search"),
    {
      q,
      limit: RESULT_LIMIT,
      event_ids: events.data.map((event) => event.id),
    },
  );
  return response.data;
}

export function SemanticResults({
  query,
  filters,
  timezone,
}: {
  query: string;
  // Explore's filters, as the events API takes them
  filters: Record<string, unknown>;
  timezone?: string;
}) {
  const [opened, setOpened] = useState<SearchResult>();
  const cameraLimit = useCameraLimit();
  // with a limit the search goes by way of Frigate's events, which enforces it
  const filterJson = JSON.stringify(
    cameraLimit && !filters.cameras
      ? { ...filters, cameras: cameraLimit }
      : filters,
  );
  const filtered = Object.keys(filters).length > 0;
  // no refresh on its own: results must not move while they are being looked at
  const { data, error, isValidating } = useSWR<SearchResponse>(
    [SEARCH_KEY, query, filterJson, timezone],
    runSearch,
    {
      revalidateOnFocus: false,
      revalidateOnReconnect: false,
      shouldRetryOnError: false,
    },
  );

  return (
    <div className="scrollbar-container min-h-0 flex-1 overflow-y-auto px-2 pb-4 pt-2 md:px-3">
      {error ? (
        <Message>{errorText(error)}</Message>
      ) : !data ? (
        <Message>Searching…</Message>
      ) : data.nothingRecorded ? (
        <Message>
          Nothing was recorded that matches these filters, so there is nothing
          to search.
        </Message>
      ) : data.results.length === 0 ? (
        <Message>
          Nothing {filtered ? "within your filters " : ""}looks like “
          {data.query}”. If footage was recorded before search was set up, sync
          it first with the refresh button in the search bar.
        </Message>
      ) : (
        <>
          <p className="mb-3 text-sm text-muted-foreground">
            {data.results.length} closest{" "}
            {data.results.length === 1 ? "match" : "matches"} for “{data.query}”
            {filtered ? " within your filters" : ""}, best first. Check the
            picture: a close match is not a confirmed one.
            {isValidating && " Refreshing…"}
          </p>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-4 2xl:grid-cols-5">
            {data.results.map((result, index) => (
              <ResultCard
                key={result.event_id}
                result={result}
                rank={index + 1}
                onOpen={() => setOpened(result)}
              />
            ))}
          </div>
        </>
      )}

      <Dialog
        open={opened !== undefined}
        onOpenChange={(open) => !open && setOpened(undefined)}
      >
        <DialogContent className="scrollbar-container max-h-[92vh] w-[95vw] max-w-6xl overflow-y-auto sm:max-w-6xl">
          <DialogHeader>
            <DialogTitle>
              {opened?.person_id ? `Person ${opened.person_id}` : "Sighting"}
            </DialogTitle>
            <DialogDescription>
              Play the clip, then pick any earlier or later sighting.
            </DialogDescription>
          </DialogHeader>
          {opened && (
            <SightingDetail
              key={opened.event_id}
              result={opened}
              results={data?.results ?? [opened]}
            />
          )}
        </DialogContent>
      </Dialog>
    </div>
  );
}
