import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import useSWR from "swr";
import axios from "axios";
import { toast } from "sonner";
import { LuPentagon } from "react-icons/lu";
import { MdRefresh } from "react-icons/md";
import { Toaster } from "@/components/ui/sonner";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { baseUrl } from "@/api/baseUrl";
import { useAllowedCameras } from "@/hooks/use-allowed-cameras";
import { useIsAdmin } from "@/hooks/use-is-admin";
import { cn } from "@/lib/utils";
import { FrigateConfig } from "@/types/frigateConfig";

// [x, y], normalized 0.0-1.0
type Point = [number, number];

type Zone = {
  name: string;
  points: Point[];
  // empty means every tracked object
  objects: string[];
  color: string;
  enabled: boolean;
};

type CameraZones = { camera: string; zones: Zone[] };

const GROUPS = [
  { key: "person", title: "Person", labels: ["person"] },
  {
    key: "vehicle",
    title: "Vehicle",
    labels: ["car", "motorcycle", "bus", "truck"],
  },
  {
    key: "animal",
    title: "Animal",
    labels: [
      "dog",
      "cat",
      "bird",
      "horse",
      "sheep",
      "cow",
      "bear",
      "elephant",
      "zebra",
      "giraffe",
    ],
  },
] as const;

type GroupKey = (typeof GROUPS)[number]["key"];
type Groups = Record<GroupKey, boolean>;

const ALL_GROUPS: Groups = { person: true, vehicle: true, animal: true };

type DragState =
  // pressed on the frame: a click adds a point, a drag draws a rectangle
  | { kind: "press"; anchor: Point; clientX: number; clientY: number }
  | { kind: "rect"; anchor: Point }
  | { kind: "vertex"; index: number }
  | { kind: "move"; start: Point; points: Point[] }
  | null;

// how far the pointer must travel for a press to count as a drag
const DRAG_THRESHOLD_PX = 6;
const MIN_RECT_SIZE = 0.02;

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

function rectangle([ax, ay]: Point, [bx, by]: Point): Point[] {
  const [x1, x2] = [Math.min(ax, bx), Math.max(ax, bx)];
  const [y1, y2] = [Math.min(ay, by), Math.max(ay, by)];
  return [
    [x1, y1],
    [x2, y1],
    [x2, y2],
    [x1, y2],
  ];
}

// "restricted_area" as "Restricted Area", as the zone alerts name it
function formatZoneName(name: string): string {
  return name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

// the config key for a typed name: "Restricted Area" is "restricted_area"
function zoneKey(name: string): string {
  return name
    .trim()
    .toLowerCase()
    .replace(/\s+/g, "_")
    .replace(/[^a-z0-9_-]/g, "")
    .slice(0, 64);
}

function svgPoints(points: Point[]): string {
  return points.map(([x, y]) => `${x},${y}`).join(" ");
}

function errorDetail(err: unknown, fallback: string): string {
  if (!axios.isAxiosError(err)) {
    return fallback;
  }
  const detail = err.response?.data?.detail;
  if (typeof detail === "string") {
    return detail;
  }
  return detail?.[0]?.msg ?? `${fallback} (${err.response?.status})`;
}

function objectSummary(objects: string[]): string {
  if (objects.length === 0) {
    return "All tracked objects";
  }
  const titles: string[] = GROUPS.filter((group) =>
    group.labels.some((label) => objects.includes(label)),
  ).map((group) => group.title);
  const grouped: string[] = GROUPS.flatMap((group) => [...group.labels]);
  const others = objects.filter((label) => !grouped.includes(label));
  return [...titles, ...others].join(", ");
}

export default function Zones() {
  const isAdmin = useIsAdmin();
  const { data: config, mutate: mutateConfig } = useSWR<FrigateConfig>(
    "config",
    { revalidateOnFocus: false },
  );

  // a role may be limited to some cameras
  const cameraNames = [...useAllowedCameras()].sort();

  const [camera, setCamera] = useState<string>("");
  useEffect(() => {
    if (!camera && cameraNames.length > 0) {
      setCamera(cameraNames[0]);
    }
  }, [camera, cameraNames]);

  const [cacheBust, setCacheBust] = useState(() => Date.now());

  const {
    data: saved,
    error: loadError,
    mutate: mutateZones,
  } = useSWR<CameraZones>(camera ? `highonswift/zones/${camera}` : null, {
    revalidateOnFocus: false,
  });
  const zones = useMemo<Zone[]>(() => saved?.zones ?? [], [saved]);

  const friendlyName = useCallback(
    (name: string) =>
      config?.cameras[camera]?.zones[name]?.friendly_name ||
      formatZoneName(name),
    [config, camera],
  );

  const tracked = useMemo(
    () => config?.cameras[camera]?.objects.track ?? [],
    [config, camera],
  );

  // the zone being drawn or edited
  const [points, setPoints] = useState<Point[]>([]);
  const [closed, setClosed] = useState(false);
  const [editing, setEditing] = useState<string | null>(null);
  const [name, setName] = useState("");
  const [groups, setGroups] = useState<Groups>(ALL_GROUPS);

  const [busy, setBusy] = useState(false);
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);
  const [savedMessage, setSavedMessage] = useState("");

  const clearDraft = useCallback(() => {
    setPoints([]);
    setClosed(false);
    setEditing(null);
    setName("");
    setGroups(ALL_GROUPS);
    setConfirmDelete(null);
  }, []);

  const selectCamera = useCallback(
    (next: string) => {
      setCamera(next);
      clearDraft();
      setSavedMessage("");
    },
    [clearDraft],
  );

  const editZone = useCallback(
    (zone: Zone) => {
      setEditing(zone.name);
      setName(friendlyName(zone.name));
      setPoints(zone.points);
      setClosed(true);
      setConfirmDelete(null);
      setSavedMessage("");
      setGroups(
        Object.fromEntries(
          GROUPS.map((group) => [
            group.key,
            zone.objects.length === 0 ||
              group.labels.some((label) => zone.objects.includes(label)),
          ]),
        ) as Groups,
      );
    },
    [friendlyName],
  );

  // drawing on the frame

  const containerRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<DragState>(null);

  const toNormalized = useCallback(
    (clientX: number, clientY: number): Point => {
      const rect = containerRef.current?.getBoundingClientRect();
      if (!rect) return [0, 0];
      return [
        clamp((clientX - rect.left) / rect.width, 0, 1),
        clamp((clientY - rect.top) / rect.height, 0, 1),
      ];
    },
    [],
  );

  const handleFramePointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0 || closed) return;
      e.currentTarget.setPointerCapture(e.pointerId);
      setSavedMessage("");
      dragRef.current = {
        kind: "press",
        anchor: toNormalized(e.clientX, e.clientY),
        clientX: e.clientX,
        clientY: e.clientY,
      };
    },
    [closed, toNormalized],
  );

  const handleVertexPointerDown = useCallback(
    (index: number) => (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.stopPropagation();
      // clicking the first point finishes the shape
      if (!closed && index === 0 && points.length >= 3) {
        setClosed(true);
        return;
      }
      e.currentTarget.setPointerCapture(e.pointerId);
      dragRef.current = { kind: "vertex", index };
    },
    [closed, points.length],
  );

  const handleShapePointerDown = useCallback(
    (e: React.PointerEvent<SVGPolygonElement>) => {
      if (e.button !== 0 || !closed) return;
      e.stopPropagation();
      e.currentTarget.setPointerCapture(e.pointerId);
      dragRef.current = {
        kind: "move",
        start: toNormalized(e.clientX, e.clientY),
        points,
      };
    },
    [closed, points, toNormalized],
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      let drag = dragRef.current;
      if (!drag) return;
      const at = toNormalized(e.clientX, e.clientY);

      if (drag.kind === "press") {
        const travelled = Math.hypot(
          e.clientX - drag.clientX,
          e.clientY - drag.clientY,
        );
        // only the start of a shape can be a rectangle
        if (points.length > 0 || travelled < DRAG_THRESHOLD_PX) return;
        drag = { kind: "rect", anchor: drag.anchor };
        dragRef.current = drag;
      }

      if (drag.kind === "rect") {
        setPoints(rectangle(drag.anchor, at));
      } else if (drag.kind === "vertex") {
        const { index } = drag;
        setPoints((current) => current.map((p, i) => (i === index ? at : p)));
      } else if (drag.kind === "move") {
        const xs = drag.points.map(([x]) => x);
        const ys = drag.points.map(([, y]) => y);
        // no further than the frame's edges
        const dx = clamp(
          at[0] - drag.start[0],
          -Math.min(...xs),
          1 - Math.max(...xs),
        );
        const dy = clamp(
          at[1] - drag.start[1],
          -Math.min(...ys),
          1 - Math.max(...ys),
        );
        setPoints(drag.points.map(([x, y]) => [x + dx, y + dy]));
      }
    },
    [points.length, toNormalized],
  );

  const handlePointerUp = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      const drag = dragRef.current;
      dragRef.current = null;
      if (!drag) return;

      if (drag.kind === "press") {
        const { anchor } = drag;
        setPoints((current) => [...current, anchor]);
      } else if (drag.kind === "rect") {
        const [x, y] = toNormalized(e.clientX, e.clientY);
        const [ax, ay] = drag.anchor;
        if (
          Math.abs(x - ax) < MIN_RECT_SIZE ||
          Math.abs(y - ay) < MIN_RECT_SIZE
        ) {
          setPoints([]);
        } else {
          setClosed(true);
        }
      }
    },
    [toNormalized],
  );

  // saving

  const key =
    editing && name === friendlyName(editing) ? editing : zoneKey(name);
  const nameTaken = key !== editing && zones.some((zone) => zone.name === key);
  const available = useCallback(
    (labels: readonly string[]) =>
      labels.filter((label) => tracked.includes(label)),
    [tracked],
  );
  const anyGroup = GROUPS.some(
    (group) => groups[group.key] && available(group.labels).length > 0,
  );

  let blocker = "";
  if (points.length < 3) {
    blocker = "Draw the zone on the frame first.";
  } else if (!/[a-z]/i.test(key)) {
    blocker = "Enter a zone name with at least one letter.";
  } else if (nameTaken) {
    blocker = "A zone with this name already exists on this camera.";
  } else if (!anyGroup) {
    blocker = "Choose at least one object type.";
  }

  const zoneObjects = useCallback(
    (original: string[]) => {
      const chosen = GROUPS.filter((group) => groups[group.key]).flatMap(
        (group) => {
          // a zone limited to, say, only cars stays that way
          const kept = group.labels.filter((label) => original.includes(label));
          return available(kept.length > 0 ? kept : group.labels);
        },
      );
      const grouped: string[] = GROUPS.flatMap((group) => [...group.labels]);
      const others = available(
        original.filter((label) => !grouped.includes(label)),
      );
      return [...chosen, ...others];
    },
    [groups, available],
  );

  const handleSave = useCallback(async () => {
    if (!camera || blocker) return;
    setBusy(true);
    try {
      const url = `highonswift/zones/${camera}`;
      // saving replaces all of a camera's zones, so start from the latest, not
      // from a copy nginx has cached
      const current = (
        await axios.get<CameraZones>(url, {
          headers: { "X-CACHE-BYPASS": 1 },
        })
      ).data.zones;
      const original = current.find((zone) => zone.name === editing);
      const zone = {
        name: key,
        points,
        objects: zoneObjects(original?.objects ?? []),
      };
      const next = original
        ? current.map((other) => (other === original ? zone : other))
        : [...current, zone];
      const res = await axios.put<CameraZones>(url, { zones: next });
      mutateZones(res.data, { revalidate: false });
      mutateConfig();
      clearDraft();
      const message = `Zone "${formatZoneName(key)}" saved on ${camera}.`;
      setSavedMessage(message);
      toast.success(message, { position: "top-center" });
    } catch (err) {
      toast.error(errorDetail(err, "Save failed."), {
        position: "top-center",
      });
    } finally {
      setBusy(false);
    }
  }, [
    camera,
    blocker,
    editing,
    key,
    points,
    zoneObjects,
    mutateZones,
    mutateConfig,
    clearDraft,
  ]);

  const handleDelete = useCallback(
    async (zoneName: string) => {
      setBusy(true);
      try {
        const res = await axios.delete<CameraZones>(
          `highonswift/zones/${camera}/${zoneName}`,
        );
        mutateZones(res.data, { revalidate: false });
        mutateConfig();
        clearDraft();
        setSavedMessage("");
        toast.success(`Zone "${formatZoneName(zoneName)}" deleted.`, {
          position: "top-center",
        });
      } catch (err) {
        toast.error(errorDetail(err, "Delete failed."), {
          position: "top-center",
        });
      } finally {
        setBusy(false);
      }
    },
    [camera, mutateZones, mutateConfig, clearDraft],
  );

  // the zone being edited is drawn from the draft instead
  const shownZones = zones.filter((zone) => zone.name !== editing);

  return (
    // in narrower windows the zone pop-ups cover the panel: the bottom padding
    // leaves room to scroll its buttons above them
    <div className="flex size-full flex-col gap-4 overflow-y-auto p-4 max-[1503px]:pb-80">
      <Toaster position="top-center" closeButton={true} />
      <div className="flex items-center gap-2">
        <LuPentagon className="size-6" />
        <h1 className="text-lg font-semibold">Zones</h1>
      </div>

      {/* camera selector bar */}
      <div className="flex flex-wrap items-center gap-2">
        <Select value={camera} onValueChange={selectCamera}>
          <SelectTrigger className="w-56" aria-label="Camera">
            <SelectValue placeholder="Select a camera" />
          </SelectTrigger>
          <SelectContent>
            {cameraNames.map((cameraName) => (
              <SelectItem key={cameraName} value={cameraName}>
                {cameraName}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <button
          type="button"
          onClick={() => setCacheBust(Date.now())}
          className="ml-auto flex items-center gap-1 rounded bg-background_alt px-3 py-1.5 text-sm font-medium text-primary hover:bg-secondary-highlight"
        >
          <MdRefresh className="size-4" />
          Refresh Frame
        </button>
      </div>

      <div className="rounded border border-amber-500/60 bg-amber-500/10 px-3 py-2 text-sm text-primary">
        A person, vehicle or animal entering a saved zone is alerted
        automatically in the{" "}
        {isAdmin ? (
          <Link to="/intelligence" className="font-semibold underline">
            Intelligence
          </Link>
        ) : (
          <span className="font-semibold">Intelligence</span>
        )}{" "}
        tab{isAdmin ? "." : ", which admins can see."}
      </div>

      {config && cameraNames.length === 0 && (
        <div className="text-sm text-secondary-foreground">
          No cameras are configured.
        </div>
      )}

      {camera && (
        <div className="flex flex-col gap-4 lg:flex-row">
          {/* interactive snapshot canvas. self-start keeps the overlay the
              same size as the frame beside a taller panel */}
          <div
            ref={containerRef}
            className={cn(
              "relative w-full max-w-3xl touch-none select-none self-start overflow-hidden rounded border border-secondary-highlight bg-black",
              !closed && "cursor-crosshair",
            )}
            onPointerDown={handleFramePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
          >
            <img
              src={`${baseUrl}api/${camera}/latest.jpg?t=${cacheBust}`}
              alt={`Latest snapshot from ${camera}`}
              className="block w-full"
              draggable={false}
            />

            <svg
              viewBox="0 0 1 1"
              preserveAspectRatio="none"
              className="absolute inset-0 size-full"
            >
              {shownZones.map((zone) => (
                <polygon
                  key={zone.name}
                  points={svgPoints(zone.points)}
                  fill={zone.color}
                  fillOpacity={0.2}
                  stroke={zone.color}
                  strokeWidth={2}
                  vectorEffect="non-scaling-stroke"
                  className="pointer-events-none"
                />
              ))}
              {points.length > 1 && (
                <polygon
                  points={svgPoints(points)}
                  fill="#facc15"
                  fillOpacity={0.25}
                  stroke="#facc15"
                  strokeWidth={2}
                  strokeDasharray={closed ? undefined : "6 4"}
                  vectorEffect="non-scaling-stroke"
                  onPointerDown={handleShapePointerDown}
                  className={cn(closed && "cursor-move")}
                />
              )}
            </svg>

            {shownZones.map((zone) => (
              <span
                key={zone.name}
                className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 whitespace-nowrap rounded px-1.5 py-0.5 text-xs font-bold text-white [text-shadow:0_1px_2px_black]"
                style={{
                  left: `${(zone.points.reduce((sum, [x]) => sum + x, 0) / zone.points.length) * 100}%`,
                  top: `${(zone.points.reduce((sum, [, y]) => sum + y, 0) / zone.points.length) * 100}%`,
                  backgroundColor: zone.color,
                }}
              >
                {friendlyName(zone.name)}
              </span>
            ))}

            {points.map(([x, y], index) => (
              <div
                key={index}
                onPointerDown={handleVertexPointerDown(index)}
                className={cn(
                  "absolute size-3.5 -translate-x-1/2 -translate-y-1/2 cursor-pointer rounded-full border border-black bg-yellow-400",
                  !closed &&
                    index === 0 &&
                    points.length >= 3 &&
                    "size-5 border-2 border-white",
                )}
                style={{ left: `${x * 100}%`, top: `${y * 100}%` }}
              />
            ))}
          </div>

          {/* side panel */}
          <div className="flex w-full flex-col gap-4 lg:max-w-xs">
            <div className="flex flex-col gap-3 rounded border border-secondary-highlight p-3">
              <div className="text-sm font-semibold">
                {editing ? `Edit ${friendlyName(editing)}` : "New zone"}
              </div>
              <div className="text-xs text-secondary-foreground">
                Drag on the frame for a rectangle, or click point by point and
                click the first point to finish. Drag points to adjust. An
                object is in a zone when the bottom middle of its box (its feet
                or wheels) is inside.
              </div>

              {!closed && points.length > 0 && (
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={points.length < 3}
                    onClick={() => setClosed(true)}
                    className="rounded bg-background_alt px-2 py-1 text-xs font-medium text-primary hover:bg-secondary-highlight disabled:opacity-50"
                  >
                    Finish shape
                  </button>
                  <button
                    type="button"
                    onClick={() => setPoints((current) => current.slice(0, -1))}
                    className="rounded bg-background_alt px-2 py-1 text-xs font-medium text-primary hover:bg-secondary-highlight"
                  >
                    Undo point
                  </button>
                </div>
              )}

              <label className="flex flex-col gap-1 text-sm">
                Zone Name
                <input
                  type="text"
                  value={name}
                  maxLength={64}
                  placeholder="Restricted Area"
                  onChange={(e) => setName(e.target.value)}
                  className="rounded border border-secondary-highlight bg-background px-2 py-1.5 text-sm text-primary"
                />
              </label>

              <fieldset className="flex flex-col gap-1">
                <legend className="mb-1 text-sm">Alert on</legend>
                <div className="flex gap-2">
                  {GROUPS.map((group) => {
                    const trackedHere = available(group.labels).length > 0;
                    const on = groups[group.key] && trackedHere;
                    return (
                      <button
                        key={group.key}
                        type="button"
                        aria-pressed={on}
                        disabled={!trackedHere}
                        title={
                          trackedHere
                            ? available(group.labels).join(", ")
                            : `${camera} does not track any`
                        }
                        onClick={() =>
                          setGroups((current) => ({
                            ...current,
                            [group.key]: !current[group.key],
                          }))
                        }
                        className={cn(
                          "rounded px-3 py-1.5 text-sm font-medium transition-colors disabled:opacity-40",
                          on
                            ? "bg-selected text-white"
                            : "bg-background_alt text-primary hover:bg-secondary-highlight",
                        )}
                      >
                        {group.title}
                      </button>
                    );
                  })}
                </div>
              </fieldset>

              <button
                type="button"
                disabled={!!blocker || busy}
                onClick={handleSave}
                className={cn(
                  "rounded px-3 py-2 text-sm font-medium text-white",
                  !blocker && !busy
                    ? "bg-selected hover:opacity-90"
                    : "cursor-not-allowed bg-secondary-highlight text-secondary-foreground",
                )}
              >
                Save Zone
              </button>
              {blocker && (points.length > 0 || name) && (
                <div className="text-xs text-secondary-foreground">
                  {blocker}
                </div>
              )}
              {(points.length > 0 || editing) && (
                <button
                  type="button"
                  onClick={clearDraft}
                  className="rounded bg-background_alt px-3 py-2 text-sm font-medium text-primary hover:bg-secondary-highlight"
                >
                  {editing ? "Cancel edit" : "Clear shape"}
                </button>
              )}
            </div>

            {savedMessage && (
              <div
                role="status"
                className="rounded bg-green-700 px-3 py-2 text-sm font-medium text-white"
              >
                {savedMessage} It is live now.
              </div>
            )}

            <div className="flex flex-col gap-2">
              <div className="text-sm font-semibold">Saved zones</div>
              {loadError && (
                <div className="text-sm text-danger">
                  {errorDetail(loadError, "Could not load the zones.")}
                </div>
              )}
              {!loadError && zones.length === 0 && (
                <div className="text-sm text-secondary-foreground">
                  No zones on this camera yet.
                </div>
              )}
              {zones.map((zone) => (
                <div
                  key={zone.name}
                  className={cn(
                    "flex items-center gap-2 rounded border border-secondary-highlight p-2",
                    zone.name === editing && "border-yellow-400",
                  )}
                >
                  <span
                    className="size-3 shrink-0 rounded-sm"
                    style={{ backgroundColor: zone.color }}
                  />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-sm font-medium">
                      {friendlyName(zone.name)}
                    </div>
                    <div className="truncate text-xs text-secondary-foreground">
                      {objectSummary(zone.objects)}
                      {!zone.enabled && " (disabled)"}
                    </div>
                  </div>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => editZone(zone)}
                    className="rounded bg-background_alt px-2 py-1 text-xs font-medium text-primary hover:bg-secondary-highlight"
                  >
                    Edit
                  </button>
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      confirmDelete === zone.name
                        ? handleDelete(zone.name)
                        : setConfirmDelete(zone.name)
                    }
                    className={cn(
                      "rounded px-2 py-1 text-xs font-medium",
                      confirmDelete === zone.name
                        ? "bg-destructive text-destructive-foreground"
                        : "bg-background_alt text-primary hover:bg-secondary-highlight",
                    )}
                  >
                    {confirmDelete === zone.name ? "Confirm" : "Delete"}
                  </button>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
