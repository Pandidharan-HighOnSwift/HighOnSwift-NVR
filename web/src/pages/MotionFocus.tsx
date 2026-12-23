import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import useSWR from "swr";
import axios from "axios";
import { toast } from "sonner";
import { Toaster } from "@/components/ui/sonner";
import { MdCenterFocusStrong, MdRefresh } from "react-icons/md";
import { baseUrl } from "@/api/baseUrl";
import { cn } from "@/lib/utils";
import { FrigateConfig } from "@/types/frigateConfig";

// [x1, y1, x2, y2], normalized 0.0-1.0
type FocusBox = [number, number, number, number] | null;

type MotionRoi = {
  camera: string;
  osd_exclude_top: number;
  osd_exclude_bottom: number;
  focus_box: FocusBox;
  active_area_pct: number;
};

type Corner = "nw" | "ne" | "sw" | "se";

type DragState =
  | { kind: "corner"; anchorX: number; anchorY: number }
  | {
      kind: "move";
      startPointerX: number;
      startPointerY: number;
      startBox: [number, number, number, number];
    }
  | null;

const MIN_BOX_SIZE = 0.05;

function clamp01(v: number): number {
  return Math.min(1, Math.max(0, v));
}

function sortBox(
  ax: number,
  ay: number,
  bx: number,
  by: number,
): [number, number, number, number] {
  return [Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by)];
}

export default function MotionFocus() {
  const { data: config } = useSWR<FrigateConfig>("config", {
    revalidateOnFocus: false,
  });

  const cameraNames = useMemo(
    () => Object.keys(config?.cameras ?? {}).sort(),
    [config?.cameras],
  );

  const [camera, setCamera] = useState<string>("");
  useEffect(() => {
    if (!camera && cameraNames.length > 0) {
      setCamera(cameraNames[0]);
    }
  }, [camera, cameraNames]);

  const [cacheBust, setCacheBust] = useState(() => Date.now());
  const refreshFrame = useCallback(() => setCacheBust(Date.now()), []);

  // bare relative path, like the rest of the app's useSWR calls -- the
  // shared SWRConfig fetcher (web/src/api/index.tsx) does the axios.get,
  // carrying the same auth cookies / CSRF header as everything else
  const roiKey = camera ? `highonswift/motion-roi/${camera}` : null;
  const {
    data: roi,
    mutate: mutateRoi,
    isLoading: roiLoading,
  } = useSWR<MotionRoi>(roiKey, { revalidateOnFocus: false });

  // local draft, separate from the saved roi, so dragging doesn't hit the
  // network on every pointer move and Save/Reset have something to diff
  const [draftBox, setDraftBox] = useState<FocusBox>(null);
  useEffect(() => {
    setDraftBox(roi?.focus_box ?? null);
  }, [roi?.focus_box, camera]);

  const [saving, setSaving] = useState(false);

  const containerRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<DragState>(null);

  const toNormalized = useCallback((clientX: number, clientY: number) => {
    const el = containerRef.current;
    if (!el) return { x: 0, y: 0 };
    const rect = el.getBoundingClientRect();
    return {
      x: clamp01((clientX - rect.left) / rect.width),
      y: clamp01((clientY - rect.top) / rect.height),
    };
  }, []);

  const handleBackgroundPointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.currentTarget.setPointerCapture(e.pointerId);
      const { x, y } = toNormalized(e.clientX, e.clientY);
      dragRef.current = { kind: "corner", anchorX: x, anchorY: y };
      setDraftBox([x, y, x, y]);
    },
    [toNormalized],
  );

  const handleCornerPointerDown = useCallback(
    (corner: Corner) => (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.stopPropagation();
      e.currentTarget.setPointerCapture(e.pointerId);
      const box = draftBox;
      if (!box) return;
      const [x1, y1, x2, y2] = box;
      const anchor = {
        nw: { x: x2, y: y2 },
        ne: { x: x1, y: y2 },
        sw: { x: x2, y: y1 },
        se: { x: x1, y: y1 },
      }[corner];
      dragRef.current = { kind: "corner", anchorX: anchor.x, anchorY: anchor.y };
    },
    [draftBox],
  );

  const handleBoxPointerDown = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      if (e.button !== 0) return;
      e.stopPropagation();
      e.currentTarget.setPointerCapture(e.pointerId);
      if (!draftBox) return;
      dragRef.current = {
        kind: "move",
        startPointerX: e.clientX,
        startPointerY: e.clientY,
        startBox: draftBox,
      };
    },
    [draftBox],
  );

  const handlePointerMove = useCallback(
    (e: React.PointerEvent<HTMLDivElement>) => {
      const drag = dragRef.current;
      if (!drag) return;

      if (drag.kind === "corner") {
        const { x, y } = toNormalized(e.clientX, e.clientY);
        setDraftBox(sortBox(drag.anchorX, drag.anchorY, x, y));
        return;
      }

      const el = containerRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const dx = (e.clientX - drag.startPointerX) / rect.width;
      const dy = (e.clientY - drag.startPointerY) / rect.height;
      const [x1, y1, x2, y2] = drag.startBox;
      const width = x2 - x1;
      const height = y2 - y1;
      const newX1 = clamp01(Math.min(x1 + dx, 1 - width));
      const newY1 = clamp01(Math.min(y1 + dy, 1 - height));
      setDraftBox([
        Math.max(0, newX1),
        Math.max(0, newY1),
        Math.max(0, newX1) + width,
        Math.max(0, newY1) + height,
      ]);
    },
    [toNormalized],
  );

  const handlePointerUp = useCallback(() => {
    const drag = dragRef.current;
    dragRef.current = null;
    if (!drag) return;

    setDraftBox((box) => {
      if (!box) return box;
      const [x1, y1, x2, y2] = box;
      if (x2 - x1 < MIN_BOX_SIZE || y2 - y1 < MIN_BOX_SIZE) {
        // too small to be a usable box; drop the in-progress draw
        return null;
      }
      return box;
    });
  }, []);

  const isDirty = useMemo(() => {
    const saved = roi?.focus_box ?? null;
    if (saved === null && draftBox === null) return false;
    if (saved === null || draftBox === null) return true;
    return saved.some((v, i) => Math.abs(v - draftBox[i]) > 1e-6);
  }, [roi?.focus_box, draftBox]);

  const canSave =
    !!draftBox &&
    draftBox[2] - draftBox[0] >= MIN_BOX_SIZE &&
    draftBox[3] - draftBox[1] >= MIN_BOX_SIZE &&
    isDirty;

  const canReset = !!roi?.focus_box || !!draftBox;

  const activeAreaPct = useMemo(() => {
    if (draftBox) {
      const [x1, y1, x2, y2] = draftBox;
      return Math.max(0, x2 - x1) * Math.max(0, y2 - y1) * 100;
    }
    if (roi) {
      return Math.max(
        0,
        100 - (roi.osd_exclude_top + roi.osd_exclude_bottom) * 100,
      );
    }
    return 100;
  }, [draftBox, roi]);

  const handleSave = useCallback(async () => {
    if (!camera || !draftBox) return;
    setSaving(true);
    try {
      const res = await axios.put<MotionRoi>(
        `highonswift/motion-roi/${camera}`,
        { focus_box: draftBox },
      );
      mutateRoi(res.data, { revalidate: false });
      toast.success("Focus box saved.", { position: "top-center" });
    } catch (err) {
      const detail = axios.isAxiosError(err)
        ? (err.response?.data?.detail ?? `Save failed (${err.response?.status})`)
        : "Save failed.";
      toast.error(detail, { position: "top-center" });
    } finally {
      setSaving(false);
    }
  }, [camera, draftBox, mutateRoi]);

  const handleResetToDefault = useCallback(async () => {
    if (!camera) return;
    setSaving(true);
    try {
      const res = await axios.delete<MotionRoi>(
        `highonswift/motion-roi/${camera}`,
      );
      mutateRoi(res.data, { revalidate: false });
      setDraftBox(null);
      toast.success("Reset to default timer-safe frame.", {
        position: "top-center",
      });
    } catch (err) {
      const detail = axios.isAxiosError(err)
        ? (err.response?.data?.detail ?? `Reset failed (${err.response?.status})`)
        : "Reset failed.";
      toast.error(detail, { position: "top-center" });
    } finally {
      setSaving(false);
    }
  }, [camera, mutateRoi]);

  return (
    <div className="flex size-full flex-col gap-4 overflow-y-auto p-4">
      <Toaster position="top-center" closeButton={true} />
      <div className="flex items-center gap-2">
        <MdCenterFocusStrong className="size-6" />
        <h1 className="text-lg font-semibold">Motion Focus</h1>
      </div>

      {/* camera selector bar */}
      <div className="flex flex-wrap items-center gap-2">
        {cameraNames.map((name) => (
          <button
            key={name}
            type="button"
            onClick={() => setCamera(name)}
            className={cn(
              "rounded px-3 py-1.5 text-sm font-medium transition-colors",
              name === camera
                ? "bg-selected text-white"
                : "bg-background_alt text-primary hover:bg-secondary-highlight",
            )}
          >
            {name}
          </button>
        ))}
        <button
          type="button"
          onClick={refreshFrame}
          className="ml-auto flex items-center gap-1 rounded bg-background_alt px-3 py-1.5 text-sm font-medium text-primary hover:bg-secondary-highlight"
        >
          <MdRefresh className="size-4" />
          Refresh Frame
        </button>
      </div>

      {!camera && (
        <div className="text-sm text-secondary-foreground">
          No cameras are configured.
        </div>
      )}

      {camera && (
        <div className="flex flex-col gap-4 lg:flex-row">
          {/* interactive snapshot canvas */}
          <div
            ref={containerRef}
            className="relative w-full max-w-3xl touch-none select-none overflow-hidden rounded border border-secondary-highlight bg-black"
            onPointerDown={handleBackgroundPointerDown}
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

            {draftBox ? (
              <>
                {/* dim everything outside the box */}
                <div
                  className="pointer-events-none absolute inset-x-0 top-0 bg-black/60"
                  style={{ height: `${draftBox[1] * 100}%` }}
                />
                <div
                  className="pointer-events-none absolute inset-x-0 bottom-0 bg-black/60"
                  style={{ height: `${(1 - draftBox[3]) * 100}%` }}
                />
                <div
                  className="pointer-events-none absolute left-0 bg-black/60"
                  style={{
                    top: `${draftBox[1] * 100}%`,
                    height: `${(draftBox[3] - draftBox[1]) * 100}%`,
                    width: `${draftBox[0] * 100}%`,
                  }}
                />
                <div
                  className="pointer-events-none absolute right-0 bg-black/60"
                  style={{
                    top: `${draftBox[1] * 100}%`,
                    height: `${(draftBox[3] - draftBox[1]) * 100}%`,
                    width: `${(1 - draftBox[2]) * 100}%`,
                  }}
                />

                {/* the focus box itself, draggable */}
                <div
                  onPointerDown={handleBoxPointerDown}
                  className="absolute cursor-move border-2 border-yellow-400"
                  style={{
                    left: `${draftBox[0] * 100}%`,
                    top: `${draftBox[1] * 100}%`,
                    width: `${(draftBox[2] - draftBox[0]) * 100}%`,
                    height: `${(draftBox[3] - draftBox[1]) * 100}%`,
                  }}
                >
                  {(
                    [
                      ["nw", "-left-1.5 -top-1.5 cursor-nwse-resize"],
                      ["ne", "-right-1.5 -top-1.5 cursor-nesw-resize"],
                      ["sw", "-left-1.5 -bottom-1.5 cursor-nesw-resize"],
                      ["se", "-right-1.5 -bottom-1.5 cursor-nwse-resize"],
                    ] as [Corner, string][]
                  ).map(([corner, posClass]) => (
                    <div
                      key={corner}
                      onPointerDown={handleCornerPointerDown(corner)}
                      className={cn(
                        "absolute size-3 rounded-sm border border-black bg-yellow-400",
                        posClass,
                      )}
                    />
                  ))}
                </div>
              </>
            ) : (
              roi && (
                <>
                  {/* default timer-safe shading: top/bottom OSD bands */}
                  {roi.osd_exclude_top > 0 && (
                    <div
                      className="pointer-events-none absolute inset-x-0 top-0 bg-black/60"
                      style={{ height: `${roi.osd_exclude_top * 100}%` }}
                    />
                  )}
                  {roi.osd_exclude_bottom > 0 && (
                    <div
                      className="pointer-events-none absolute inset-x-0 bottom-0 bg-black/60"
                      style={{ height: `${roi.osd_exclude_bottom * 100}%` }}
                    />
                  )}
                </>
              )
            )}
          </div>

          {/* controls & readout panel */}
          <div className="flex w-full max-w-xs flex-col gap-4">
            <div>
              <span
                className={cn(
                  "inline-block rounded px-2 py-1 text-xs font-semibold",
                  draftBox
                    ? "bg-yellow-400 text-black"
                    : "bg-green-700 text-white",
                )}
              >
                {draftBox ? "Custom Focus Box" : "Default (Timer-Safe)"}
              </span>
            </div>

            <div className="text-sm text-secondary-foreground">
              {roiLoading ? (
                "Loading..."
              ) : (
                <>
                  Active area: {activeAreaPct.toFixed(1)}% of frame (
                  {(100 - activeAreaPct).toFixed(1)}% ignored)
                </>
              )}
            </div>

            <div className="text-xs text-secondary-foreground">
              Click and drag directly on the snapshot to draw a Focus Box.
              Drag its corners to resize, or drag inside it to move it.
            </div>

            <div className="flex flex-col gap-2">
              <button
                type="button"
                disabled={!canSave || saving}
                onClick={handleSave}
                className={cn(
                  "rounded px-3 py-2 text-sm font-medium text-white",
                  canSave && !saving
                    ? "bg-selected hover:opacity-90"
                    : "cursor-not-allowed bg-secondary-highlight text-secondary-foreground",
                )}
              >
                Save Focus Box
              </button>
              <button
                type="button"
                disabled={!canReset || saving}
                onClick={handleResetToDefault}
                className={cn(
                  "rounded px-3 py-2 text-sm font-medium",
                  canReset && !saving
                    ? "bg-background_alt text-primary hover:bg-secondary-highlight"
                    : "cursor-not-allowed bg-background_alt text-secondary-foreground",
                )}
              >
                Reset to Default
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
