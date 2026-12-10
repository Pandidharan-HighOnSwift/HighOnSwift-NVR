import { useState } from "react";
import { LuMinus, LuPlus, LuRotateCcw } from "react-icons/lu";
import { TransformComponent, TransformWrapper } from "react-zoom-pan-pinch";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { cn } from "@/lib/utils";
import { Detail, snapshotThumbnailUrl, snapshotUrl } from "@/lib/analytics";

type View = "closeup" | "full";

const VIEWS: { id: View; label: string }[] = [
  { id: "closeup", label: "Close-up" },
  { id: "full", label: "Full frame" },
];

function ZoomButton({
  label,
  onClick,
  children,
}: {
  label: string;
  onClick: () => void;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      onClick={onClick}
      className="rounded-md bg-black/70 p-2 text-white hover:bg-black"
    >
      {children}
    </button>
  );
}

// scroll, pinch or double-click to zoom, drag to move around
function ZoomableSnapshot({
  path,
  view,
  alt,
}: {
  path: string | null;
  view: View;
  alt: string;
}) {
  const [failed, setFailed] = useState(false);
  const src = snapshotUrl(path, view);

  if (!src || failed) {
    return (
      <div className="flex h-[45dvh] items-center justify-center rounded-md bg-secondary text-sm text-muted-foreground">
        No image
      </div>
    );
  }

  return (
    <TransformWrapper maxScale={8} wheel={{ smoothStep: 0.005 }}>
      {({ zoomIn, zoomOut, resetTransform }) => (
        <div className="relative overflow-hidden rounded-md bg-black">
          <TransformComponent
            wrapperStyle={{ width: "100%" }}
            contentStyle={{ width: "100%" }}
          >
            <img
              src={src}
              alt={alt}
              onError={() => setFailed(true)}
              className="h-[45dvh] w-full cursor-zoom-in object-contain"
            />
          </TransformComponent>
          <div className="absolute bottom-2 right-2 flex gap-1">
            <ZoomButton label="Zoom in" onClick={() => zoomIn()}>
              <LuPlus />
            </ZoomButton>
            <ZoomButton label="Zoom out" onClick={() => zoomOut()}>
              <LuMinus />
            </ZoomButton>
            <ZoomButton label="Reset zoom" onClick={() => resetTransform()}>
              <LuRotateCcw />
            </ZoomButton>
          </div>
        </div>
      )}
    </TransformWrapper>
  );
}

function DetailBody({ detail }: { detail: Detail }) {
  const [view, setView] = useState<View>("closeup");
  const [selected, setSelected] = useState(detail.selected ?? 0);
  const compare = detail.images.length === 2;
  const shown = compare ? detail.images : [detail.images[selected]];

  return (
    <>
      <DialogHeader>
        <DialogTitle className="pr-6 text-primary">{detail.title}</DialogTitle>
        <DialogDescription>{detail.description}</DialogDescription>
      </DialogHeader>

      <div className="flex gap-2">
        {VIEWS.map((option) => (
          <button
            key={option.id}
            type="button"
            aria-pressed={view === option.id}
            onClick={() => setView(option.id)}
            className={cn(
              "rounded-full border px-3 py-1 text-xs",
              view === option.id
                ? "border-selected bg-selected text-white"
                : "border-secondary-highlight bg-secondary text-primary",
            )}
          >
            {option.label}
          </button>
        ))}
        <span className="self-center text-xs text-muted-foreground">
          Scroll to zoom, drag to move
        </span>
      </div>

      <div className={cn("grid min-w-0 gap-3", compare && "md:grid-cols-2")}>
        {shown.map((image, index) => (
          <figure key={`${image.path}-${index}-${view}`} className="min-w-0">
            <ZoomableSnapshot
              path={image.path}
              view={view}
              alt={image.caption}
            />
            <figcaption className="mt-1 text-center text-xs text-muted-foreground">
              {image.caption}
            </figcaption>
          </figure>
        ))}
      </div>

      {!compare && detail.images.length > 1 && (
        <div className="scrollbar-container flex min-w-0 gap-2 overflow-x-auto pb-1">
          {detail.images.map((image, index) => (
            <button
              key={`${image.path}-${index}`}
              type="button"
              aria-label={image.caption}
              aria-pressed={selected === index}
              onClick={() => setSelected(index)}
              className={cn(
                "shrink-0 rounded-md border-2 p-1",
                selected === index ? "border-selected" : "border-transparent",
              )}
            >
              <img
                src={snapshotThumbnailUrl(image.path)}
                alt=""
                className="h-14 w-auto rounded"
              />
            </button>
          ))}
        </div>
      )}

      <dl className="grid grid-cols-2 gap-3 text-sm sm:grid-cols-4">
        {detail.facts.map(([name, value]) => (
          <div key={name}>
            <dt className="text-xs text-muted-foreground">{name}</dt>
            <dd className="text-primary">{value}</dd>
          </div>
        ))}
      </dl>
    </>
  );
}

export default function DetailDialog({
  detail,
  onClose,
}: {
  detail: Detail | undefined;
  onClose: () => void;
}) {
  return (
    <Dialog
      open={detail !== undefined}
      onOpenChange={(open) => {
        if (!open) {
          onClose();
        }
      }}
    >
      {detail && (
        <DialogContent className="scrollbar-container max-h-[92dvh] w-[95vw] max-w-4xl grid-cols-1 overflow-y-auto">
          <DetailBody detail={detail} />
        </DialogContent>
      )}
    </Dialog>
  );
}
