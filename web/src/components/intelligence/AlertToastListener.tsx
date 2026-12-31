import { useEffect, useState } from "react";
import { LuX } from "react-icons/lu";
import { cn } from "@/lib/utils";
import {
  ANALYTICS_ALERT_EVENT,
  AlertMessage,
  analyticsSocketUrl,
} from "@/lib/analytics";

const MIN_RECONNECT_DELAY_MS = 1000;
// the analytics-engine is optional, so a box without it is retried slowly
const MAX_RECONNECT_DELAY_MS = 60000;
const ALERT_LIFETIME_MS = 10000;
const MAX_ALERTS_SHOWN = 3;

// a zone_alert from /ws/alerts, which AlertMessage does not describe
type ZoneMessage = {
  type?: string;
  message?: string;
  zones?: string[];
  entry?: { event_id?: string; camera?: string };
};

type ZoneAlert = {
  id: string;
  message: string;
  camera: string;
  zones: string[];
};

// "restricted_area" as "Restricted Area", as the alert message has it
function zoneName(zone: string): string {
  return zone.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function ZoneBadges({
  zones,
  className,
}: {
  zones?: string[];
  className?: string;
}) {
  if (!zones?.length) {
    return null;
  }
  return (
    <div className={cn("flex flex-wrap gap-1", className)}>
      {zones.map((zone) => (
        <span
          key={zone}
          className="inline-block whitespace-nowrap rounded-md bg-amber-500 px-2 py-0.5 text-xs font-bold text-black"
        >
          Zone: {zoneName(zone)}
        </span>
      ))}
    </div>
  );
}

/**
 * Listens to the analytics-engine's /ws/alerts and tells open pages to refresh
 * on every alert. Mount it once at the root.
 *
 * Only something entering a zone pops up: pop-ups are kept for what needs
 * attention at once.
 */
export default function AlertToastListener() {
  const [alerts, setAlerts] = useState<ZoneAlert[]>([]);

  const dismiss = (id: string) =>
    setAlerts((shown) => shown.filter((alert) => alert.id !== id));

  useEffect(() => {
    const expiries = new Set<ReturnType<typeof setTimeout>>();
    let socket: WebSocket | undefined;
    let reconnectTimer: ReturnType<typeof setTimeout> | undefined;
    let delay = MIN_RECONNECT_DELAY_MS;
    let stopped = false;

    const connect = () => {
      if (stopped) {
        return;
      }

      socket = new WebSocket(analyticsSocketUrl());

      socket.onopen = () => {
        delay = MIN_RECONNECT_DELAY_MS;
      };

      const popUp = (message: ZoneMessage) => {
        const id = message.entry?.event_id;
        if (message.type !== "zone_alert" || !id || !message.zones?.length) {
          return;
        }
        const alert = {
          id,
          message: message.message ?? "",
          camera: message.entry?.camera ?? "",
          zones: message.zones,
        };
        setAlerts((shown) =>
          [alert, ...shown.filter((other) => other.id !== id)].slice(
            0,
            MAX_ALERTS_SHOWN,
          ),
        );
        const expiry = setTimeout(() => {
          expiries.delete(expiry);
          dismiss(id);
        }, ALERT_LIFETIME_MS);
        expiries.add(expiry);
      };

      socket.onmessage = (event: MessageEvent<string>) => {
        let message: AlertMessage;
        try {
          message = JSON.parse(event.data) as AlertMessage;
        } catch {
          return;
        }
        popUp(message as unknown as ZoneMessage);
        window.dispatchEvent(
          new CustomEvent<AlertMessage>(ANALYTICS_ALERT_EVENT, {
            detail: message,
          }),
        );
      };

      socket.onclose = () => {
        if (stopped) {
          return;
        }
        reconnectTimer = setTimeout(connect, delay);
        delay = Math.min(delay * 2, MAX_RECONNECT_DELAY_MS);
      };

      // a failed socket also closes, which schedules the reconnect
      socket.onerror = () => socket?.close();
    };

    connect();

    return () => {
      stopped = true;
      clearTimeout(reconnectTimer);
      expiries.forEach(clearTimeout);
      socket?.close();
    };
  }, []);

  return (
    <div
      aria-live="assertive"
      className="pointer-events-none fixed bottom-12 right-3 z-[100] flex w-80 max-w-[calc(100vw-1.5rem)] flex-col gap-2"
    >
      {alerts.map((alert) => (
        <div
          key={alert.id}
          className="pointer-events-auto rounded-lg border-2 border-amber-500 bg-background p-3 shadow-lg"
        >
          <div className="flex items-start justify-between gap-2">
            <ZoneBadges zones={alert.zones} />
            <button
              type="button"
              aria-label="Dismiss alert"
              onClick={() => dismiss(alert.id)}
              className="text-muted-foreground hover:text-primary"
            >
              <LuX className="size-4" />
            </button>
          </div>
          <div className="mt-1 text-sm font-semibold text-primary">
            {alert.message}
          </div>
          <div className="text-xs text-muted-foreground">{alert.camera}</div>
        </div>
      ))}
    </div>
  );
}
