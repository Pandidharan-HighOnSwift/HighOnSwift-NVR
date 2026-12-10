import { useEffect } from "react";
import { toast } from "sonner";
import { Toaster } from "@/components/ui/sonner";
import {
  ANALYTICS_ALERT_EVENT,
  AlertMessage,
  analyticsSocketUrl,
} from "@/lib/analytics";

// Alerts have their own toaster, as there is no app-wide one. A toaster with an
// id only shows the toasts sent to it, so page toasts never appear twice.
const ALERT_TOASTER_ID = "analytics-alerts";
const TOAST_OPTIONS = { toasterId: ALERT_TOASTER_ID, duration: 6000 };
const MIN_RECONNECT_DELAY_MS = 1000;
// the analytics-engine is optional, so a box without it is retried slowly
const MAX_RECONNECT_DELAY_MS = 60000;

function showToast(message: AlertMessage) {
  switch (message.type) {
    case "face_hidden":
      toast.warning("Face hidden", {
        ...TOAST_OPTIONS,
        id: message.entry.event_id,
        description: message.entry.message,
      });
      break;
    case "vehicle_plate":
      toast.info(`Vehicle ${message.plate}`, {
        ...TOAST_OPTIONS,
        id: message.entry.event_id,
        description: message.entry.message,
      });
      break;
    case "cross_camera":
      toast.info(`Person #${message.person_id} changed camera`, {
        ...TOAST_OPTIONS,
        id: `cross-camera-${message.event_id}`,
        description: message.summary,
      });
      break;
    case "log":
      // only people and animals are announced, as the other kinds have alerts
      if (
        message.entry.category === "person" ||
        message.entry.category === "animal"
      ) {
        toast(message.entry.category === "person" ? "Person" : "Animal", {
          ...TOAST_OPTIONS,
          id: message.entry.event_id,
          description: message.entry.message,
        });
      }
      break;
    default:
      break;
  }
}

/**
 * Listens to the analytics-engine's /ws/alerts and pops up a toast for each
 * alert. Mount it once at the root, so alerts show on every page, including the
 * Live page with all cameras.
 */
export default function AlertToastListener() {
  useEffect(() => {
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

      socket.onmessage = (event: MessageEvent<string>) => {
        let message: AlertMessage;
        try {
          message = JSON.parse(event.data) as AlertMessage;
        } catch {
          return;
        }
        showToast(message);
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
      socket?.close();
    };
  }, []);

  return <Toaster id={ALERT_TOASTER_ID} position="top-right" closeButton />;
}
