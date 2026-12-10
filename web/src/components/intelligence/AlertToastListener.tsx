import { useEffect } from "react";
import {
  ANALYTICS_ALERT_EVENT,
  AlertMessage,
  analyticsSocketUrl,
} from "@/lib/analytics";

const MIN_RECONNECT_DELAY_MS = 1000;
// the analytics-engine is optional, so a box without it is retried slowly
const MAX_RECONNECT_DELAY_MS = 60000;

/**
 * Listens to the analytics-engine's /ws/alerts and tells open pages to refresh
 * on every alert. Mount it once at the root.
 *
 * Nothing pops up: pop-ups are meant for emergencies only, and what counts as
 * one is not defined yet.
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

  return null;
}
