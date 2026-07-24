// A thin analytics wrapper with a no-op default. No third party script. An
// owner can call setTracker once on the client to route events to their own
// analytics; until then events are emitted and dropped.

export type AnalyticsEvent =
  | "booking_started"
  | "zip_checked"
  | "service_selected"
  | "situation_completed"
  | "booking_submitted"
  | "booking_failed"
  | "call_clicked";

type TrackFn = (event: AnalyticsEvent, properties?: Record<string, unknown>) => void;

const noop: TrackFn = () => {};

let implementation: TrackFn = noop;

export function setTracker(fn: TrackFn): void {
  implementation = fn;
}

export function track(event: AnalyticsEvent, properties?: Record<string, unknown>): void {
  implementation(event, properties);
}
