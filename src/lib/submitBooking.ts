import { randomUUID } from "node:crypto";
import {
  bookingSchema,
  scoreUpsellPotential,
  type BookingRequest,
  type UpsellAssessment,
} from "@/domain/booking";

export interface DispatchPayload {
  readonly submissionId: string;
  readonly request: BookingRequest;
  readonly assessment: UpsellAssessment;
  readonly submittedAt: string;
}

export type SinkResult =
  | { readonly status: "sent" }
  | { readonly status: "sink-unavailable"; readonly reason: string }
  | { readonly status: "send-failed"; readonly reason: string };

export interface BookingSink {
  send(payload: DispatchPayload): Promise<SinkResult>;
}

class WebhookSink implements BookingSink {
  private readonly url: string;

  constructor(url: string) {
    this.url = url;
  }

  async send(payload: DispatchPayload): Promise<SinkResult> {
    try {
      const response = await fetch(this.url, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!response.ok) {
        return { status: "send-failed", reason: `The webhook responded ${response.status}.` };
      }
      return { status: "sent" };
    } catch (error) {
      const reason = error instanceof Error ? error.message : "Unknown webhook error.";
      return { status: "send-failed", reason };
    }
  }
}

class UnavailableSink implements BookingSink {
  private readonly reason: string;

  constructor(reason: string) {
    this.reason = reason;
  }

  async send(): Promise<SinkResult> {
    return { status: "sink-unavailable", reason: this.reason };
  }
}

/**
 * The one real sink, selected by env var. A missing BOOKING_WEBHOOK_URL yields
 * a sink that reports sink-unavailable rather than throwing into the render tree.
 */
export function createWebhookSink(
  env: Record<string, string | undefined> = process.env,
): BookingSink {
  const url = env.BOOKING_WEBHOOK_URL;
  if (url === undefined || url.trim() === "") {
    return new UnavailableSink("BOOKING_WEBHOOK_URL is not set.");
  }
  return new WebhookSink(url.trim());
}

export interface BookingOutcome {
  readonly status: number;
  readonly body: Record<string, unknown>;
}

/**
 * Server-side handler. Re-validates with the same schema (client validation is
 * a courtesy, not a control), attaches the upsell assessment and a submission
 * id, and dispatches through the sink. The assessment goes to dispatch only.
 */
export async function handleBookingRequest(
  body: unknown,
  sink: BookingSink,
): Promise<BookingOutcome> {
  const parsed = bookingSchema.safeParse(body);
  if (!parsed.success) {
    return { status: 422, body: { error: "The booking details did not validate." } };
  }
  const submissionId = randomUUID();
  const assessment = scoreUpsellPotential(parsed.data);
  const payload: DispatchPayload = {
    submissionId,
    request: parsed.data,
    assessment,
    submittedAt: new Date().toISOString(),
  };
  const result = await sink.send(payload);
  if (result.status === "sent") {
    return { status: 200, body: { submissionId } };
  }
  if (result.status === "sink-unavailable") {
    return { status: 503, body: { error: "Booking is not connected to dispatch yet." } };
  }
  return { status: 502, body: { error: "The booking could not be delivered." } };
}
