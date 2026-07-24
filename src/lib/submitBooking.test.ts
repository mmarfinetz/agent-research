import { afterEach, describe, expect, it, vi } from "vitest";
import {
  createWebhookSink,
  handleBookingRequest,
  type BookingSink,
  type DispatchPayload,
} from "@/lib/submitBooking";
import type { BookingRequest } from "@/domain/booking";

const request: BookingRequest = {
  serviceId: "drain-cabling",
  zip: "10001",
  fullName: "Sample Homeowner",
  phone: "5555550123",
  email: undefined,
  streetAddress: "1 Test Street",
  arrivalWindowId: "2026-07-24T0800",
};

const payload: DispatchPayload = {
  submissionId: "test-id",
  request,
  assessment: { score: 0, signals: [], recommendedFollowOns: [] },
  submittedAt: "2026-07-23T00:00:00.000Z",
};

const validBody = {
  serviceId: "drain-cabling",
  zip: "10001",
  fullName: "Sample Homeowner",
  phone: "(555) 555-0123",
  email: "",
  streetAddress: "1 Test Street",
  arrivalWindowId: "2026-07-24T0800",
};

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("createWebhookSink", () => {
  it("returns a sink that reports sink-unavailable when the url is not set", async () => {
    const sink = createWebhookSink({});
    const result = await sink.send(payload);
    expect(result.status).toBe("sink-unavailable");
  });

  it("posts to the webhook and reports sent on a 2xx response", async () => {
    const fetchMock = vi.fn(async () => new Response(null, { status: 200 }));
    vi.stubGlobal("fetch", fetchMock);
    const sink = createWebhookSink({ BOOKING_WEBHOOK_URL: "https://example.test/hook" });
    const result = await sink.send(payload);
    expect(result.status).toBe("sent");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("reports send-failed on a non-2xx response", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 500 })));
    const sink = createWebhookSink({ BOOKING_WEBHOOK_URL: "https://example.test/hook" });
    const result = await sink.send(payload);
    expect(result.status).toBe("send-failed");
  });

  it("reports send-failed when the request throws", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => {
        throw new Error("network down");
      }),
    );
    const sink = createWebhookSink({ BOOKING_WEBHOOK_URL: "https://example.test/hook" });
    const result = await sink.send(payload);
    expect(result.status).toBe("send-failed");
  });
});

describe("handleBookingRequest", () => {
  const unavailable = createWebhookSink({});
  const sentSink: BookingSink = { send: async () => ({ status: "sent" }) };
  const failingSink: BookingSink = {
    send: async () => ({ status: "send-failed", reason: "x" }),
  };

  it("rejects an invalid body with 422 before touching the sink", async () => {
    const outcome = await handleBookingRequest({ serviceId: "nope" }, sentSink);
    expect(outcome.status).toBe(422);
  });

  it("returns 503 when the sink is unavailable", async () => {
    const outcome = await handleBookingRequest(validBody, unavailable);
    expect(outcome.status).toBe(503);
  });

  it("returns 200 with a submission id when the sink accepts it", async () => {
    const outcome = await handleBookingRequest(validBody, sentSink);
    expect(outcome.status).toBe(200);
    expect(typeof outcome.body.submissionId).toBe("string");
  });

  it("returns 502 when the sink fails to deliver", async () => {
    const outcome = await handleBookingRequest(validBody, failingSink);
    expect(outcome.status).toBe(502);
  });
});
