import { NextResponse } from "next/server";
import { createWebhookSink, handleBookingRequest } from "@/lib/submitBooking";

export async function POST(request: Request): Promise<NextResponse> {
  const body: unknown = await request.json().catch(() => null);
  const outcome = await handleBookingRequest(body, createWebhookSink());
  return NextResponse.json(outcome.body, { status: outcome.status });
}
