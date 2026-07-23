import { randomUUID } from "node:crypto";
import { NextResponse } from "next/server";
import { bookingSchema } from "@/domain/booking";

// Minimal server route. Phase 5 attaches the upsell assessment and the sink.
export async function POST(request: Request): Promise<NextResponse> {
  const body: unknown = await request.json().catch(() => null);
  const parsed = bookingSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json(
      { error: "The booking details did not validate." },
      { status: 422 },
    );
  }
  const submissionId = randomUUID();
  return NextResponse.json({ submissionId });
}
