import { describe, expect, it } from "vitest";
import { bookingSchema, scoreUpsellPotential, type BookingRequest } from "@/domain/booking";
import { DRAIN_CABLING_ID, SEWER_CAMERA_INSPECTION_ID } from "@/config/services";

function baseRequest(overrides: Partial<BookingRequest> = {}): BookingRequest {
  return {
    serviceId: SEWER_CAMERA_INSPECTION_ID,
    zip: "10001",
    fullName: "Sample Homeowner",
    phone: "5555550123",
    email: undefined,
    streetAddress: "1 Test Street",
    arrivalWindowId: "2026-07-24T0800",
    ...overrides,
  };
}

describe("bookingSchema", () => {
  it("accepts a valid booking and strips phone formatting", () => {
    const parsed = bookingSchema.parse({
      serviceId: DRAIN_CABLING_ID,
      zip: "10001",
      fullName: "Sample Homeowner",
      phone: "(555) 555-0123",
      email: "",
      streetAddress: "1 Test Street",
      arrivalWindowId: "2026-07-24T0800",
    });
    expect(parsed.phone).toBe("5555550123");
    expect(parsed.email).toBeUndefined();
  });

  it("rejects a short ZIP and a short phone", () => {
    const result = bookingSchema.safeParse({
      serviceId: DRAIN_CABLING_ID,
      zip: "100",
      fullName: "Sample Homeowner",
      phone: "555",
      email: "",
      streetAddress: "1 Test Street",
      arrivalWindowId: "2026-07-24T0800",
    });
    expect(result.success).toBe(false);
  });

  it("keeps a provided email and treats a missing email as blank", () => {
    const withEmail = bookingSchema.parse({
      serviceId: SEWER_CAMERA_INSPECTION_ID,
      zip: "10001",
      fullName: "Sample Homeowner",
      phone: "5555550123",
      email: "person@example.test",
      streetAddress: "1 Test Street",
      arrivalWindowId: "2026-07-24T0800",
    });
    expect(withEmail.email).toBe("person@example.test");

    const withoutEmail = bookingSchema.parse({
      serviceId: SEWER_CAMERA_INSPECTION_ID,
      zip: "10001",
      fullName: "Sample Homeowner",
      phone: "5555550123",
      email: undefined,
      streetAddress: "1 Test Street",
      arrivalWindowId: "2026-07-24T0800",
    });
    expect(withoutEmail.email).toBeUndefined();
  });
});

describe("scoreUpsellPotential", () => {
  it("returns a low score and no follow-ons for a one-off single fixture", () => {
    const assessment = scoreUpsellPotential(
      baseRequest({ scope: "one-fixture", sewageBackup: false, recurrence: "first-time" }),
    );
    expect(assessment.score).toBe(0);
    expect(assessment.recommendedFollowOns).toEqual([]);
  });

  it("flags a mainline profile as high and recommends the repair ladder", () => {
    const assessment = scoreUpsellPotential(
      baseRequest({ scope: "whole-house", sewageBackup: true, recurrence: "keeps-happening" }),
    );
    expect(assessment.score).toBe(85);
    expect(assessment.recommendedFollowOns).toContain("cured-in-place-lining");
    expect(assessment.signals.length).toBeGreaterThan(0);
  });

  it("adds a camera-upsell signal when cabling is chosen for a recurring problem", () => {
    const assessment = scoreUpsellPotential(
      baseRequest({ serviceId: DRAIN_CABLING_ID, recurrence: "happened-before" }),
    );
    // happened-before (14) plus cabling-for-recurring (10) equals 24.
    expect(assessment.score).toBe(24);
    expect(assessment.recommendedFollowOns).toEqual(["hydro-jetting"]);
  });

  it("scores a few-fixtures recurring case in the elevated band", () => {
    const assessment = scoreUpsellPotential(
      baseRequest({ scope: "few-fixtures", recurrence: "happened-before" }),
    );
    // few-fixtures (12) plus happened-before (14) equals 26, camera chosen so no cabling weight.
    expect(assessment.score).toBe(26);
    expect(assessment.recommendedFollowOns).toEqual(["hydro-jetting"]);
  });
});
