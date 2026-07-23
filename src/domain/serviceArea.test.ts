import { describe, expect, it } from "vitest";
import { isInServiceArea } from "@/domain/serviceArea";
import type { BusinessConfig } from "@/config/business";

function withZips(zips: readonly string[]): BusinessConfig {
  return {
    name: "Test",
    legalName: "Test",
    licenseNumber: "T",
    phone: { digits: "15555550123", display: "(555) 555-0123" },
    email: "book@example.test",
    timezone: "America/New_York",
    serviceAreaZips: zips,
    hours: {
      sun: { closed: true },
      mon: { closed: true },
      tue: { closed: true },
      wed: { closed: true },
      thu: { closed: true },
      fri: { closed: true },
      sat: { closed: true },
    },
    emergencyLine: false,
    insuranceStatement: "Insured.",
  };
}

describe("isInServiceArea", () => {
  it("reports unknown-config when no ZIPs are set", () => {
    const result = isInServiceArea("10001", withZips([]));
    expect(result.status).toBe("unknown-config");
  });

  it("reports in-area for a listed ZIP", () => {
    const result = isInServiceArea("10001", withZips(["10001", "10002"]));
    expect(result.status).toBe("in-area");
  });

  it("normalizes a plus-four ZIP before matching", () => {
    const result = isInServiceArea("10001-1234", withZips(["10001"]));
    expect(result.status).toBe("in-area");
    if (result.status !== "in-area") {
      throw new Error("expected in-area");
    }
    expect(result.zip).toBe("10001");
  });

  it("reports out-of-area with a call fallback reason for an unlisted ZIP", () => {
    const result = isInServiceArea("99999", withZips(["10001"]));
    expect(result.status).toBe("out-of-area");
    if (result.status !== "out-of-area") {
      throw new Error("expected out-of-area");
    }
    expect(result.fallbackReason.length).toBeGreaterThan(0);
  });
});
