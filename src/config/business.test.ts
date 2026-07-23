import { describe, expect, it } from "vitest";
import {
  assertConfigured,
  business,
  ConfigError,
  listNotStatedFields,
  NOT_STATED,
  type BusinessConfig,
} from "@/config/business";

const configuredFixture: BusinessConfig = {
  name: "Test Drain Service",
  legalName: "Test Drain Service LLC",
  licenseNumber: "TEST-000",
  phone: { digits: "15555550123", display: "(555) 555-0123" },
  email: "book@example.test",
  timezone: "America/New_York",
  serviceAreaZips: ["10001", "10002"],
  hours: {
    sun: { closed: true },
    mon: { closed: false, open: "08:00", close: "17:00" },
    tue: { closed: false, open: "08:00", close: "17:00" },
    wed: { closed: false, open: "08:00", close: "17:00" },
    thu: { closed: false, open: "08:00", close: "17:00" },
    fri: { closed: false, open: "08:00", close: "17:00" },
    sat: { closed: true },
  },
  emergencyLine: true,
  insuranceStatement: "Licensed and insured in the state of operation.",
};

describe("business config", () => {
  it("ships with every owner field unset", () => {
    const missing = listNotStatedFields(business);
    expect(missing).toContain("name");
    expect(missing).toContain("phone");
    expect(missing).toContain("timezone");
    expect(missing).toContain("serviceAreaZips");
    expect(missing).toContain("hours");
    expect(missing).toContain("insuranceStatement");
    expect(business.name).toBe(NOT_STATED);
  });

  it("assertConfigured throws a ConfigError naming missing fields", () => {
    expect(() => assertConfigured(business)).toThrow(ConfigError);
    let captured: unknown = null;
    try {
      assertConfigured(business);
    } catch (error) {
      captured = error;
    }
    if (!(captured instanceof ConfigError)) {
      throw new Error("expected a ConfigError");
    }
    expect(captured.missingFields).toContain("licenseNumber");
    expect(captured.missingFields.length).toBeGreaterThan(0);
  });

  it("passes once every field is supplied", () => {
    expect(listNotStatedFields(configuredFixture)).toEqual([]);
    expect(() => assertConfigured(configuredFixture)).not.toThrow();
  });
});
