import { describe, expect, it } from "vitest";
import { generateArrivalWindows, type SlotOptions } from "@/domain/slots";
import { NOT_STATED, type WeekHours } from "@/config/business";

const weekdayOpen = { closed: false, open: "08:00", close: "17:00" } as const;

const businessWeek: WeekHours = {
  sun: { closed: true },
  mon: weekdayOpen,
  tue: weekdayOpen,
  wed: weekdayOpen,
  thu: weekdayOpen,
  fri: weekdayOpen,
  sat: { closed: true },
};

function baseOptions(overrides: Partial<SlotOptions>): SlotOptions {
  return {
    now: new Date("2026-07-24T11:00:00Z"), // 07:00 in America/New_York on a Friday
    timezone: "America/New_York",
    hours: businessWeek,
    days: 7,
    leadTimeMinutes: 120,
    windowHours: 3,
    ...overrides,
  };
}

function windowsOf(result: ReturnType<typeof generateArrivalWindows>) {
  if (result.status !== "ok") {
    throw new Error(`expected ok, received ${result.status}`);
  }
  return result.windows;
}

describe("generateArrivalWindows", () => {
  it("fails closed when the timezone is not configured", () => {
    const result = generateArrivalWindows(baseOptions({ timezone: NOT_STATED }));
    expect(result.status).toBe("unknown-config");
  });

  it("skips closed weekend days", () => {
    const windows = windowsOf(generateArrivalWindows(baseOptions({})));
    expect(windows.length).toBeGreaterThan(0);
    for (const window of windows) {
      expect(window.dayLabel.startsWith("Sat")).toBe(false);
      expect(window.dayLabel.startsWith("Sun")).toBe(false);
    }
  });

  it("excludes windows inside the lead time from now", () => {
    const windows = windowsOf(generateArrivalWindows(baseOptions({ days: 1 })));
    const startLabels = windows.map((window) => window.startLabel);
    // The 8:00 window is within the 2 hour lead time from 07:00 and is dropped.
    expect(startLabels).not.toContain("8:00 AM");
    expect(startLabels).toContain("11:00 AM");
  });

  it("produces three-hour windows within business hours", () => {
    const windows = windowsOf(
      generateArrivalWindows(baseOptions({ days: 4, leadTimeMinutes: 0 })),
    );
    const morning = windows.find((window) => window.startLabel === "8:00 AM");
    expect(morning).toBeDefined();
    if (morning === undefined) {
      throw new Error("expected an 8:00 AM window");
    }
    expect(morning.endLabel).toBe("11:00 AM");
  });

  it("is deterministic for a fixed clock", () => {
    const first = generateArrivalWindows(baseOptions({}));
    const second = generateArrivalWindows(baseOptions({}));
    expect(first).toEqual(second);
  });

  it("skips days whose hours do not parse or open without times", () => {
    const brokenWeek: WeekHours = {
      ...businessWeek,
      mon: { closed: false, open: "0800", close: "1700" }, // no colon, unparsable
      tue: { closed: false }, // open flag without times
      wed: { closed: false, open: "25:00", close: "26:00" }, // out of range
    };
    const windows = windowsOf(
      generateArrivalWindows(
        baseOptions({ hours: brokenWeek, days: 7, leadTimeMinutes: 0 }),
      ),
    );
    for (const window of windows) {
      expect(window.dayLabel.startsWith("Mon")).toBe(false);
      expect(window.dayLabel.startsWith("Tue")).toBe(false);
      expect(window.dayLabel.startsWith("Wed")).toBe(false);
    }
  });
});
