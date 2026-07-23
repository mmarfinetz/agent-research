import { NOT_STATED, type Configurable, type Weekday, type WeekHours } from "@/config/business";

export interface ArrivalWindow {
  readonly id: string;
  readonly dayLabel: string; // "Fri, Jul 24"
  readonly startLabel: string; // "8:00 AM"
  readonly endLabel: string; // "11:00 AM"
  readonly startIso: string;
  readonly endIso: string;
}

export type SlotResult =
  | { readonly status: "ok"; readonly windows: readonly ArrivalWindow[] }
  | { readonly status: "unknown-config"; readonly reason: string };

export interface SlotOptions {
  /** Injected clock. Output is fully determined by this instant. */
  readonly now: Date;
  readonly timezone: Configurable<string>;
  readonly hours: WeekHours;
  readonly days: number;
  readonly leadTimeMinutes: number;
  readonly windowHours: number;
}

const MINUTES_PER_HOUR = 60;
const MS_PER_MINUTE = 60000;

const WEEKDAY_KEYS: readonly Weekday[] = [
  "sun",
  "mon",
  "tue",
  "wed",
  "thu",
  "fri",
  "sat",
];

const WEEKDAY_SHORT_TO_INDEX: Readonly<Record<string, number>> = {
  Sun: 0,
  Mon: 1,
  Tue: 2,
  Wed: 3,
  Thu: 4,
  Fri: 5,
  Sat: 6,
};

interface ZonedParts {
  readonly year: number;
  readonly month: number;
  readonly day: number;
  readonly hour: number;
  readonly minute: number;
  readonly second: number;
  readonly weekdayIndex: number;
}

/**
 * Generate arrival windows for the next N days from the configured hours.
 * Fails closed when the timezone is not configured. Windows land in daytime
 * business hours, so the single timezone-offset lookup is exact (no DST-gap
 * ambiguity, which only affects the small hours).
 */
export function generateArrivalWindows(options: SlotOptions): SlotResult {
  if (options.timezone === NOT_STATED) {
    return {
      status: "unknown-config",
      reason: "The timezone is not configured, so arrival windows cannot be generated.",
    };
  }
  const timezone = options.timezone;
  const windows: ArrivalWindow[] = [];
  const earliestStartMs = options.now.getTime() + options.leadTimeMinutes * MS_PER_MINUTE;
  const base = zonedParts(options.now, timezone);

  for (let dayOffset = 0; dayOffset < options.days; dayOffset += 1) {
    // Anchor at local noon to read the real calendar date back from Intl.
    const anchor = new Date(
      Date.UTC(base.year, base.month - 1, base.day + dayOffset, 12, 0, 0),
    );
    const local = zonedParts(anchor, timezone);
    const dayHours = options.hours[WEEKDAY_KEYS[local.weekdayIndex]];
    if (
      dayHours.closed ||
      typeof dayHours.open !== "string" ||
      typeof dayHours.close !== "string"
    ) {
      continue;
    }
    const openMinute = parseHhMm(dayHours.open);
    const closeMinute = parseHhMm(dayHours.close);
    if (openMinute === null || closeMinute === null) {
      continue;
    }
    const stepMinutes = options.windowHours * MINUTES_PER_HOUR;
    for (
      let startMinute = openMinute;
      startMinute + stepMinutes <= closeMinute;
      startMinute += stepMinutes
    ) {
      const endMinute = startMinute + stepMinutes;
      const startInstant = wallTimeToInstant(local.year, local.month, local.day, startMinute, timezone);
      if (startInstant.getTime() < earliestStartMs) {
        continue;
      }
      const endInstant = wallTimeToInstant(local.year, local.month, local.day, endMinute, timezone);
      windows.push({
        id: buildWindowId(local.year, local.month, local.day, startMinute),
        dayLabel: formatDayLabel(startInstant, timezone),
        startLabel: formatTimeLabel(startInstant, timezone),
        endLabel: formatTimeLabel(endInstant, timezone),
        startIso: startInstant.toISOString(),
        endIso: endInstant.toISOString(),
      });
    }
  }
  return { status: "ok", windows };
}

const PART_FORMATTER_CACHE = new Map<string, Intl.DateTimeFormat>();

function partsFormatter(timezone: string): Intl.DateTimeFormat {
  const cached = PART_FORMATTER_CACHE.get(timezone);
  if (cached !== undefined) {
    return cached;
  }
  const formatter = new Intl.DateTimeFormat("en-US", {
    timeZone: timezone,
    hourCycle: "h23",
    weekday: "short",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
  PART_FORMATTER_CACHE.set(timezone, formatter);
  return formatter;
}

function zonedParts(instant: Date, timezone: string): ZonedParts {
  const parts = partsFormatter(timezone).formatToParts(instant);
  let year = 0;
  let month = 1;
  let day = 1;
  let hour = 0;
  let minute = 0;
  let second = 0;
  let weekdayIndex = 0;
  for (const part of parts) {
    if (part.type === "year") year = Number(part.value);
    else if (part.type === "month") month = Number(part.value);
    else if (part.type === "day") day = Number(part.value);
    else if (part.type === "hour") hour = Number(part.value);
    else if (part.type === "minute") minute = Number(part.value);
    else if (part.type === "second") second = Number(part.value);
    else if (part.type === "weekday") weekdayIndex = WEEKDAY_SHORT_TO_INDEX[part.value];
  }
  return { year, month, day, hour, minute, second, weekdayIndex };
}

function offsetMinutes(instant: Date, timezone: string): number {
  const p = zonedParts(instant, timezone);
  const asUtc = Date.UTC(p.year, p.month - 1, p.day, p.hour, p.minute, p.second);
  return Math.round((asUtc - instant.getTime()) / MS_PER_MINUTE);
}

function wallTimeToInstant(
  year: number,
  month: number,
  day: number,
  minuteOfDay: number,
  timezone: string,
): Date {
  const hour = Math.trunc(minuteOfDay / MINUTES_PER_HOUR);
  const minute = minuteOfDay % MINUTES_PER_HOUR;
  const guessUtcMs = Date.UTC(year, month - 1, day, hour, minute, 0);
  const offset = offsetMinutes(new Date(guessUtcMs), timezone);
  return new Date(guessUtcMs - offset * MS_PER_MINUTE);
}

function parseHhMm(value: string): number | null {
  const match = /^(\d{2}):(\d{2})$/.exec(value);
  if (match === null) {
    return null;
  }
  const hours = Number(match[1]);
  const minutes = Number(match[2]);
  if (hours < 0 || hours > 23 || minutes < 0 || minutes > 59) {
    return null;
  }
  return hours * MINUTES_PER_HOUR + minutes;
}

function pad2(value: number): string {
  return value < 10 ? `0${value}` : `${value}`;
}

function buildWindowId(year: number, month: number, day: number, minuteOfDay: number): string {
  const hour = Math.trunc(minuteOfDay / MINUTES_PER_HOUR);
  const minute = minuteOfDay % MINUTES_PER_HOUR;
  return `${year}-${pad2(month)}-${pad2(day)}T${pad2(hour)}${pad2(minute)}`;
}

function formatDayLabel(instant: Date, timezone: string): string {
  return new Intl.DateTimeFormat("en-US", {
    timeZone: timezone,
    weekday: "short",
    month: "short",
    day: "numeric",
  }).format(instant);
}

function formatTimeLabel(instant: Date, timezone: string): string {
  return new Intl.DateTimeFormat("en-US", {
    timeZone: timezone,
    hour: "numeric",
    minute: "2-digit",
    hour12: true,
  }).format(instant);
}
