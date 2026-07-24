// Business facts live in this one file. The owner fills in real values here.
// Unknown values are the literal string NOT_STATED. Never guess a price, phone
// number, license number, service radius, or hour of operation.

export const NOT_STATED = "NOT_STATED";
export type NotStated = typeof NOT_STATED;

/** A value the owner supplies, or NOT_STATED until they do. */
export type Configurable<T> = T | NotStated;

export const WEEKDAYS = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"] as const;
export type Weekday = (typeof WEEKDAYS)[number];

/** Hours for a single weekday. Times are 24h "HH:MM" in the business timezone. */
export interface DayHours {
  readonly closed: boolean;
  readonly open?: string;
  readonly close?: string;
}

export type WeekHours = Readonly<Record<Weekday, DayHours>>;

export interface Phone {
  /** Digits only, including country code, for tel: links. Example "13135550123". */
  readonly digits: string;
  /** Display form for humans. Example "(313) 555-0123". */
  readonly display: string;
}

export interface BusinessConfig {
  readonly name: Configurable<string>;
  readonly legalName: Configurable<string>;
  readonly licenseNumber: Configurable<string>;
  readonly phone: Configurable<Phone>;
  readonly email: Configurable<string>;
  /** IANA timezone, example "America/Detroit". Arrival windows fail closed without it. */
  readonly timezone: Configurable<string>;
  readonly serviceAreaZips: readonly string[];
  readonly hours: WeekHours;
  readonly emergencyLine: boolean;
  readonly insuranceStatement: Configurable<string>;
}

const CLOSED: DayHours = { closed: true };

// Owner: replace every NOT_STATED and the empty values below with real facts.
export const business: BusinessConfig = {
  name: NOT_STATED,
  legalName: NOT_STATED,
  licenseNumber: NOT_STATED,
  phone: NOT_STATED,
  email: NOT_STATED,
  timezone: NOT_STATED,
  serviceAreaZips: [],
  hours: {
    sun: CLOSED,
    mon: CLOSED,
    tue: CLOSED,
    wed: CLOSED,
    thu: CLOSED,
    fri: CLOSED,
    sat: CLOSED,
  },
  emergencyLine: false,
  insuranceStatement: NOT_STATED,
} as const;

function dayHasOpenHours(day: DayHours): boolean {
  return (
    day.closed === false &&
    typeof day.open === "string" &&
    typeof day.close === "string"
  );
}

function hoursConfigured(hours: WeekHours): boolean {
  for (const key of WEEKDAYS) {
    if (dayHasOpenHours(hours[key])) {
      return true;
    }
  }
  return false;
}

/** Returns the field names still set to NOT_STATED (or still empty). */
export function listNotStatedFields(config: BusinessConfig = business): string[] {
  const missing: string[] = [];
  if (config.name === NOT_STATED) missing.push("name");
  if (config.legalName === NOT_STATED) missing.push("legalName");
  if (config.licenseNumber === NOT_STATED) missing.push("licenseNumber");
  if (config.phone === NOT_STATED) missing.push("phone");
  if (config.email === NOT_STATED) missing.push("email");
  if (config.timezone === NOT_STATED) missing.push("timezone");
  if (config.serviceAreaZips.length === 0) missing.push("serviceAreaZips");
  if (!hoursConfigured(config.hours)) missing.push("hours");
  if (config.insuranceStatement === NOT_STATED) missing.push("insuranceStatement");
  return missing;
}

export class ConfigError extends Error {
  readonly missingFields: readonly string[];
  constructor(missingFields: readonly string[]) {
    super(
      `Business config is incomplete. Fill these fields in src/config/business.ts: ${missingFields.join(", ")}`,
    );
    this.name = "ConfigError";
    this.missingFields = missingFields;
  }
}

/** Throws a ConfigError naming every field the owner still needs to fill. */
export function assertConfigured(config: BusinessConfig = business): void {
  const missing = listNotStatedFields(config);
  if (missing.length > 0) {
    throw new ConfigError(missing);
  }
}

/** Narrowing guard: true when the owner has supplied a real value. */
export function isStated<T>(value: Configurable<T>): value is T {
  return value !== NOT_STATED;
}

function envOrKeep(
  value: string | undefined,
  fallback: Configurable<string>,
): Configurable<string> {
  return value !== undefined && value.trim() !== "" ? value.trim() : fallback;
}

function resolvePhone(
  env: Record<string, string | undefined>,
  fallback: Configurable<Phone>,
): Configurable<Phone> {
  const digits = env.BOOKING_PHONE_DIGITS;
  const display = env.BOOKING_PHONE_DISPLAY;
  if (
    digits !== undefined &&
    digits.trim() !== "" &&
    display !== undefined &&
    display.trim() !== ""
  ) {
    return { digits: digits.trim(), display: display.trim() };
  }
  return fallback;
}

function resolveHours(
  env: Record<string, string | undefined>,
  fallback: WeekHours,
): WeekHours {
  const raw = env.BOOKING_WEEKDAY_HOURS;
  if (raw === undefined || raw.trim() === "") {
    return fallback;
  }
  const match = /^(\d{2}:\d{2})-(\d{2}:\d{2})$/.exec(raw.trim());
  if (match === null) {
    return fallback;
  }
  const openDay: DayHours = { closed: false, open: match[1], close: match[2] };
  return {
    sun: CLOSED,
    mon: openDay,
    tue: openDay,
    wed: openDay,
    thu: openDay,
    fri: openDay,
    sat: CLOSED,
  };
}

/**
 * Resolve the business config for the running server. The owner-edited object
 * above is the source of truth; deploy environments (and the e2e suite) may
 * override fields through env vars. Absent env keeps the file value, so an
 * unconfigured deploy still fails closed at NOT_STATED. Server side only.
 */
export function loadBusinessConfig(
  env: Record<string, string | undefined> = process.env,
): BusinessConfig {
  const zipsRaw = env.BOOKING_SERVICE_AREA_ZIPS;
  const serviceAreaZips =
    zipsRaw !== undefined && zipsRaw.trim() !== ""
      ? zipsRaw
          .split(",")
          .map((entry) => entry.trim())
          .filter((entry) => entry.length > 0)
      : business.serviceAreaZips;

  return {
    name: envOrKeep(env.BOOKING_NAME, business.name),
    legalName: envOrKeep(env.BOOKING_LEGAL_NAME, business.legalName),
    licenseNumber: envOrKeep(env.BOOKING_LICENSE_NUMBER, business.licenseNumber),
    phone: resolvePhone(env, business.phone),
    email: envOrKeep(env.BOOKING_EMAIL, business.email),
    timezone: envOrKeep(env.BOOKING_TIMEZONE, business.timezone),
    serviceAreaZips,
    hours: resolveHours(env, business.hours),
    emergencyLine:
      env.BOOKING_EMERGENCY_LINE === "true" ? true : business.emergencyLine,
    insuranceStatement: envOrKeep(env.BOOKING_INSURANCE_STATEMENT, business.insuranceStatement),
  };
}
