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
