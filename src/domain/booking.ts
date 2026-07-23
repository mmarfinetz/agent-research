import { z } from "zod";
import { BOOKABLE_SERVICE_IDS, DRAIN_CABLING_ID, type FollowOnId } from "@/config/services";

// Upsell weights, declared as named constants. Scoring is transparent and rule
// based. The assessment is attached to the dispatch payload server side and is
// never rendered to the customer screen.
const WEIGHT_SCOPE_WHOLE_HOUSE = 30;
const WEIGHT_SCOPE_FEW_FIXTURES = 12;
const WEIGHT_SEWAGE_PRESENT = 25;
const WEIGHT_RECUR_AFTER_SNAKING = 30;
const WEIGHT_RECUR_BEFORE = 14;
const WEIGHT_CABLING_FOR_RECURRING = 10;

const BAND_ELEVATED = 21;
const BAND_HIGH = 46;

export const SCOPE_VALUES = [
  "one-fixture",
  "few-fixtures",
  "whole-house",
  "not-sure",
] as const;
export type Scope = (typeof SCOPE_VALUES)[number];

export const RECURRENCE_VALUES = [
  "first-time",
  "happened-before",
  "keeps-happening",
] as const;
export type Recurrence = (typeof RECURRENCE_VALUES)[number];

export const bookingSchema = z.object({
  serviceId: z.enum(BOOKABLE_SERVICE_IDS),
  zip: z
    .string()
    .trim()
    .regex(/^\d{5}$/, "Enter your 5 digit ZIP code."),
  scope: z.enum(SCOPE_VALUES).optional(),
  sewageBackup: z.boolean().optional(),
  recurrence: z.enum(RECURRENCE_VALUES).optional(),
  fullName: z.string().trim().min(1, "Enter your name so the tech knows who to ask for."),
  phone: z
    .string()
    .trim()
    .transform((value) => value.replace(/\D/g, ""))
    .refine((digits) => /^\d{10}$/.test(digits), "Enter a 10 digit phone number."),
  email: z.preprocess(
    (value) => (typeof value === "string" && value.trim() === "" ? undefined : value),
    z.string().trim().email("Enter a valid email, or leave it blank.").optional(),
  ),
  streetAddress: z.string().trim().min(1, "Enter the street address for the visit."),
  arrivalWindowId: z.string().trim().min(1, "Choose an arrival window."),
});

export type BookingRequest = z.infer<typeof bookingSchema>;

// A looser, transform-free schema for the client form so react-hook-form works
// with clean string types. The canonical bookingSchema above stays the control:
// it is re-run on submit and again server side.
export const bookingFormSchema = z.object({
  serviceId: z.enum(BOOKABLE_SERVICE_IDS),
  zip: z.string().trim().regex(/^\d{5}$/, "Enter your 5 digit ZIP code."),
  scope: z.enum(SCOPE_VALUES).optional(),
  sewageBackup: z.boolean().optional(),
  recurrence: z.enum(RECURRENCE_VALUES).optional(),
  fullName: z.string().trim().min(1, "Enter your name so the tech knows who to ask for."),
  phone: z
    .string()
    .trim()
    .refine(
      (value) => value.replace(/\D/g, "").length === 10,
      "Enter a 10 digit phone number.",
    ),
  email: z
    .union([z.literal(""), z.string().trim().email("Enter a valid email, or leave it blank.")])
    .optional(),
  streetAddress: z.string().trim().min(1, "Enter the street address for the visit."),
  arrivalWindowId: z.string().trim().min(1, "Choose an arrival window."),
});

export type BookingFormValues = z.infer<typeof bookingFormSchema>;

/** Normalize validated form values into the canonical request for submission. */
export function toBookingRequest(values: BookingFormValues): BookingRequest {
  return bookingSchema.parse({
    ...values,
    email: values.email === "" ? undefined : values.email,
  });
}

export interface UpsellAssessment {
  readonly score: number;
  readonly signals: string[];
  readonly recommendedFollowOns: FollowOnId[];
}

/**
 * Rule-based upsell scoring. Higher means a follow-on repair is more likely and
 * larger. For dispatch only; this never reaches the customer screen.
 */
export function scoreUpsellPotential(request: BookingRequest): UpsellAssessment {
  let score = 0;
  const signals: string[] = [];

  if (request.scope === "whole-house") {
    score += WEIGHT_SCOPE_WHOLE_HOUSE;
    signals.push("whole-house or lowest-drain backup: mainline suspected");
  } else if (request.scope === "few-fixtures") {
    score += WEIGHT_SCOPE_FEW_FIXTURES;
    signals.push("more than one fixture affected");
  }

  if (request.sewageBackup === true) {
    score += WEIGHT_SEWAGE_PRESENT;
    signals.push("sewage backing up: mainline failure and higher urgency");
  }

  if (request.recurrence === "keeps-happening") {
    score += WEIGHT_RECUR_AFTER_SNAKING;
    signals.push("recurs after prior snaking: cabling unlikely to hold");
  } else if (request.recurrence === "happened-before") {
    score += WEIGHT_RECUR_BEFORE;
    signals.push("has happened before: not a one-off clog");
  }

  const recurring =
    request.recurrence === "keeps-happening" || request.recurrence === "happened-before";
  if (request.serviceId === DRAIN_CABLING_ID && recurring) {
    score += WEIGHT_CABLING_FOR_RECURRING;
    signals.push("chose cabling for a recurring problem: offer the camera to find the cause");
  }

  return {
    score,
    signals,
    recommendedFollowOns: recommendFollowOns(score),
  };
}

function recommendFollowOns(score: number): FollowOnId[] {
  if (score >= BAND_HIGH) {
    return ["hydro-jetting", "cured-in-place-lining", "excavation-replacement"];
  }
  if (score >= BAND_ELEVATED) {
    return ["hydro-jetting"];
  }
  return [];
}
