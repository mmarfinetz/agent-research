import { NOT_STATED, type Configurable } from "@/config/business";

export const SEWER_CAMERA_INSPECTION_ID = "sewer-camera-inspection" as const;
export const DRAIN_CABLING_ID = "drain-cabling" as const;

export const BOOKABLE_SERVICE_IDS = [
  SEWER_CAMERA_INSPECTION_ID,
  DRAIN_CABLING_ID,
] as const;
export type BookableServiceId = (typeof BOOKABLE_SERVICE_IDS)[number];

export interface BookableService {
  readonly id: BookableServiceId;
  readonly name: string;
  /** Plain-language description of what the tech actually does on site. */
  readonly whatTechDoes: string;
  /** Scheduling estimate; the owner may adjust it. Not shown as a hard promise. */
  readonly durationMinutes: number;
  /** Fixed price in integer cents, or NOT_STATED until the owner sets it. */
  readonly priceCents: Configurable<number>;
  /** What the customer walks away with. */
  readonly customerReceives: string;
}

export const bookableServices: readonly BookableService[] = [
  {
    id: SEWER_CAMERA_INSPECTION_ID,
    name: "Sewer camera inspection",
    whatTechDoes:
      "Runs a push camera through the cleanout or a pulled toilet, records the line, and locates and depth-marks defects.",
    durationMinutes: 60,
    priceCents: NOT_STATED,
    customerReceives: "A written finding sheet and the recorded video file.",
  },
  {
    id: DRAIN_CABLING_ID,
    name: "Drain cabling",
    whatTechDoes:
      "Runs a cable through one accessible cleanout to clear a single line and restore flow.",
    durationMinutes: 60,
    priceCents: NOT_STATED,
    customerReceives: "A cleared line with flow restored and notes on what the cable hit.",
  },
];

export const FOLLOW_ON_IDS = [
  "hydro-jetting",
  "spot-repair",
  "cured-in-place-lining",
  "excavation-replacement",
] as const;
export type FollowOnId = (typeof FOLLOW_ON_IDS)[number];

export interface FollowOnService {
  readonly id: FollowOnId;
  readonly name: string;
  /** Informational only. No price is shown; the tech quotes it on site. */
  readonly description: string;
  readonly priceCents: null;
  readonly quotedOnSite: true;
}

export const followOnCatalog: readonly FollowOnService[] = [
  {
    id: "hydro-jetting",
    name: "Hydro jetting",
    description:
      "High-pressure water scours the line clear of grease, scale, and root hair that a cable only punches through.",
    priceCents: null,
    quotedOnSite: true,
  },
  {
    id: "spot-repair",
    name: "Spot repair",
    description:
      "Digs and replaces one failed section, such as an offset joint or a crushed length of pipe.",
    priceCents: null,
    quotedOnSite: true,
  },
  {
    id: "cured-in-place-lining",
    name: "Cured-in-place lining",
    description:
      "Pulls a resin liner through the existing pipe and cures it in place, rebuilding the line without a full dig.",
    priceCents: null,
    quotedOnSite: true,
  },
  {
    id: "excavation-replacement",
    name: "Excavation and replacement",
    description:
      "Excavates and replaces a failed lateral when the pipe is collapsed or too far gone to line.",
    priceCents: null,
    quotedOnSite: true,
  },
];
