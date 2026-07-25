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
  /**
   * Optional entry point in integer cents, shown as a "from" anchor. The final
   * number still comes from the tech on site, because scope is only known after
   * the camera. NOT_STATED until the owner sets a floor they can honor.
   */
  readonly startingAtCents: Configurable<number>;
}

export const followOnCatalog: readonly FollowOnService[] = [
  {
    id: "hydro-jetting",
    name: "Hydro jetting",
    description:
      "High-pressure water scours the line clear of grease, scale, and root hair that a cable only punches through.",
    priceCents: null,
    quotedOnSite: true,
    startingAtCents: NOT_STATED,
  },
  {
    id: "spot-repair",
    name: "Spot repair",
    description:
      "Digs and replaces one failed section, such as an offset joint or a crushed length of pipe.",
    priceCents: null,
    quotedOnSite: true,
    startingAtCents: NOT_STATED,
  },
  {
    id: "cured-in-place-lining",
    name: "Cured-in-place lining",
    description:
      "Pulls a resin liner through the existing pipe and cures it in place, rebuilding the line without a full dig.",
    priceCents: null,
    quotedOnSite: true,
    startingAtCents: NOT_STATED,
  },
  {
    id: "excavation-replacement",
    name: "Excavation and replacement",
    description:
      "Excavates and replaces a failed lateral when the pipe is collapsed or too far gone to line.",
    priceCents: null,
    quotedOnSite: true,
    startingAtCents: NOT_STATED,
  },
];

export interface CommonFinding {
  readonly id: string;
  /** What shows up on the camera feed. */
  readonly finding: string;
  /** What it usually means for the scope of a repair. No price is stated. */
  readonly means: string;
}

// Informational, not a sales ladder. What the camera commonly turns up and what
// it tends to mean for repair scope. Any actual work is priced on site.
export const commonFindings: readonly CommonFinding[] = [
  {
    id: "root-intrusion",
    finding: "Roots in the line",
    means:
      "Roots push in through a joint or crack and grow back. Clearing opens flow, but the spot usually needs jetting and often a liner or a spot repair to keep them out.",
  },
  {
    id: "bellied-line",
    finding: "A bellied or sagging section",
    means:
      "A low spot holds water and waste. A cable cannot lift the pipe, so it keeps backing up until that section is re-graded or replaced.",
  },
  {
    id: "offset-joint",
    finding: "An offset or separated joint",
    means:
      "Two pipe ends no longer line up and catch waste. This is usually a spot repair or a liner across the joint.",
  },
  {
    id: "broken-clay",
    finding: "Cracked clay or Orangeburg pipe",
    means:
      "Older pipe material is breaking down. This usually points to lining or replacing the run, not just clearing it.",
  },
  {
    id: "iron-scale",
    finding: "Scale inside cast iron",
    means:
      "Rust and scale narrow old iron pipe. Jetting clears the buildup, and heavy loss points toward lining or replacement.",
  },
];
