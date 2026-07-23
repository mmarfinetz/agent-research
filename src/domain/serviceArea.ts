import { business, type BusinessConfig } from "@/config/business";

export type ServiceAreaResult =
  | { readonly status: "in-area"; readonly zip: string }
  | {
      readonly status: "out-of-area";
      readonly zip: string;
      readonly fallbackReason: string;
    }
  | { readonly status: "unknown-config"; readonly reason: string };

/** Keep the 5-digit core: trim and drop a +4 suffix if present. */
function normalizeZip(raw: string): string {
  const trimmed = raw.trim();
  const firstChunk = trimmed.split("-")[0];
  return firstChunk.trim();
}

/**
 * Pure ZIP gate against a list. Fails closed: an empty list returns
 * unknown-config, and an unlisted ZIP returns out-of-area with a reason that
 * routes the customer to call. Safe to run on the client (no config import).
 */
export function checkServiceArea(
  zip: string,
  serviceAreaZips: readonly string[],
): ServiceAreaResult {
  if (serviceAreaZips.length === 0) {
    return {
      status: "unknown-config",
      reason: "Online booking is not set up yet. Call the office to schedule.",
    };
  }
  const normalized = normalizeZip(zip);
  if (serviceAreaZips.includes(normalized)) {
    return { status: "in-area", zip: normalized };
  }
  return {
    status: "out-of-area",
    zip: normalized,
    fallbackReason:
      "This ZIP is outside the listed service area. Call the office to check availability.",
  };
}

/** Gate a ZIP against the configured business service area. */
export function isInServiceArea(
  zip: string,
  config: BusinessConfig = business,
): ServiceAreaResult {
  return checkServiceArea(zip, config.serviceAreaZips);
}
