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
 * Gate a ZIP against the configured service area. Fails closed: an empty
 * configuration returns unknown-config, and an unlisted ZIP returns
 * out-of-area with a reason that routes the customer to call.
 */
export function isInServiceArea(
  zip: string,
  config: BusinessConfig = business,
): ServiceAreaResult {
  if (config.serviceAreaZips.length === 0) {
    return {
      status: "unknown-config",
      reason: "The service area is not configured yet.",
    };
  }
  const normalized = normalizeZip(zip);
  if (config.serviceAreaZips.includes(normalized)) {
    return { status: "in-area", zip: normalized };
  }
  return {
    status: "out-of-area",
    zip: normalized,
    fallbackReason:
      "This ZIP is outside the listed service area. Call the office to check availability.",
  };
}
