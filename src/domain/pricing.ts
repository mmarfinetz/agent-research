import { isStated, type Configurable } from "@/config/business";
import { formatCentsAsUsd } from "@/domain/money";

export const CALL_FOR_PRICING = "Call for pricing";
export const PRICED_ON_SITE = "Priced on site";

/** A configured price becomes a dollar string; an unset price says to call. */
export function priceLabel(priceCents: Configurable<number>): string {
  return isStated(priceCents) ? formatCentsAsUsd(priceCents) : CALL_FOR_PRICING;
}

/**
 * Follow-on work is quoted on site because scope is only known after the camera.
 * A configured floor renders as a "from" anchor; without one the label says the
 * work is priced on site rather than showing a number nobody can stand behind.
 */
export function startingAtLabel(startingAtCents: Configurable<number>): string {
  return isStated(startingAtCents)
    ? `From ${formatCentsAsUsd(startingAtCents)}, priced on site`
    : PRICED_ON_SITE;
}
