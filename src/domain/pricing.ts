import { isStated, type Configurable } from "@/config/business";
import { formatCentsAsUsd } from "@/domain/money";

export const CALL_FOR_PRICING = "Call for pricing";

/** A configured price becomes a dollar string; an unset price says to call. */
export function priceLabel(priceCents: Configurable<number>): string {
  return isStated(priceCents) ? formatCentsAsUsd(priceCents) : CALL_FOR_PRICING;
}
