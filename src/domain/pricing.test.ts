import { describe, expect, it } from "vitest";
import { NOT_STATED } from "@/config/business";
import { CALL_FOR_PRICING, PRICED_ON_SITE, priceLabel, startingAtLabel } from "@/domain/pricing";

describe("priceLabel", () => {
  it("formats a configured price", () => {
    expect(priceLabel(19900)).toBe("$199.00");
  });

  it("tells the customer to call when the price is unset", () => {
    expect(priceLabel(NOT_STATED)).toBe(CALL_FOR_PRICING);
  });
});

describe("startingAtLabel", () => {
  it("renders a from anchor when a floor is configured", () => {
    expect(startingAtLabel(45000)).toBe("From $450.00, priced on site");
  });

  it("says the work is priced on site when no floor is set", () => {
    expect(startingAtLabel(NOT_STATED)).toBe(PRICED_ON_SITE);
  });
});
