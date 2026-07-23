import { describe, expect, it } from "vitest";
import { NOT_STATED } from "@/config/business";
import { bookableServices, followOnCatalog } from "@/config/services";

describe("services catalog", () => {
  it("lists two bookable services with prices unset until the owner fills them", () => {
    expect(bookableServices).toHaveLength(2);
    for (const service of bookableServices) {
      expect(service.priceCents).toBe(NOT_STATED);
      expect(service.name.length).toBeGreaterThan(0);
      expect(service.whatTechDoes.length).toBeGreaterThan(0);
      expect(service.customerReceives.length).toBeGreaterThan(0);
    }
  });

  it("marks every follow-on as quoted on site with no price", () => {
    expect(followOnCatalog.length).toBeGreaterThan(0);
    for (const followOn of followOnCatalog) {
      expect(followOn.priceCents).toBeNull();
      expect(followOn.quotedOnSite).toBe(true);
      expect(followOn.description.length).toBeGreaterThan(0);
    }
  });
});
