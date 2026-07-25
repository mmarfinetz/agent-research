import { describe, expect, it } from "vitest";
import { business, loadBusinessConfig, townSlug } from "@/config/business";

describe("townSlug", () => {
  it("builds a URL segment from a town and state", () => {
    expect(townSlug("Conneaut", "OH")).toBe("conneaut-oh");
    expect(townSlug("Erie", "PA")).toBe("erie-pa");
  });

  it("collapses spaces and punctuation", () => {
    expect(townSlug("North East", "PA")).toBe("north-east-pa");
    expect(townSlug("St. Marys", "OH")).toBe("st-marys-oh");
  });
});

describe("service area towns", () => {
  it("ships with no towns, so no local pages are published by default", () => {
    expect(business.serviceAreaTowns ?? []).toEqual([]);
  });

  it("parses towns from the environment", () => {
    const config = loadBusinessConfig({
      BOOKING_SERVICE_AREA_TOWNS: "Conneaut,OH;Erie,PA",
    });
    expect(config.serviceAreaTowns).toEqual([
      { slug: "conneaut-oh", name: "Conneaut", state: "OH" },
      { slug: "erie-pa", name: "Erie", state: "PA" },
    ]);
  });

  it("drops malformed entries rather than guessing", () => {
    const config = loadBusinessConfig({
      BOOKING_SERVICE_AREA_TOWNS: "Conneaut,OH;JustATownName;,;Erie,PA,Extra",
    });
    expect(config.serviceAreaTowns).toEqual([
      { slug: "conneaut-oh", name: "Conneaut", state: "OH" },
    ]);
  });

  it("keeps the site url unset unless the environment supplies one", () => {
    expect(loadBusinessConfig({}).siteUrl).toBe("NOT_STATED");
    expect(loadBusinessConfig({ BOOKING_SITE_URL: "https://example.test" }).siteUrl).toBe(
      "https://example.test",
    );
  });
});
