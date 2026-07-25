import type { MetadataRoute } from "next";
import { isStated, loadBusinessConfig } from "@/config/business";

// Read config at request time so a deploy picks up the configured origin and
// towns without a rebuild.
export const dynamic = "force-dynamic";

/**
 * Fails closed: without a configured site origin there is no valid absolute URL
 * to publish, so the sitemap stays empty rather than guessing a domain.
 */
export default function sitemap(): MetadataRoute.Sitemap {
  const config = loadBusinessConfig();
  const siteUrl = config.siteUrl;
  if (siteUrl === undefined || !isStated(siteUrl)) {
    return [];
  }
  const origin = siteUrl.replace(/\/+$/, "");
  const lastModified = new Date();
  const entries: MetadataRoute.Sitemap = [
    { url: `${origin}/`, lastModified, priority: 1 },
    { url: `${origin}/book`, lastModified, priority: 0.8 },
  ];
  for (const town of config.serviceAreaTowns ?? []) {
    entries.push({ url: `${origin}/areas/${town.slug}`, lastModified, priority: 0.7 });
  }
  return entries;
}
