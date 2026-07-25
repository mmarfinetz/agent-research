import { isStated, loadBusinessConfig } from "@/config/business";

// A route handler rather than robots.ts, because the metadata file is
// prerendered at build time and this needs the configured origin at runtime.
export const dynamic = "force-dynamic";

export function GET(): Response {
  const config = loadBusinessConfig();
  const siteUrl = config.siteUrl;
  const lines = [
    "User-Agent: *",
    "Allow: /",
    // The confirmation page restates one customer's booking. Keep it out of search.
    "Disallow: /book/confirmation",
  ];
  if (siteUrl !== undefined && isStated(siteUrl)) {
    const origin = siteUrl.replace(/\/+$/, "");
    lines.push(`Sitemap: ${origin}/sitemap.xml`);
  }
  return new Response(`${lines.join("\n")}\n`, {
    headers: { "content-type": "text/plain; charset=utf-8" },
  });
}
