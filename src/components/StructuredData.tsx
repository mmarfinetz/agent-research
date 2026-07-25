interface StructuredService {
  name: string;
  description: string;
  priceAmount: string | null;
}

interface StructuredDataProps {
  name: string | null;
  telephone: string | null;
  email: string | null;
  licenseNumber: string | null;
  serviceAreaZips: readonly string[];
  services: readonly StructuredService[];
  /** When set, areaServed names these places instead of the ZIP list. */
  areaCities?: readonly string[];
}

/**
 * LocalBusiness and Service JSON-LD, populated only from configured values.
 * Fields with no configured value are omitted from the schema object.
 */
export function StructuredData({
  name,
  telephone,
  email,
  licenseNumber,
  serviceAreaZips,
  services,
  areaCities,
}: StructuredDataProps) {
  const cityArea =
    areaCities !== undefined && areaCities.length > 0
      ? areaCities.map((city) => ({ "@type": "City", name: city }))
      : undefined;
  const zipArea =
    serviceAreaZips.length > 0
      ? serviceAreaZips.map((zip) => ({
          "@type": "PostalCodeSpecification",
          postalCode: zip,
        }))
      : undefined;
  const areaServed = cityArea ?? zipArea;

  const graph: Record<string, unknown>[] = [];

  if (name !== null || telephone !== null) {
    const localBusiness: Record<string, unknown> = { "@type": "PlumbingBusiness" };
    if (name !== null) localBusiness.name = name;
    if (telephone !== null) localBusiness.telephone = telephone;
    if (email !== null) localBusiness.email = email;
    if (licenseNumber !== null) localBusiness.identifier = licenseNumber;
    if (areaServed !== undefined) localBusiness.areaServed = areaServed;
    graph.push(localBusiness);
  }

  for (const service of services) {
    const entry: Record<string, unknown> = {
      "@type": "Service",
      name: service.name,
      description: service.description,
    };
    if (name !== null) entry.provider = { "@type": "PlumbingBusiness", name };
    if (service.priceAmount !== null) {
      entry.offers = {
        "@type": "Offer",
        price: service.priceAmount,
        priceCurrency: "USD",
      };
    }
    if (areaServed !== undefined) entry.areaServed = areaServed;
    graph.push(entry);
  }

  if (graph.length === 0) {
    return null;
  }

  const json = JSON.stringify({ "@context": "https://schema.org", "@graph": graph });
  return <script type="application/ld+json" dangerouslySetInnerHTML={{ __html: json }} />;
}
