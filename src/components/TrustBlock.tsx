interface TrustBlockProps {
  licenseNumber: string | null;
  insuranceStatement: string | null;
  serviceAreaZips: readonly string[];
}

/**
 * Trust facts, rendered strictly from config. A field with no configured value
 * is left out of the DOM entirely rather than shown as an empty label.
 */
export function TrustBlock({
  licenseNumber,
  insuranceStatement,
  serviceAreaZips,
}: TrustBlockProps) {
  const hasContent =
    licenseNumber !== null || insuranceStatement !== null || serviceAreaZips.length > 0;
  if (!hasContent) {
    return null;
  }
  return (
    <section aria-labelledby="trust-heading" className="border-t border-iron/10 bg-white">
      <div className="mx-auto max-w-2xl px-4 py-8">
        <h2 id="trust-heading" className="font-display text-xl font-bold text-iron">
          Licensed and local
        </h2>
        <dl className="mt-4 space-y-3 text-base">
          {licenseNumber !== null ? (
            <div>
              <dt className="font-semibold text-iron">License</dt>
              <dd className="text-iron/80">{licenseNumber}</dd>
            </div>
          ) : null}
          {insuranceStatement !== null ? (
            <div>
              <dt className="font-semibold text-iron">Insurance</dt>
              <dd className="text-iron/80">{insuranceStatement}</dd>
            </div>
          ) : null}
          {serviceAreaZips.length > 0 ? (
            <div>
              <dt className="font-semibold text-iron">Service area</dt>
              <dd className="text-iron/80">{serviceAreaZips.join(", ")}</dd>
            </div>
          ) : null}
        </dl>
      </div>
    </section>
  );
}
