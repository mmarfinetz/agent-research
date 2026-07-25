import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { isStated, loadBusinessConfig, type ServiceAreaTown } from "@/config/business";
import {
  bookableServices,
  commonFindings,
  followOnCatalog,
  SEWER_CAMERA_INSPECTION_ID,
} from "@/config/services";
import { centsToAmount } from "@/domain/money";
import { priceLabel, startingAtLabel } from "@/domain/pricing";
import { FollowOnList } from "@/components/FollowOnList";
import { StructuredData } from "@/components/StructuredData";
import { TapToCallBar } from "@/components/TapToCallBar";
import { TownLinks } from "@/components/TownLinks";
import { TrustBlock } from "@/components/TrustBlock";
import type { PhoneContact } from "@/components/types";

export const dynamic = "force-dynamic";

interface TownPageProps {
  params: { town: string };
}

function findTown(slug: string): ServiceAreaTown | null {
  const towns = loadBusinessConfig().serviceAreaTowns ?? [];
  return towns.find((town) => town.slug === slug) ?? null;
}

export function generateMetadata({ params }: TownPageProps): Metadata {
  const town = findTown(params.town);
  if (town === null) {
    return { title: "Area not found", robots: { index: false, follow: false } };
  }
  const where = `${town.name}, ${town.state}`;
  const title = `Sewer camera inspection and drain cleaning in ${where}`;
  const description = `Drain and sewer diagnosis in ${where}. A tech runs a camera, finds the cause, and leaves a written finding sheet before any repair is quoted.`;
  return {
    title,
    description,
    robots: { index: true, follow: true },
    openGraph: { title, description, type: "website" },
  };
}

export default function TownPage({ params }: TownPageProps) {
  const town = findTown(params.town);
  if (town === null) {
    notFound();
  }

  const config = loadBusinessConfig();
  const towns = config.serviceAreaTowns ?? [];
  const phone: PhoneContact | null = isStated(config.phone) ? config.phone : null;
  const name = isStated(config.name) ? config.name : null;
  const email = isStated(config.email) ? config.email : null;
  const licenseNumber = isStated(config.licenseNumber) ? config.licenseNumber : null;
  const insuranceStatement = isStated(config.insuranceStatement)
    ? config.insuranceStatement
    : null;

  const where = `${town.name}, ${town.state}`;
  const camera =
    bookableServices.find((service) => service.id === SEWER_CAMERA_INSPECTION_ID) ??
    bookableServices[0];

  const followOns = followOnCatalog.map((entry) => ({
    id: entry.id,
    name: entry.name,
    description: entry.description,
    priceLabel: startingAtLabel(entry.startingAtCents),
  }));

  const structuredServices = bookableServices.map((service) => ({
    name: service.name,
    description: service.whatTechDoes,
    priceAmount: isStated(service.priceCents) ? centsToAmount(service.priceCents) : null,
  }));

  return (
    <main id="main" className="pb-24">
      <header className="mx-auto flex max-w-2xl items-center justify-between px-4 pt-6">
        {name !== null ? (
          <Link href="/" className="font-display text-lg font-bold text-slate">
            {name}
          </Link>
        ) : (
          <span />
        )}
        {phone !== null ? (
          <a href={`tel:${phone.digits}`} className="text-sm font-semibold text-slate">
            Call {phone.display}
          </a>
        ) : null}
      </header>

      <section className="mx-auto max-w-2xl space-y-5 px-4 py-8">
        <h1 className="font-display text-hero font-bold leading-tight text-iron lg:text-hero-lg">
          Drain backing up in {where}? We find the cause on camera first.
        </h1>

        <div className="readout">
          <span aria-hidden="true">&#9642;</span>
          <span>Camera inspection {priceLabel(camera.priceCents)}</span>
        </div>

        <p className="max-w-prose text-lg text-iron/80">
          A tech comes out to {town.name}, runs a camera down the line, marks the spot and
          the depth, and leaves a written finding sheet. You get a real diagnosis before you
          spend on a fix.
        </p>

        <div className="flex flex-col gap-3 sm:flex-row">
          <Link href="/book" className="btn-primary sm:w-auto sm:px-6">
            Book the inspection
          </Link>
          {phone !== null ? (
            <a href={`tel:${phone.digits}`} className="btn-secondary sm:w-auto sm:px-6">
              Call {phone.display}
            </a>
          ) : null}
        </div>
      </section>

      <section aria-labelledby="finds-heading" className="border-t border-iron/10 bg-white">
        <div className="mx-auto max-w-2xl px-4 py-8">
          <h2 id="finds-heading" className="font-display text-2xl font-bold text-iron">
            What the camera commonly finds on {town.name} lines
          </h2>
          <dl className="mt-5 space-y-5">
            {commonFindings.map((item) => (
              <div key={item.id}>
                <dt className="font-display text-lg font-semibold text-iron">{item.finding}</dt>
                <dd className="mt-1 max-w-prose text-base text-iron/80">{item.means}</dd>
              </div>
            ))}
          </dl>
        </div>
      </section>

      <FollowOnList entries={followOns} />

      <TrustBlock
        licenseNumber={licenseNumber}
        insuranceStatement={insuranceStatement}
        serviceAreaZips={config.serviceAreaZips}
      />

      <TownLinks towns={towns} currentSlug={town.slug} />

      <StructuredData
        name={name}
        telephone={phone !== null ? phone.digits : null}
        email={email}
        licenseNumber={licenseNumber}
        serviceAreaZips={config.serviceAreaZips}
        services={structuredServices}
        areaCities={[where]}
      />

      <TapToCallBar phone={phone} />
    </main>
  );
}
