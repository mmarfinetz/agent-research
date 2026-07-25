import type { Metadata } from "next";
import Link from "next/link";
import { isStated, loadBusinessConfig } from "@/config/business";
import {
  bookableServices,
  commonFindings,
  followOnCatalog,
  SEWER_CAMERA_INSPECTION_ID,
} from "@/config/services";
import { centsToAmount } from "@/domain/money";
import { priceLabel, startingAtLabel } from "@/domain/pricing";
import { FollowOnList } from "@/components/FollowOnList";
import { TapToCallBar } from "@/components/TapToCallBar";
import { TownLinks } from "@/components/TownLinks";
import { TrustBlock } from "@/components/TrustBlock";
import { StructuredData } from "@/components/StructuredData";
import type { PhoneContact } from "@/components/types";

export const dynamic = "force-dynamic";

const DESCRIPTION =
  "Book a sewer camera inspection or drain cabling. The tech arrives with a camera and leaves a written diagnosis and options.";

export function generateMetadata(): Metadata {
  const config = loadBusinessConfig();
  const title = isStated(config.name)
    ? `${config.name}: drain diagnosis and cabling`
    : "Sewer camera inspection and drain cabling";
  return {
    title,
    description: DESCRIPTION,
    robots: { index: true, follow: true },
    openGraph: {
      title,
      description: DESCRIPTION,
      type: "website",
    },
  };
}

export default function HomePage() {
  const config = loadBusinessConfig();
  const phone: PhoneContact | null = isStated(config.phone) ? config.phone : null;
  const name = isStated(config.name) ? config.name : null;
  const email = isStated(config.email) ? config.email : null;
  const licenseNumber = isStated(config.licenseNumber) ? config.licenseNumber : null;
  const insuranceStatement = isStated(config.insuranceStatement)
    ? config.insuranceStatement
    : null;

  const camera =
    bookableServices.find((service) => service.id === SEWER_CAMERA_INSPECTION_ID) ??
    bookableServices[0];
  const cameraPrice = priceLabel(camera.priceCents);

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
          <p className="font-display text-lg font-bold text-slate">{name}</p>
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
          Backed-up drain? We find the cause on camera before anyone quotes a repair.
        </h1>

        <div className="readout">
          <span aria-hidden="true">&#9642;</span>
          <span>Camera inspection {cameraPrice}</span>
        </div>

        <p className="max-w-prose text-lg text-iron/80">
          A tech runs a camera down the line, records what is there, marks the spot and the
          depth, and leaves a written finding sheet. You get a real diagnosis before you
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

      <section
        aria-labelledby="why-heading"
        className="border-t border-iron/10 bg-white"
      >
        <div className="mx-auto max-w-2xl space-y-3 px-4 py-8">
          <h2 id="why-heading" className="font-display text-2xl font-bold text-iron">
            A repair price needs a diagnosis first
          </h2>
          <p className="max-w-prose text-lg text-iron/80">
            A number without a look inside the pipe is a guess. The camera visit is the
            look. The tech sees whether the trouble is a clog or the pipe itself, and where
            it sits. Only then does a repair quote mean anything, which is exactly what this
            visit delivers: a written diagnosis you can act on.
          </p>
        </div>
      </section>

      <section aria-labelledby="shows-heading" className="mx-auto max-w-2xl px-4 py-8">
        <h2 id="shows-heading" className="font-display text-2xl font-bold text-iron">
          What the camera shows
        </h2>
        <ul className="mt-4 space-y-2 text-lg text-iron/80">
          <li>The condition of the pipe wall, the joints, and the grade.</li>
          <li>The exact spot and depth of a blockage or a break.</li>
          <li>Whether a cable will hold, or the pipe needs real work.</li>
        </ul>
      </section>

      <section
        aria-labelledby="finds-heading"
        className="border-t border-iron/10 bg-white"
      >
        <div className="mx-auto max-w-2xl px-4 py-8">
          <h2 id="finds-heading" className="font-display text-2xl font-bold text-iron">
            What the camera commonly finds
          </h2>
          <p className="mt-2 max-w-prose text-base text-iron/70">
            Information, not a quote. If the camera turns up one of these, the tech walks you
            through the options and prices the work on site.
          </p>
          <dl className="mt-5 space-y-5">
            {commonFindings.map((item) => (
              <div key={item.id}>
                <dt className="font-display text-lg font-semibold text-iron">
                  {item.finding}
                </dt>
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

      <TownLinks towns={config.serviceAreaTowns ?? []} />

      <StructuredData
        name={name}
        telephone={phone !== null ? phone.digits : null}
        email={email}
        licenseNumber={licenseNumber}
        serviceAreaZips={config.serviceAreaZips}
        services={structuredServices}
      />

      <TapToCallBar phone={phone} />
    </main>
  );
}
