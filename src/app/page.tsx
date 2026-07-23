import Link from "next/link";
import { isStated, loadBusinessConfig } from "@/config/business";
import { bookableServices } from "@/config/services";
import { priceLabel } from "@/domain/pricing";
import { TapToCallBar } from "@/components/TapToCallBar";
import type { PhoneContact } from "@/components/types";

export const dynamic = "force-dynamic";

export default function HomePage() {
  const config = loadBusinessConfig();
  const phone: PhoneContact | null = isStated(config.phone) ? config.phone : null;
  const camera = bookableServices[0];
  const cameraPrice = priceLabel(camera.priceCents);

  return (
    <main id="main" className="pb-24">
      <header className="mx-auto max-w-md px-4 pt-6">
        {isStated(config.name) ? (
          <p className="font-display text-lg font-bold text-slate">{config.name}</p>
        ) : null}
      </header>

      <section className="mx-auto max-w-md space-y-5 px-4 py-8">
        <h1 className="font-display text-hero font-bold text-iron">
          Backed-up drain? We find the cause on camera before anyone quotes a repair.
        </h1>

        <div className="readout">
          <span aria-hidden="true">&#9642;</span>
          <span>Camera inspection {cameraPrice}</span>
        </div>

        <p className="text-base text-iron/80">
          A tech runs a camera through the line, records what is there, and leaves a
          written finding sheet. There is no repair number until there is a diagnosis.
        </p>

        <div className="space-y-3">
          <Link href="/book" className="btn-primary">
            Book the inspection
          </Link>
          {phone !== null ? (
            <a href={`tel:${phone.digits}`} className="btn-secondary">
              Call {phone.display}
            </a>
          ) : null}
        </div>
      </section>

      <TapToCallBar phone={phone} />
    </main>
  );
}
