import type { Metadata } from "next";
import { isStated, loadBusinessConfig } from "@/config/business";
import {
  bookableServices,
  DRAIN_CABLING_ID,
  SEWER_CAMERA_INSPECTION_ID,
  type BookableServiceId,
} from "@/config/services";
import { priceLabel } from "@/domain/pricing";
import { generateArrivalWindows } from "@/domain/slots";
import { BookingFlow, type ServiceCard } from "@/components/BookingFlow";
import { TapToCallBar } from "@/components/TapToCallBar";
import type { PhoneContact } from "@/components/types";

const SLOT_DAYS = 7;
const LEAD_TIME_MINUTES = 120;
const WINDOW_HOURS = 3;

export const metadata: Metadata = {
  title: "Book a visit",
  robots: { index: true, follow: true },
};

// Arrival windows depend on the current time, so render per request.
export const dynamic = "force-dynamic";

interface BookPageProps {
  searchParams: { [key: string]: string | string[] | undefined };
}

function isValidServiceId(value: string): value is BookableServiceId {
  return value === SEWER_CAMERA_INSPECTION_ID || value === DRAIN_CABLING_ID;
}

export default function BookPage({ searchParams }: BookPageProps) {
  const config = loadBusinessConfig();

  const services: ServiceCard[] = bookableServices.map((service) => ({
    id: service.id,
    name: service.name,
    whatTechDoes: service.whatTechDoes,
    customerReceives: service.customerReceives,
    price: priceLabel(service.priceCents),
  }));

  const slots = generateArrivalWindows({
    now: new Date(),
    timezone: config.timezone,
    hours: config.hours,
    days: SLOT_DAYS,
    leadTimeMinutes: LEAD_TIME_MINUTES,
    windowHours: WINDOW_HOURS,
  });
  const windows = slots.status === "ok" ? slots.windows : [];

  const phone: PhoneContact | null = isStated(config.phone) ? config.phone : null;

  const serviceParam = searchParams.service;
  const initialServiceId =
    typeof serviceParam === "string" && isValidServiceId(serviceParam)
      ? serviceParam
      : undefined;

  return (
    <main id="main">
      <BookingFlow
        services={services}
        serviceAreaZips={config.serviceAreaZips}
        windows={windows}
        phone={phone}
        initialServiceId={initialServiceId}
      />
      <TapToCallBar phone={phone} />
    </main>
  );
}
