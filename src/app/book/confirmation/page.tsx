"use client";

import { useEffect, useState } from "react";
import Link from "next/link";

const CONFIRMATION_KEY = "drain-booking-confirmation-v1";

interface ConfirmationService {
  name: string;
  price: string;
  whatTechDoes: string;
  customerReceives: string;
}

interface ConfirmationWindow {
  dayLabel: string;
  startLabel: string;
  endLabel: string;
}

interface ConfirmationData {
  submissionId: string;
  service: ConfirmationService | null;
  window: ConfirmationWindow | null;
  fullName: string;
  streetAddress: string;
  zip: string;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function readString(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function parseService(value: unknown): ConfirmationService | null {
  if (!isRecord(value)) return null;
  return {
    name: readString(value.name),
    price: readString(value.price),
    whatTechDoes: readString(value.whatTechDoes),
    customerReceives: readString(value.customerReceives),
  };
}

function parseWindow(value: unknown): ConfirmationWindow | null {
  if (!isRecord(value)) return null;
  return {
    dayLabel: readString(value.dayLabel),
    startLabel: readString(value.startLabel),
    endLabel: readString(value.endLabel),
  };
}

function parseConfirmation(raw: string): ConfirmationData | null {
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!isRecord(parsed)) return null;
    return {
      submissionId: readString(parsed.submissionId),
      service: parseService(parsed.service),
      window: parseWindow(parsed.window),
      fullName: readString(parsed.fullName),
      streetAddress: readString(parsed.streetAddress),
      zip: readString(parsed.zip),
    };
  } catch {
    return null;
  }
}

export default function ConfirmationPage() {
  const [data, setData] = useState<ConfirmationData | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    try {
      const raw = window.sessionStorage.getItem(CONFIRMATION_KEY);
      if (raw !== null) {
        setData(parseConfirmation(raw));
      }
    } catch {
      // ignore unavailable storage
    }
    setReady(true);
  }, []);

  if (ready && data === null) {
    return (
      <main id="main" className="mx-auto max-w-md space-y-4 px-4 py-10">
        <h1 className="font-display text-2xl font-bold text-iron">
          No recent booking found
        </h1>
        <p className="text-base text-iron/80">
          Start a new request and we will get a tech out to you.
        </p>
        <Link href="/book" className="btn-primary">
          Start a booking
        </Link>
      </main>
    );
  }

  const service = data?.service ?? null;
  const windowInfo = data?.window ?? null;
  const fullName = data?.fullName ?? "";
  const streetAddress = data?.streetAddress ?? "";
  const zip = data?.zip ?? "";

  return (
    <main id="main" className="mx-auto max-w-md space-y-6 px-4 py-8">
      <div className="space-y-2">
        <p className="text-sm font-semibold text-signal">Request received</p>
        <h1 className="font-display text-2xl font-bold text-iron">
          {fullName.length > 0 ? `Thanks, ${fullName}.` : "Thanks."} Dispatch will confirm
          your window by phone.
        </h1>
      </div>

      {service !== null ? (
        <section className="space-y-3 rounded-chip border-2 border-iron/15 bg-white p-4">
          <div className="flex items-center justify-between gap-3">
            <span className="font-display text-lg font-semibold text-iron">{service.name}</span>
            <span className="readout">{service.price}</span>
          </div>
          {windowInfo !== null ? (
            <p className="text-base text-iron/80">
              {windowInfo.dayLabel}, {windowInfo.startLabel} to {windowInfo.endLabel}
            </p>
          ) : null}
          {streetAddress.length > 0 ? (
            <p className="text-base text-iron/80">
              {streetAddress}
              {zip.length > 0 ? `, ${zip}` : ""}
            </p>
          ) : null}
        </section>
      ) : null}

      {service !== null ? (
        <section className="space-y-2">
          <h2 className="font-display text-lg font-semibold text-iron">On the visit</h2>
          <p className="text-base text-iron/80">{service.whatTechDoes}</p>
          <p className="text-base text-iron/80">You get: {service.customerReceives}</p>
        </section>
      ) : null}

      <section className="rounded-chip border-2 border-sonde/50 bg-sonde/10 p-4">
        <h2 className="font-display text-lg font-semibold text-iron">Before the tech arrives</h2>
        <p className="mt-1 text-base text-iron/80">
          Clear access to the cleanout or the affected fixture. A blocked path can waste the
          trip and hold up the work.
        </p>
      </section>
    </main>
  );
}
