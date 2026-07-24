"use client";

import type { PhoneContact } from "@/components/types";
import { PhoneGlyph } from "@/components/icons";
import { track } from "@/lib/track";

interface CallNowCardProps {
  title: string;
  reason: string;
  phone: PhoneContact | null;
  onCall?: () => void;
}

/** Shown when self-serve booking cannot proceed: out of area, or not set up. */
export function CallNowCard({ title, reason, phone, onCall }: CallNowCardProps) {
  return (
    <div className="rounded-chip border-2 border-rust/40 bg-white p-5" role="status">
      <h2 className="font-display text-xl font-bold text-iron">{title}</h2>
      <p className="mt-2 text-base text-iron/80">{reason}</p>
      {phone !== null ? (
        <a
          href={`tel:${phone.digits}`}
          onClick={() => {
            track("call_clicked", { source: "call-now-card" });
            onCall?.();
          }}
          className="btn-primary mt-4"
        >
          <PhoneGlyph />
          <span>Call {phone.display}</span>
        </a>
      ) : (
        <p className="mt-4 text-sm font-semibold text-rust">
          A phone number is not configured yet.
        </p>
      )}
    </div>
  );
}
