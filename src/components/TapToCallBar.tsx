"use client";

import type { PhoneContact } from "@/components/types";
import { PhoneGlyph } from "@/components/icons";
import { track } from "@/lib/track";

interface TapToCallBarProps {
  phone: PhoneContact | null;
  onCall?: () => void;
}

/**
 * Persistent tap-to-call bar. A second conversion path for anyone who would
 * rather talk to a person, not a failure state. Omitted when no number is
 * configured, since a call action with no number would be a dead end.
 */
export function TapToCallBar({ phone, onCall }: TapToCallBarProps) {
  if (phone === null) {
    return null;
  }
  return (
    <div className="fixed inset-x-0 bottom-0 z-40 border-t border-white/15 bg-slate px-4 py-3">
      <a
        href={`tel:${phone.digits}`}
        onClick={() => {
          track("call_clicked", { source: "tap-to-call-bar" });
          onCall?.();
        }}
        className="mx-auto flex max-w-md items-center justify-center gap-2 text-base font-semibold text-white"
      >
        <PhoneGlyph />
        <span>Call {phone.display}</span>
      </a>
    </div>
  );
}
