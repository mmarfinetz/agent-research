"use client";

import { forwardRef } from "react";
import type { InputHTMLAttributes } from "react";

interface TextFieldProps extends InputHTMLAttributes<HTMLInputElement> {
  id: string;
  label: string;
  error?: string;
  hint?: string;
}

export const TextField = forwardRef<HTMLInputElement, TextFieldProps>(
  function TextField({ id, label, error, hint, className, ...rest }, ref) {
    const hintId = hint !== undefined ? `${id}-hint` : undefined;
    const errorId = error !== undefined ? `${id}-error` : undefined;
    const describedBy = [hintId, errorId].filter((value) => value !== undefined).join(" ");
    return (
      <div className="space-y-1.5">
        <label htmlFor={id} className="block text-sm font-semibold text-iron">
          {label}
        </label>
        {hint !== undefined ? (
          <p id={hintId} className="text-sm text-iron/70">
            {hint}
          </p>
        ) : null}
        <input
          id={id}
          ref={ref}
          aria-invalid={error !== undefined ? true : undefined}
          aria-describedby={describedBy.length > 0 ? describedBy : undefined}
          className={`w-full rounded-chip border-2 bg-white px-3 py-2.5 text-base text-iron focus-visible:border-slate ${
            error !== undefined ? "border-rust" : "border-iron/20"
          } ${className ?? ""}`}
          {...rest}
        />
        {error !== undefined ? (
          <p id={errorId} role="alert" className="text-sm font-semibold text-rust">
            {error}
          </p>
        ) : null}
      </div>
    );
  },
);
