"use client";

import type { ReactNode } from "react";

export interface ChoiceOption<T> {
  value: T;
  title: string;
  body?: ReactNode;
  meta?: ReactNode;
}

interface ChoiceGroupProps<T> {
  legend: string;
  name: string;
  value: T | undefined;
  options: ReadonlyArray<ChoiceOption<T>>;
  onChange: (value: T) => void;
  error?: string;
  hint?: string;
  columns?: 1 | 2;
}

export function ChoiceGroup<T extends string | boolean>({
  legend,
  name,
  value,
  options,
  onChange,
  error,
  hint,
  columns = 1,
}: ChoiceGroupProps<T>) {
  const hintId = hint !== undefined ? `${name}-hint` : undefined;
  const errorId = error !== undefined ? `${name}-error` : undefined;
  const describedBy = [hintId, errorId].filter((entry) => entry !== undefined).join(" ");
  return (
    <fieldset aria-describedby={describedBy.length > 0 ? describedBy : undefined}>
      <legend className="mb-1 text-base font-semibold text-iron">{legend}</legend>
      {hint !== undefined ? (
        <p id={hintId} className="mb-2 text-sm text-iron/70">
          {hint}
        </p>
      ) : null}
      <div
        className={
          columns === 2
            ? "grid grid-cols-1 gap-3 sm:grid-cols-2"
            : "grid grid-cols-1 gap-3"
        }
      >
        {options.map((option, index) => {
          const selected = option.value === value;
          return (
            <label
              key={index}
              className={`card-choice focus-within:ring-2 focus-within:ring-slate focus-within:ring-offset-2 focus-within:ring-offset-pipe ${
                selected ? "card-choice-selected" : ""
              }`}
            >
              <input
                type="radio"
                name={name}
                value={String(index)}
                checked={selected}
                onChange={() => onChange(option.value)}
                className="sr-only"
              />
              <span className="flex items-start justify-between gap-3">
                <span className="font-display text-lg font-semibold text-iron">
                  {option.title}
                </span>
                {option.meta !== undefined ? (
                  <span className="shrink-0">{option.meta}</span>
                ) : null}
              </span>
              {option.body !== undefined ? (
                <span className="mt-1 block text-sm text-iron/80">{option.body}</span>
              ) : null}
            </label>
          );
        })}
      </div>
      {error !== undefined ? (
        <p id={errorId} role="alert" className="mt-2 text-sm font-semibold text-rust">
          {error}
        </p>
      ) : null}
    </fieldset>
  );
}
