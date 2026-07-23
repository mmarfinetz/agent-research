interface SummaryBarProps {
  serviceName: string | null;
  price: string | null;
  step: number;
  totalSteps: number;
}

/** Sticky readout of the chosen service and price, shown on every step. */
export function SummaryBar({ serviceName, price, step, totalSteps }: SummaryBarProps) {
  return (
    <div className="sticky top-0 z-30 border-b border-iron/10 bg-pipe/95 px-4 py-2 backdrop-blur">
      <div className="mx-auto flex max-w-md items-center justify-between gap-3">
        <span className="readout" aria-live="polite">
          <span aria-hidden="true">&#9642;</span>
          {serviceName !== null ? (
            <span>
              {serviceName}
              {price !== null ? ` · ${price}` : ""}
            </span>
          ) : (
            <span>Choose a service</span>
          )}
        </span>
        <span className="shrink-0 text-sm font-semibold text-iron/70">
          Step {step} of {totalSteps}
        </span>
      </div>
    </div>
  );
}
