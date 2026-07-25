export interface FollowOnEntry {
  id: string;
  name: string;
  description: string;
  priceLabel: string;
}

interface FollowOnListProps {
  entries: readonly FollowOnEntry[];
}

/**
 * The repair work the camera visit can lead to. Every entry is quoted on site,
 * so the label is either a "from" anchor or a plain statement that the tech
 * prices it after the diagnosis. No fixed price is implied.
 */
export function FollowOnList({ entries }: FollowOnListProps) {
  if (entries.length === 0) {
    return null;
  }
  return (
    <section aria-labelledby="followon-heading" className="mx-auto max-w-2xl px-4 py-8">
      <h2 id="followon-heading" className="font-display text-2xl font-bold text-iron">
        What we fix once we know the cause
      </h2>
      <p className="mt-2 max-w-prose text-base text-iron/70">
        The camera comes first because scope decides the price. The tech walks you
        through the options and quotes the work on site.
      </p>
      <ul className="mt-5 space-y-4">
        {entries.map((entry) => (
          <li
            key={entry.id}
            className="rounded-chip border-2 border-iron/15 bg-white p-4"
          >
            <div className="flex flex-wrap items-start justify-between gap-2">
              <h3 className="font-display text-lg font-semibold text-iron">{entry.name}</h3>
              <span className="readout">{entry.priceLabel}</span>
            </div>
            <p className="mt-1 max-w-prose text-base text-iron/80">{entry.description}</p>
          </li>
        ))}
      </ul>
    </section>
  );
}
