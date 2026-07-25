import Link from "next/link";

export interface TownLink {
  slug: string;
  name: string;
  state: string;
}

interface TownLinksProps {
  towns: readonly TownLink[];
  currentSlug?: string;
}

/** Internal links to the local pages. Renders nothing when no towns are set. */
export function TownLinks({ towns, currentSlug }: TownLinksProps) {
  const others = towns.filter((town) => town.slug !== currentSlug);
  if (others.length === 0) {
    return null;
  }
  return (
    <section aria-labelledby="towns-heading" className="border-t border-iron/10 bg-white">
      <div className="mx-auto max-w-2xl px-4 py-8">
        <h2 id="towns-heading" className="font-display text-xl font-bold text-iron">
          Towns we cover
        </h2>
        <ul className="mt-3 flex flex-wrap gap-2">
          {others.map((town) => (
            <li key={town.slug}>
              <Link
                href={`/areas/${town.slug}`}
                className="inline-block rounded-chip border-2 border-slate/30 bg-white px-3 py-1.5 text-base font-semibold text-slate"
              >
                {town.name}, {town.state}
              </Link>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}
