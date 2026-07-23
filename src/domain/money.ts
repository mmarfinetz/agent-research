// All money is integer cents. No floating point arithmetic on prices, and no
// Number.prototype.toFixed on dollars. Formatting works on the decimal digits
// of the integer directly.

/** Format integer cents as a US dollar string. 12345 becomes "$123.45". */
export function formatCentsAsUsd(cents: number): string {
  if (!Number.isInteger(cents)) {
    throw new RangeError("cents must be an integer number of cents");
  }
  const negative = cents < 0;
  const absoluteCents = negative ? -cents : cents;
  const digits = String(absoluteCents).padStart(3, "0");
  const splitAt = digits.length - 2;
  const dollarDigits = digits.slice(0, splitAt);
  const centDigits = digits.slice(splitAt);
  const grouped = groupThousands(dollarDigits);
  const sign = negative ? "-" : "";
  return `${sign}$${grouped}.${centDigits}`;
}

/** Integer cents to a bare decimal amount for structured data. 19900 -> "199.00". */
export function centsToAmount(cents: number): string {
  if (!Number.isInteger(cents)) {
    throw new RangeError("cents must be an integer number of cents");
  }
  const negative = cents < 0;
  const absoluteCents = negative ? -cents : cents;
  const digits = String(absoluteCents).padStart(3, "0");
  const splitAt = digits.length - 2;
  const sign = negative ? "-" : "";
  return `${sign}${digits.slice(0, splitAt)}.${digits.slice(splitAt)}`;
}

function groupThousands(digits: string): string {
  let out = "";
  let sinceComma = 0;
  for (let i = digits.length - 1; i >= 0; i -= 1) {
    out = digits.charAt(i) + out;
    sinceComma += 1;
    if (sinceComma === 3 && i > 0) {
      out = `,${out}`;
      sinceComma = 0;
    }
  }
  return out;
}
