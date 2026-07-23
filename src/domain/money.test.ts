import { describe, expect, it } from "vitest";
import { centsToAmount, formatCentsAsUsd } from "@/domain/money";

describe("formatCentsAsUsd", () => {
  it("formats whole and fractional dollars", () => {
    expect(formatCentsAsUsd(0)).toBe("$0.00");
    expect(formatCentsAsUsd(5)).toBe("$0.05");
    expect(formatCentsAsUsd(199)).toBe("$1.99");
    expect(formatCentsAsUsd(12345)).toBe("$123.45");
  });

  it("groups thousands", () => {
    expect(formatCentsAsUsd(100000)).toBe("$1,000.00");
    expect(formatCentsAsUsd(123456789)).toBe("$1,234,567.89");
  });

  it("keeps a sign for negative cents", () => {
    expect(formatCentsAsUsd(-2599)).toBe("-$25.99");
  });

  it("rejects a non-integer number of cents", () => {
    expect(() => formatCentsAsUsd(10.5)).toThrow(RangeError);
  });
});

describe("centsToAmount", () => {
  it("renders a bare decimal without a symbol or grouping", () => {
    expect(centsToAmount(19900)).toBe("199.00");
    expect(centsToAmount(5)).toBe("0.05");
    expect(centsToAmount(100000)).toBe("1000.00");
  });

  it("rejects a non-integer number of cents", () => {
    expect(() => centsToAmount(1.5)).toThrow(RangeError);
  });
});
