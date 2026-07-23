import { describe, expect, it } from "vitest";
import { formatCentsAsUsd } from "@/domain/money";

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
