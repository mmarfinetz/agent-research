import { defineConfig } from "@playwright/test";

// The booking traffic is a person on a phone next to a backing-up drain, so the
// default viewport is 390px. The pre-installed Chromium is used directly because
// the pinned @playwright/test version expects a different revision.
export default defineConfig({
  testDir: "./e2e",
  fullyParallel: false,
  workers: 1,
  forbidOnly: true,
  reporter: [["list"]],
  timeout: 60000,
  expect: { timeout: 10000 },
  use: {
    baseURL: "http://127.0.0.1:3210",
    viewport: { width: 390, height: 844 },
    trace: "off",
    launchOptions: {
      executablePath: "/opt/pw-browsers/chromium",
    },
  },
  webServer: {
    command: "pnpm exec next start -p 3210",
    url: "http://127.0.0.1:3210/book",
    reuseExistingServer: false,
    timeout: 120000,
    env: {
      BOOKING_SERVICE_AREA_ZIPS: "10001,10002",
      BOOKING_TIMEZONE: "America/New_York",
      BOOKING_WEEKDAY_HOURS: "08:00-17:00",
      BOOKING_PHONE_DIGITS: "15555550123",
      BOOKING_PHONE_DISPLAY: "(555) 555-0123",
      BOOKING_NAME: "Test Drain Service",
      BOOKING_EMAIL: "book@example.test",
      BOOKING_LICENSE_NUMBER: "MPL-12345",
      BOOKING_INSURANCE_STATEMENT: "Licensed and insured in the state of operation.",
    },
  },
});
