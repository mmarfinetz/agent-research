import { test, expect, type Page } from "@playwright/test";
import AxeBuilder from "@axe-core/playwright";

async function fillZipInArea(page: Page) {
  await page.getByLabel("Your ZIP code").fill("10001");
  // Blur to trigger the on-blur service-area check.
  await page.getByRole("heading", { name: "Where and what" }).click();
  await expect(page.getByText("In the service area.")).toBeVisible();
}

async function selectService(page: Page, name: string) {
  const group = page.getByRole("group", { name: "What do you need?" });
  await group.locator("label", { hasText: name }).click();
}

async function fillContactStep(page: Page) {
  await page.getByLabel("Your name").fill("Sample Homeowner");
  await page.getByLabel("Mobile number").fill("(555) 555-0123");
  await page.getByLabel("Street address").fill("1 Test Street");
  const windows = page.getByRole("group", { name: "Pick an arrival window" });
  await windows.locator("label").first().click();
}

function noSeriousOrCritical(violations: { impact?: string | null }[]) {
  return violations.filter(
    (violation) => violation.impact === "serious" || violation.impact === "critical",
  );
}

test.describe("booking funnel", () => {
  test("happy path at 390px reaches the confirmation", async ({ page }) => {
    await page.route("**/api/booking", (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ submissionId: "e2e-happy" }),
      }),
    );

    await page.goto("/book");
    await fillZipInArea(page);
    await selectService(page, "Sewer camera inspection");
    await page.getByRole("button", { name: "Continue" }).click();

    // Step 2: the situation, all optional.
    const scope = page.getByRole("group", { name: "What is backing up?" });
    await scope.locator("label", { hasText: "A few fixtures at once" }).click();
    const recurrence = page.getByRole("group", { name: "Is this the first time?" });
    await recurrence.locator("label", { hasText: "It has happened before" }).click();
    await page.getByRole("button", { name: "Continue" }).click();

    // Step 3: contact and arrival window.
    await fillContactStep(page);
    await page.getByRole("button", { name: "Book the visit" }).click();

    await expect(page).toHaveURL(/\/book\/confirmation/);
    await expect(page.getByText("Request received")).toBeVisible();
    await expect(page.getByText("Sewer camera inspection", { exact: true })).toBeVisible();
    await expect(page.getByText("1 Test Street", { exact: false })).toBeVisible();
    await expect(page.getByText("Clear access to the cleanout", { exact: false })).toBeVisible();
  });

  test("out-of-area ZIP swaps to the call-now card and issues no booking request", async ({
    page,
  }) => {
    let bookingRequested = false;
    page.on("request", (request) => {
      if (request.url().includes("/api/booking")) {
        bookingRequested = true;
      }
    });

    await page.goto("/book");
    await page.getByLabel("Your ZIP code").fill("99999");
    await page.getByRole("heading", { name: "Where and what" }).click();

    await expect(page.getByText("Outside the online booking area")).toBeVisible();
    await expect(
      page.getByRole("link", { name: /Call \(555\) 555-0123/ }).first(),
    ).toBeVisible();
    await expect(page.getByRole("group", { name: "What do you need?" })).toHaveCount(0);
    expect(bookingRequested).toBe(false);
  });

  test("validation error is announced and focus moves to the first invalid field", async ({
    page,
  }) => {
    await page.goto("/book");
    await page.getByRole("button", { name: "Continue" }).click();

    const zipError = page.getByRole("alert").filter({ hasText: "Enter your 5 digit ZIP code." });
    await expect(zipError).toBeVisible();
    await expect(page.getByLabel("Your ZIP code")).toBeFocused();
  });

  test("refresh mid-flow restores entered values", async ({ page }) => {
    await page.goto("/book");
    await fillZipInArea(page);
    await selectService(page, "Drain cabling");
    await page.getByRole("button", { name: "Continue" }).click();

    await expect(page.getByText("Step 2 of 3")).toBeVisible();
    await page.reload();

    await expect(page.getByText("Step 2 of 3")).toBeVisible();
    await expect(page.getByText("Drain cabling", { exact: false })).toBeVisible();
  });

  test("submission failure keeps the form and shows the call fallback", async ({ page }) => {
    await page.route("**/api/booking", (route) =>
      route.fulfill({
        status: 500,
        contentType: "application/json",
        body: JSON.stringify({ error: "boom" }),
      }),
    );

    await page.goto("/book");
    await fillZipInArea(page);
    await selectService(page, "Sewer camera inspection");
    await page.getByRole("button", { name: "Continue" }).click();
    await page.getByRole("button", { name: "Continue" }).click();
    await fillContactStep(page);
    await page.getByRole("button", { name: "Book the visit" }).click();

    await expect(page.getByText("The booking did not go through.", { exact: false })).toBeVisible();
    await expect(page.getByText("Prefer to talk to a person?")).toBeVisible();
    // The form is still filled and we are still on /book.
    await expect(page).toHaveURL(/\/book$/);
    await expect(page.getByLabel("Your name")).toHaveValue("Sample Homeowner");
  });

  test("no serious or critical accessibility violations on key pages", async ({ page }) => {
    for (const path of ["/", "/book", "/book/confirmation"]) {
      await page.goto(path);
      const results = await new AxeBuilder({ page }).analyze();
      const blocking = noSeriousOrCritical(results.violations);
      expect(blocking, `${path} axe violations: ${JSON.stringify(blocking, null, 2)}`).toEqual([]);
    }
  });
});
