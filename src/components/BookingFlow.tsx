"use client";

import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import { useRouter } from "next/navigation";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import {
  bookingFormSchema,
  toBookingRequest,
  type BookingFormValues,
} from "@/domain/booking";
import { checkServiceArea, type ServiceAreaResult } from "@/domain/serviceArea";
import type { ArrivalWindow } from "@/domain/slots";
import type { PhoneContact } from "@/components/types";
import { ChoiceGroup } from "@/components/ChoiceGroup";
import { TextField } from "@/components/TextField";
import { CallNowCard } from "@/components/CallNowCard";
import { SummaryBar } from "@/components/SummaryBar";
import { ArrowGlyph } from "@/components/icons";
import { track } from "@/lib/track";

const STORAGE_KEY = "drain-booking-v1";
const CONFIRMATION_KEY = "drain-booking-confirmation-v1";
const TOTAL_STEPS = 3;

export interface ServiceCard {
  id: BookingFormValues["serviceId"];
  name: string;
  whatTechDoes: string;
  customerReceives: string;
  price: string;
}

interface BookingFlowProps {
  services: readonly ServiceCard[];
  serviceAreaZips: readonly string[];
  windows: readonly ArrivalWindow[];
  phone: PhoneContact | null;
  initialServiceId?: BookingFormValues["serviceId"];
}

type SubmitState =
  | { status: "idle" }
  | { status: "submitting" }
  | { status: "error"; message: string };

const STEP_FIELDS: Record<number, readonly (keyof BookingFormValues)[]> = {
  1: ["zip", "serviceId"],
  2: [],
  3: ["fullName", "phone", "streetAddress", "arrivalWindowId"],
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function clampStep(value: number): number {
  if (value < 1) return 1;
  if (value > TOTAL_STEPS) return TOTAL_STEPS;
  return Math.round(value);
}

export function BookingFlow({
  services,
  serviceAreaZips,
  windows,
  phone,
  initialServiceId,
}: BookingFlowProps) {
  const router = useRouter();
  const [step, setStep] = useState(1);
  const [area, setArea] = useState<ServiceAreaResult | null>(null);
  const [submit, setSubmit] = useState<SubmitState>({ status: "idle" });
  const stepRef = useRef(step);
  const restoredRef = useRef(false);

  const {
    register,
    handleSubmit,
    watch,
    setValue,
    trigger,
    getValues,
    reset,
    formState: { errors },
  } = useForm<BookingFormValues>({
    resolver: zodResolver(bookingFormSchema),
    mode: "onBlur",
    defaultValues: {
      serviceId: initialServiceId,
      zip: "",
      fullName: "",
      phone: "",
      email: "",
      streetAddress: "",
      arrivalWindowId: "",
    },
  });

  const serviceId = watch("serviceId");
  const scope = watch("scope");
  const sewageBackup = watch("sewageBackup");
  const recurrence = watch("recurrence");
  const arrivalWindowId = watch("arrivalWindowId");
  const selectedService = services.find((service) => service.id === serviceId) ?? null;

  // Restore any saved progress once, and seed history for browser back.
  useEffect(() => {
    if (restoredRef.current) return;
    restoredRef.current = true;
    track("booking_started");
    try {
      const raw = window.sessionStorage.getItem(STORAGE_KEY);
      if (raw !== null) {
        const parsed: unknown = JSON.parse(raw);
        if (isRecord(parsed)) {
          if (isRecord(parsed.values)) {
            reset({ ...getValues(), ...(parsed.values as Partial<BookingFormValues>) });
          }
          if (typeof parsed.step === "number") {
            const restored = clampStep(parsed.step);
            stepRef.current = restored;
            setStep(restored);
          }
        }
      }
    } catch {
      // Corrupt storage: start fresh rather than fail.
    }
    const existing = isRecord(window.history.state) ? window.history.state : {};
    window.history.replaceState({ ...existing, bookingStep: stepRef.current }, "");
  }, [reset, getValues]);

  // Persist form values as they change.
  useEffect(() => {
    const subscription = watch((values) => {
      try {
        window.sessionStorage.setItem(
          STORAGE_KEY,
          JSON.stringify({ values, step: stepRef.current }),
        );
      } catch {
        // Storage may be unavailable; progress is a convenience, not a control.
      }
    });
    return () => subscription.unsubscribe();
  }, [watch]);

  // Persist the current step.
  useEffect(() => {
    stepRef.current = step;
    try {
      window.sessionStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ values: getValues(), step }),
      );
    } catch {
      // ignore
    }
  }, [step, getValues]);

  // Browser back and forward move between steps.
  useEffect(() => {
    function onPop(event: PopStateEvent) {
      const state: unknown = event.state;
      const next =
        isRecord(state) && typeof state.bookingStep === "number"
          ? clampStep(state.bookingStep)
          : 1;
      setStep(next);
    }
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  function focusFirstInvalid(fields: readonly (keyof BookingFormValues)[]) {
    for (const field of fields) {
      const element = document.querySelector(`[name="${String(field)}"]`);
      if (element instanceof HTMLElement && errors[field] !== undefined) {
        element.focus();
        return;
      }
    }
  }

  function evaluateArea(): ServiceAreaResult | null {
    const zip = getValues("zip").trim();
    if (!/^\d{5}$/.test(zip)) {
      return null;
    }
    const result = checkServiceArea(zip, serviceAreaZips);
    setArea(result);
    track("zip_checked", { status: result.status });
    return result;
  }

  async function goNext() {
    const fields = STEP_FIELDS[step];
    const valid = await trigger(fields);
    if (!valid) {
      for (const field of fields) {
        const fieldValid = await trigger(field);
        if (!fieldValid) {
          const element = document.querySelector(`[name="${String(field)}"]`);
          if (element instanceof HTMLElement) element.focus();
          break;
        }
      }
      return;
    }
    if (step === 1) {
      const result = evaluateArea();
      if (result === null || result.status !== "in-area") {
        return;
      }
    }
    if (step === 2) {
      track("situation_completed");
    }
    const next = clampStep(step + 1);
    const existing = isRecord(window.history.state) ? window.history.state : {};
    window.history.pushState({ ...existing, bookingStep: next }, "");
    setStep(next);
  }

  function goBack() {
    if (step === 1) return;
    window.history.back();
  }

  async function onValid(values: BookingFormValues) {
    setSubmit({ status: "submitting" });
    try {
      const request = toBookingRequest(values);
      const response = await fetch("/api/booking", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(request),
      });
      if (!response.ok) {
        track("booking_failed", { httpStatus: response.status });
        setSubmit({
          status: "error",
          message: "The booking did not go through. Try again, or call the office.",
        });
        return;
      }
      const data: unknown = await response.json();
      const submissionId =
        isRecord(data) && typeof data.submissionId === "string" ? data.submissionId : "";
      const selectedWindow = windows.find((window) => window.id === values.arrivalWindowId) ?? null;
      window.sessionStorage.setItem(
        CONFIRMATION_KEY,
        JSON.stringify({
          submissionId,
          service: selectedService,
          window: selectedWindow,
          fullName: request.fullName,
          streetAddress: request.streetAddress,
          zip: request.zip,
        }),
      );
      window.sessionStorage.removeItem(STORAGE_KEY);
      track("booking_submitted", { submissionId });
      router.push("/book/confirmation");
    } catch {
      track("booking_failed", { reason: "network" });
      setSubmit({
        status: "error",
        message: "Something went wrong sending the booking. Try again, or call the office.",
      });
    }
  }

  function onInvalid() {
    focusFirstInvalid(STEP_FIELDS[3]);
  }

  function onFormSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (step < TOTAL_STEPS) {
      void goNext();
    } else {
      void handleSubmit(onValid, onInvalid)();
    }
  }

  const outOfArea = area !== null && area.status !== "in-area";

  return (
    <div className="pb-24">
      <SummaryBar
        serviceName={selectedService?.name ?? null}
        price={selectedService?.price ?? null}
        step={step}
        totalSteps={TOTAL_STEPS}
      />

      <form onSubmit={onFormSubmit} noValidate className="mx-auto max-w-md px-4 py-5">
        {step === 1 ? (
          <section aria-labelledby="step1-heading" className="space-y-5">
            <h1 id="step1-heading" className="font-display text-2xl font-bold text-iron">
              Where and what
            </h1>

            <TextField
              id="zip"
              label="Your ZIP code"
              inputMode="numeric"
              autoComplete="postal-code"
              maxLength={10}
              hint="We check this against the service area before anything else."
              error={errors.zip?.message}
              {...register("zip", {
                onBlur: () => {
                  evaluateArea();
                },
              })}
            />

            {area !== null && area.status === "in-area" ? (
              <p className="text-sm font-semibold text-signal">In the service area.</p>
            ) : null}

            {outOfArea && area !== null ? (
              <CallNowCard
                title="Outside the online booking area"
                reason={
                  area.status === "out-of-area"
                    ? area.fallbackReason
                    : area.reason
                }
                phone={phone}
              />
            ) : (
              <>
                <ChoiceGroup
                  legend="What do you need?"
                  name="serviceId"
                  value={serviceId}
                  onChange={(value) => {
                    setValue("serviceId", value, { shouldValidate: true, shouldDirty: true });
                    track("service_selected", { serviceId: value });
                  }}
                  error={errors.serviceId?.message}
                  options={services.map((service) => ({
                    value: service.id,
                    title: service.name,
                    body: (
                      <>
                        <span className="block">{service.whatTechDoes}</span>
                        <span className="mt-1 block text-iron">
                          You get: {service.customerReceives}
                        </span>
                      </>
                    ),
                    meta: <span className="readout">{service.price}</span>,
                  }))}
                />
                <button type="submit" className="btn-primary">
                  Continue
                  <ArrowGlyph />
                </button>
              </>
            )}
          </section>
        ) : null}

        {step === 2 ? (
          <section aria-labelledby="step2-heading" className="space-y-6">
            <h1 id="step2-heading" className="font-display text-2xl font-bold text-iron">
              What is going on
            </h1>
            <p className="text-sm text-iron/70">
              All optional. A few taps help the tech arrive ready.
            </p>

            <ChoiceGroup
              legend="What is backing up?"
              name="scope"
              value={scope}
              onChange={(value) => setValue("scope", value, { shouldDirty: true })}
              options={[
                { value: "one-fixture", title: "Just one sink, tub, or toilet" },
                { value: "few-fixtures", title: "A few fixtures at once" },
                { value: "whole-house", title: "Everything, or the lowest drains" },
                { value: "not-sure", title: "Not sure" },
              ]}
            />

            <ChoiceGroup
              legend="Any sewage or dirty water coming up?"
              name="sewageBackup"
              value={sewageBackup}
              onChange={(value) => setValue("sewageBackup", value, { shouldDirty: true })}
              columns={2}
              options={[
                { value: true, title: "Yes" },
                { value: false, title: "No" },
              ]}
            />

            <ChoiceGroup
              legend="Is this the first time?"
              name="recurrence"
              value={recurrence}
              onChange={(value) => setValue("recurrence", value, { shouldDirty: true })}
              options={[
                { value: "first-time", title: "First time it has happened" },
                { value: "happened-before", title: "It has happened before" },
                {
                  value: "keeps-happening",
                  title: "It keeps coming back, even after a snake",
                },
              ]}
            />

            <div className="flex gap-3">
              <button type="button" onClick={goBack} className="btn-secondary">
                Back
              </button>
              <button type="submit" className="btn-primary">
                Continue
                <ArrowGlyph />
              </button>
            </div>
          </section>
        ) : null}

        {step === 3 ? (
          <section aria-labelledby="step3-heading" className="space-y-5">
            <h1 id="step3-heading" className="font-display text-2xl font-bold text-iron">
              Where to send the tech
            </h1>

            <TextField
              id="fullName"
              label="Your name"
              autoComplete="name"
              error={errors.fullName?.message}
              {...register("fullName")}
            />
            <TextField
              id="phone"
              label="Mobile number"
              type="tel"
              inputMode="tel"
              autoComplete="tel"
              hint="Dispatch texts or calls to confirm the arrival window."
              error={errors.phone?.message}
              {...register("phone")}
            />
            <TextField
              id="email"
              label="Email (optional)"
              type="email"
              autoComplete="email"
              error={errors.email?.message}
              {...register("email")}
            />
            <TextField
              id="streetAddress"
              label="Street address"
              autoComplete="address-line1"
              error={errors.streetAddress?.message}
              {...register("streetAddress")}
            />

            {windows.length > 0 ? (
              <ChoiceGroup
                legend="Pick an arrival window"
                name="arrivalWindowId"
                value={arrivalWindowId}
                onChange={(value) =>
                  setValue("arrivalWindowId", value, { shouldValidate: true, shouldDirty: true })
                }
                error={errors.arrivalWindowId?.message}
                options={windows.map((window) => ({
                  value: window.id,
                  title: window.dayLabel,
                  meta: (
                    <span className="readout">
                      {window.startLabel} to {window.endLabel}
                    </span>
                  ),
                }))}
              />
            ) : (
              <CallNowCard
                title="Windows are not available online right now"
                reason="Call the office and dispatch will set an arrival window with you."
                phone={phone}
              />
            )}

            {submit.status === "error" ? (
              <div role="alert" className="space-y-3">
                <p className="text-sm font-semibold text-rust">{submit.message}</p>
                <CallNowCard
                  title="Prefer to talk to a person?"
                  reason="Your details are still here. Call and we can book it over the phone."
                  phone={phone}
                />
              </div>
            ) : null}

            <div className="flex gap-3">
              <button type="button" onClick={goBack} className="btn-secondary">
                Back
              </button>
              <button
                type="submit"
                className="btn-primary"
                disabled={submit.status === "submitting" || windows.length === 0}
              >
                {submit.status === "submitting" ? "Booking..." : "Book the visit"}
              </button>
            </div>
          </section>
        ) : null}
      </form>
    </div>
  );
}
