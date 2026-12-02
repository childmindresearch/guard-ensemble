#!/usr/bin/env bun

import { fromTemporaryCredentials } from "@aws-sdk/credential-providers";
import { SignatureV4 } from "@smithy/signature-v4";
import { HttpRequest } from "@smithy/protocol-http";
import { Sha256 } from "@aws-crypto/sha256-js";

import { z } from "zod";

const $start_time = performance.now();

const REGION = "us-east-1";
const API_URL = process.env.ASSESSMENT_API_URL!;
const DASHBOARD_ROLE_ARN = process.env.DASHBOARD_ROLE_ARN!;

const credentials = fromTemporaryCredentials({
  params: { RoleArn: DASHBOARD_ROLE_ARN, RoleSessionName: "dashboard" },
  clientConfig: { region: REGION },
});

const $creds_time = performance.now();

console.error(`Resolved credentials in ${$creds_time - $start_time}ms`);

const signer = new SignatureV4({
  service: "lambda",
  region: REGION,
  credentials,
  sha256: Sha256,
});

const $signer_time = performance.now();

console.error(`Initialized signer in ${$signer_time - $creds_time}ms`);

export async function apiGet(path: string, query: Record<string, string> = {}): Promise<unknown> {
  const url = new URL(path, API_URL);
  for (const [k, v] of Object.entries(query)) url.searchParams.set(k, v);

  const request = new HttpRequest({
    method: "GET",
    protocol: url.protocol,
    hostname: url.hostname,
    path: url.pathname,
    query: Object.fromEntries(url.searchParams),
    headers: { host: url.hostname },
  });

  const signed = await signer.sign(request);
  const res = await fetch(url, { method: "GET", headers: signed.headers });

  if (!res.ok) {
    throw new Error(`${res.status} ${res.statusText}: ${await res.text()}`);
  }

  return await res.json();
}

const AssessmentStatusSchema = z.literal(["complete", "partial", "superseded"]);

export type AssessmentStatus = z.infer<typeof AssessmentStatusSchema>;

const AssessmentSchema = z.object({
  schema_version: z.number().default(1),
  participant_code: z.string(),
  mirror_entry_id: z.number(),
  mirror_user_id: z.number(),
  mirror_research_id: z.number(),
  mirror_entry_date: z.iso.datetime(),
  mirror_entry_type: z.string(),
  mirror_key: z.string(),
  mirror_pulled_at: z.iso.datetime(),
  mirror_source_etag: z.string(),
  mirror_source_last_modified: z.iso.datetime().nullish(),
  mirror_flags: z.record(z.string(), z.boolean().nullish()),

  entry_tier: z.any(),
  entry_reasons: z.array(z.string()),
  any_guard_flagged: z.boolean(),
  status: AssessmentStatusSchema,

  run_id: z.string(),
  assessed_at: z.iso.datetime(),
  pipeline_version: z.string(),
  prompts_version: z.string(),

  guards: z.record(z.string(), z.record(z.string(), z.any())),
  domains: z.record(z.string(), z.record(z.string(), z.any())),
  domain_incomplete: z.boolean(),
  domain_errors: z.array(z.string()),
});

export type Assessment = z.infer<typeof AssessmentSchema>;

const AssessmentsSchema = z.array(AssessmentSchema);

export type Assessments = z.infer<typeof AssessmentsSchema>;

const $api_start_time = performance.now();

const body = await apiGet("/risk");

const $api_end_time = performance.now();

console.error(`Fetched data in ${$api_end_time - $api_start_time}ms`);

const parsed = AssessmentsSchema.safeParse(body);

const $parse_time = performance.now();

console.error(`Parsed data in ${$parse_time - $api_end_time}ms`);

if (!parsed.success) {
  console.log(parsed.error);
  process.exit(1);
}

console.log(JSON.stringify(parsed.data, null, 2));
