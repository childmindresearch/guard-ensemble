#!/usr/bin/env bun

import { fromTemporaryCredentials } from "@aws-sdk/credential-providers";
import { SignatureV4 } from "@smithy/signature-v4";
import { HttpRequest } from "@smithy/protocol-http";
import { Sha256 } from "@aws-crypto/sha256-js";
import { parseArgs } from "util";

import { z } from "zod";

const { positionals } = parseArgs({ allowPositionals: true });

const [path] = positionals;

if (!path) {
  console.log("fetch-api <path>");
  process.exit(0);
}

const REGION = "us-east-1";
const API_URL = process.env.ASSESSMENT_API_URL!;
const DASHBOARD_ROLE_ARN = process.env.DASHBOARD_ROLE_ARN!;

const credentials = fromTemporaryCredentials({
  params: { RoleArn: DASHBOARD_ROLE_ARN, RoleSessionName: "dashboard" },
  clientConfig: { region: REGION },
});

const signer = new SignatureV4({
  service: "lambda",
  region: REGION,
  credentials,
  sha256: Sha256,
});

const url = new URL(path, API_URL);

export async function apiGet(): Promise<unknown> {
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

const AssessmentBaseSchema = z.looseObject({
  schema_version: z.number().default(1),
  participant_code: z.string(),

  entry_tier: z.any(),
  entry_reasons: z.array(z.string()),
  any_guard_flagged: z.boolean(),
  status: AssessmentStatusSchema,

  run_id: z.string(),
  assessed_at: z.iso.datetime(),
  pipeline_version: z.string(),
  prompts_version: z.string(),

  // One key per guard model; a guard that produced nothing is serialised as null.
  guards: z.record(z.string(), z.record(z.string(), z.any()).nullable()),
  domains: z.record(z.string(), z.record(z.string(), z.any())),
  domain_incomplete: z.boolean(),
  domain_errors: z.array(z.string()),
});

const AssessmentSchema = AssessmentBaseSchema.extend({
  kind: z.literal("mirror_entry"),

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
});

export type Assessment = z.infer<typeof AssessmentSchema>;

const AssessmentsSchema = z.array(AssessmentSchema);

export type Assessments = z.infer<typeof AssessmentsSchema>;

const RunSchema = z.looseObject({
  run_id: z.string(),
  started_at: z.iso.datetime(),
  finished_at: z.iso.datetime(),
  pipeline_version: z.string(),
  prompts_version: z.string(),

  n_listed: z.number(),
  n_new: z.number(),
  n_changed: z.number(),
  n_deleted: z.number(),
  n_fetched: z.number(),
  n_invalid: z.number(),
  n_unlinked: z.number(),
  n_written: z.number(),
  n_failed: z.number(),
  n_superseded: z.number(),
  tier_counts: z.record(z.string(), z.number()),
  guard_failures: z.array(z.string()),
  domain_failed: z.boolean(),
});

export type Run = z.infer<typeof RunSchema>;

const RunsSchema = z.array(RunSchema);

export type Runs = z.infer<typeof RunsSchema>;

function schemaFor(pathname: string): z.ZodType | undefined {
  if (pathname === "/risk") return AssessmentsSchema;
  if (pathname.startsWith("/assessments/")) return AssessmentsSchema;
  if (pathname === "/runs") return RunsSchema;
  return undefined;
}

const body = await apiGet();
const schema = schemaFor(url.pathname);

if (!schema) {
  console.log(JSON.stringify(body, null, 2));
  process.exit(0);
}

const parsed = schema.safeParse(body);

if (!parsed.success) {
  console.error(z.prettifyError(parsed.error));
  process.exit(1);
}

console.log(JSON.stringify(parsed.data, null, 2));
