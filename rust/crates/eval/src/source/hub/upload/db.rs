// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! The pinned PostgREST write plane and resume probes.
//!
//! Wire mechanics mirror postgrest-py 2.28.2 defaults: every write carries
//! `Prefer: return=representation`, upserts append
//! `resolution=merge-duplicates`/`resolution=ignore-duplicates` and the
//! `on_conflict` query parameter. An
//! ignore-duplicates upsert that hits an existing row returns an **empty**
//! representation; the oracle never reads trial/trial_model responses,
//! so an empty body is success, never a
//! failure. Merge-duplicates upserts return the pre-existing or updated row
//! whose `id` the agent/model upserts read back.
//!
//! Retry policy: the oracle retries table/RPC calls only on transient
//! network errors and `PGRST301/302/303` bearer expiry
//! (`RPC_MAX_ATTEMPTS` = 3) — never on 429/5xx, so a landed-but-unacknowledged
//! insert is never blindly replayed. The shared `send_retried` covers the
//! bearer-refresh half with compare-and-clear invalidation; write calls pass
//! `retry_transient_status: false` to keep 429/5xx non-retryable.

use reqwest::Method;
use serde::Serialize;
use serde_json::Value;

use super::UploadError;
use super::rows::{
    AgentInsert, AgentRecord, HarborJobFinalize, HarborJobInsert, HarborJobRecord,
    HarborJobVisibilityUpdate, HarborTrialArtifactsUpdate, HarborTrialInsert,
    HarborTrialModelInsert, HarborTrialModelRecord, HarborTrialRecord, ModelInsert, ModelRecord,
    OrgRecord, OwnerOrg,
};
use crate::source::hub::transport::HubTransport;
use crate::source::hub::{
    HubClient, HubError, METADATA_RESPONSE_BYTES, Prepared, failure, success,
};

/// PostgREST "function not found" — the enumerated undeployed signal for the
/// `list_my_orgs` legacy fallback.
const PGRST_UNDEPLOYED_FUNCTION: &str = "PGRST202";
/// PostgREST "relationship not found" (the `organization` FK embed on a Hub
/// that predates org ownership) and PostgreSQL "undefined column" (no
/// `org_id` column) — the enumerated undeployed signals for the owner-org
/// probe. The oracle swallows *every* APIError there and fails the guard open;
/// natively only these degrade to "can't tell" and
/// any other error fails the re-upload (labeled strictness divergence (i)).
const PGRST_UNDEPLOYED_RELATIONSHIP: &str = "PGRST200";
const PG_UNDEFINED_COLUMN: &str = "42703";

const PAGE_SIZE: usize = 1000;

/// The full job select for the resume sweep's comparison probe — a far wider
/// select than the oracle's visibility/`get_job` probes, per the
/// full-record comparison rule.
const JOB_RECORD_SELECT: &str =
    "id,job_name,started_at,config,visibility,archive_path,finished_at,log_path,n_planned_trials";

/// The full trial select: the complete `insert_trial` column set plus the
/// `archive_path`/`trajectory_path` publish fields.
const TRIAL_RECORD_SELECT: &str = "id,trial_name,task_name,task_content_hash,lock,job_id,agent_id,config,started_at,finished_at,rewards,exception_type,environment_setup_started_at,environment_setup_finished_at,agent_setup_started_at,agent_setup_finished_at,agent_execution_started_at,agent_execution_finished_at,verifier_started_at,verifier_finished_at,archive_path,trajectory_path";

/// The trial_model comparison select column set.
const TRIAL_MODEL_SELECT: &str =
    "trial_id,model_id,n_input_tokens,n_cache_tokens,n_output_tokens,cost_usd";

/// A fine-grained outcome for the `list_my_orgs` RPC so the PGRST202 legacy
/// fallback stays distinguishable from real failures.
enum OrgsOutcome {
    Orgs(Vec<OrgRecord>),
    /// The RPC is not deployed on this Hub.
    Undeployed,
}

/// The PostgREST error code from a failed response body, when the server sent
/// one. Response bodies are never diagnostics — only the machine-readable
/// code is extracted.
fn error_code(response: &crate::source::hub::transport::HubResponse) -> Option<String> {
    serde_json::from_slice::<Value>(&response.body)
        .ok()
        .and_then(|value| value.get("code").and_then(Value::as_str).map(str::to_owned))
}

fn first_row_id(body: &[u8]) -> Result<String, UploadError> {
    let value: Value =
        serde_json::from_slice(body).map_err(|_| HubError::Protocol("response JSON"))?;
    value
        .as_array()
        .and_then(|rows| rows.first())
        .and_then(|row| row.get("id"))
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or(HubError::Protocol("upsert returned no row").into())
}

impl<T: HubTransport> HubClient<T> {
    /// Sends one write-plane call: `Prefer` header, three trials, and the
    /// oracle's write retry policy — bearer-expiry refresh and transport
    /// retries only, never 429/5xx.
    fn write(
        &self,
        method: Method,
        path: &str,
        query: Vec<(String, String)>,
        prefer: &str,
        body: &impl Serialize,
    ) -> Result<crate::source::hub::transport::HubResponse, UploadError> {
        let mut url = self
            .config
            .packages
            .url
            .join(path)
            .map_err(|_| HubError::Protocol("service request path"))?;
        if !query.is_empty() {
            url.query_pairs_mut().extend_pairs(
                query
                    .iter()
                    .map(|(name, value)| (name.as_str(), value.as_str())),
            );
        }
        let body = serde_json::to_vec(body).map_err(|_| HubError::Protocol("request JSON"))?;
        let response = self.send_retried(
            crate::source::hub::Plane::Packages,
            &Prepared {
                method,
                headers: vec![("Prefer".into(), prefer.to_owned())],
                url,
                body,
                max_bytes: METADATA_RESPONSE_BYTES,
                timeout: std::time::Duration::from_secs(30),
                retry_transient_status: false,
            },
            3,
        )?;
        success(&response)?;
        Ok(response)
    }

    /// `upsert_agent`: merge-upsert on
    /// `(added_by, name, version)`, returning the row's UUID.
    pub fn upsert_agent(&self, name: &str, version: &str) -> Result<String, UploadError> {
        let response = self.write(
            Method::POST,
            "rest/v1/agent",
            vec![("on_conflict".into(), "added_by,name,version".into())],
            "return=representation,resolution=merge-duplicates",
            &AgentInsert {
                name: name.to_owned(),
                version: version.to_owned(),
            },
        )?;
        first_row_id(&response.body)
    }

    /// `upsert_model`: merge-upsert on
    /// `(added_by, name, provider)`, returning the row's UUID. `provider`
    /// `None` omits the column so the DB default fires.
    pub fn upsert_model(&self, name: &str, provider: Option<&str>) -> Result<String, UploadError> {
        let response = self.write(
            Method::POST,
            "rest/v1/model",
            vec![("on_conflict".into(), "added_by,name,provider".into())],
            "return=representation,resolution=merge-duplicates",
            &ModelInsert {
                name: name.to_owned(),
                provider: provider.map(str::to_owned),
            },
        )?;
        first_row_id(&response.body)
    }

    /// `insert_job`: insert the job row with
    /// `archive_path`/`finished_at`/`log_path` NULL unless the row carries
    /// them (the streaming start shape is all-NULL).
    pub fn insert_job(&self, row: &HarborJobInsert) -> Result<(), UploadError> {
        self.write(
            Method::POST,
            "rest/v1/job",
            Vec::new(),
            "return=representation",
            row,
        )?;
        Ok(())
    }

    /// `finalize_job`: publish the job archive path,
    /// completion timestamp and optional log path onto the existing row.
    pub fn finalize_job(
        &self,
        job_id: &str,
        update: &HarborJobFinalize,
    ) -> Result<(), UploadError> {
        self.write(
            Method::PATCH,
            "rest/v1/job",
            vec![("id".into(), format!("eq.{job_id}"))],
            "return=representation",
            update,
        )?;
        Ok(())
    }

    /// `update_job_visibility`, authorized by the
    /// owner-update RLS policy.
    pub fn update_job_visibility(&self, job_id: &str, visibility: &str) -> Result<(), UploadError> {
        self.write(
            Method::PATCH,
            "rest/v1/job",
            vec![("id".into(), format!("eq.{job_id}"))],
            "return=representation",
            &HarborJobVisibilityUpdate {
                visibility: visibility.to_owned(),
            },
        )?;
        Ok(())
    }

    /// `insert_trial`: reserve the trial row with
    /// NULL artifact paths, conflict-safe on `id` (ignore-duplicates), before
    /// any storage write.
    pub fn insert_trial(&self, row: &HarborTrialInsert) -> Result<(), UploadError> {
        self.write(
            Method::POST,
            "rest/v1/trial",
            vec![("on_conflict".into(), "id".into())],
            "return=representation,resolution=ignore-duplicates",
            row,
        )?;
        Ok(())
    }

    /// `finalize_trial_artifacts`: publish the
    /// archive/trajectory paths last. The update must return exactly the
    /// target row or the call fails.
    pub fn finalize_trial_artifacts(
        &self,
        trial_id: &str,
        update: &HarborTrialArtifactsUpdate,
    ) -> Result<(), UploadError> {
        let response = self.write(
            Method::PATCH,
            "rest/v1/trial",
            vec![("id".into(), format!("eq.{trial_id}"))],
            "return=representation",
            update,
        )?;
        let value: Value = serde_json::from_slice(&response.body)
            .map_err(|_| HubError::Protocol("response JSON"))?;
        let rows = value
            .as_array()
            .ok_or(HubError::Protocol("finalize response is not a row array"))?;
        if rows.len() != 1 || rows[0].get("id").and_then(Value::as_str) != Some(trial_id) {
            return Err(UploadError::NotConfirmed("trial artifact"));
        }
        Ok(())
    }

    /// `insert_trial_model`: conflict-safe on
    /// `(trial_id, model_id)` (ignore-duplicates).
    pub fn insert_trial_model(&self, row: &HarborTrialModelInsert) -> Result<(), UploadError> {
        self.write(
            Method::POST,
            "rest/v1/trial_model",
            vec![("on_conflict".into(), "trial_id,model_id".into())],
            "return=representation,resolution=ignore-duplicates",
            row,
        )?;
        Ok(())
    }

    /// The full-record job probe for the resume sweep: the row when visible,
    /// `None` when absent or RLS-hidden (`get_job` —
    /// RLS-invisible is deliberately indistinguishable from absent).
    pub fn get_job_record(&self, job_id: &str) -> Result<Option<HarborJobRecord>, UploadError> {
        let rows: Vec<HarborJobRecord> = serde_json::from_value(self.json(
            crate::source::hub::Plane::Packages,
            crate::source::hub::Call::get(
                "rest/v1/job".into(),
                vec![
                    ("select".into(), JOB_RECORD_SELECT.into()),
                    ("id".into(), format!("eq.{job_id}")),
                    ("limit".into(), "1".into()),
                ],
            ),
            true,
        )?)
        .map_err(|_| HubError::Protocol("job record shape"))?;
        Ok(rows.into_iter().next())
    }

    /// `get_job_owner_org`: the existing job's owner
    /// org via the FK embed, falling back to the bare `org_id` record when
    /// RLS hides the org row. Only the enumerated undeployed signals
    /// (missing relationship / missing column) degrade to "can't tell"; any
    /// other error fails the re-upload (labeled strictness divergence (i)
    /// from the oracle's catch-every-APIError).
    pub fn get_job_owner_org(&self, job_id: &str) -> Result<Option<OwnerOrg>, UploadError> {
        let mut url = self
            .config
            .packages
            .url
            .join("rest/v1/job")
            .map_err(|_| HubError::Protocol("service request path"))?;
        let id_filter = format!("eq.{job_id}");
        url.query_pairs_mut().extend_pairs([
            ("select", "org_id,organization(id,name,display_name,kind)"),
            ("id", id_filter.as_str()),
            ("limit", "1"),
        ]);
        let response = self.send_retried(
            crate::source::hub::Plane::Packages,
            &Prepared {
                method: Method::GET,
                headers: Vec::new(),
                url,
                body: Vec::new(),
                max_bytes: METADATA_RESPONSE_BYTES,
                timeout: std::time::Duration::from_secs(30),
                retry_transient_status: true,
            },
            3,
        )?;
        if !(200..=299).contains(&response.status) {
            return match error_code(&response).as_deref() {
                Some(PGRST_UNDEPLOYED_RELATIONSHIP) | Some(PG_UNDEFINED_COLUMN) => Ok(None),
                _ => Err(failure(&response).into()),
            };
        }
        let rows: Vec<Value> = serde_json::from_slice(&response.body)
            .map_err(|_| HubError::Protocol("response JSON"))?;
        let Some(row) = rows.first() else {
            return Ok(None);
        };
        if let Some(org) = row.get("organization").and_then(Value::as_object)
            && let Some(id) = org.get("id").and_then(Value::as_str)
        {
            return Ok(Some(OwnerOrg {
                id: id.to_owned(),
                name: org.get("name").and_then(Value::as_str).map(str::to_owned),
                display_name: org
                    .get("display_name")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
                kind: org.get("kind").and_then(Value::as_str).map(str::to_owned),
            }));
        }
        // The FK embed was RLS-hidden but the raw id came back — the oracle's
        // minimal-record fallback.
        if let Some(id) = row.get("org_id").and_then(Value::as_str) {
            return Ok(Some(OwnerOrg {
                id: id.to_owned(),
                name: None,
                display_name: None,
                kind: None,
            }));
        }
        Ok(None)
    }

    /// The full-record trial list for the resume sweep's comparison probe,
    /// paginated at the pinned page size and ordered by `trial_name`
    /// (`list_trials_for_job`, `_SUPABASE_PAGE_SIZE`) — but selecting the
    /// complete insert column set plus the publish
    /// fields, per the full-record comparison rule.
    pub fn list_trial_records(&self, job_id: &str) -> Result<Vec<HarborTrialRecord>, UploadError> {
        let mut records = Vec::new();
        let mut start = 0_usize;
        loop {
            let page: Vec<HarborTrialRecord> = serde_json::from_value(self.json(
                crate::source::hub::Plane::Packages,
                crate::source::hub::Call::get(
                    "rest/v1/trial".into(),
                    vec![
                        ("select".into(), TRIAL_RECORD_SELECT.into()),
                        ("job_id".into(), format!("eq.{job_id}")),
                        ("order".into(), "trial_name".into()),
                        ("offset".into(), start.to_string()),
                        ("limit".into(), PAGE_SIZE.to_string()),
                    ],
                ),
                true,
            )?)
            .map_err(|_| HubError::Protocol("trial record shape"))?;
            let count = page.len();
            records.extend(page);
            if count < PAGE_SIZE {
                return Ok(records);
            }
            start = start
                .checked_add(PAGE_SIZE)
                .ok_or(HubError::Protocol("pagination offset overflow"))?;
        }
    }

    /// Reads one `agent` row by id: the identity comparison's dimension
    /// resolution (read-only, probed ahead of every write). Absent or
    /// RLS-hidden is deliberately indistinguishable (`get_job`).
    pub fn get_agent_record(&self, agent_id: &str) -> Result<Option<AgentRecord>, UploadError> {
        let rows: Vec<AgentRecord> = serde_json::from_value(self.json(
            crate::source::hub::Plane::Packages,
            crate::source::hub::Call::get(
                "rest/v1/agent".into(),
                vec![
                    ("select".into(), "id,name,version".into()),
                    ("id".into(), format!("eq.{agent_id}")),
                    ("limit".into(), "1".into()),
                ],
            ),
            true,
        )?)
        .map_err(|_| HubError::Protocol("agent record shape"))?;
        Ok(rows.into_iter().next())
    }

    /// Reads one `model` row by id (the identity comparison's dimension
    /// resolution).
    pub fn get_model_record(&self, model_id: &str) -> Result<Option<ModelRecord>, UploadError> {
        let rows: Vec<ModelRecord> = serde_json::from_value(self.json(
            crate::source::hub::Plane::Packages,
            crate::source::hub::Call::get(
                "rest/v1/model".into(),
                vec![
                    ("select".into(), "id,name,provider".into()),
                    ("id".into(), format!("eq.{model_id}")),
                    ("limit".into(), "1".into()),
                ],
            ),
            true,
        )?)
        .map_err(|_| HubError::Protocol("model record shape"))?;
        Ok(rows.into_iter().next())
    }

    /// The `trial_model` rows for one trial, for the changed-content
    /// comparison (the full column set).
    pub fn list_trial_model_records(
        &self,
        trial_id: &str,
    ) -> Result<Vec<HarborTrialModelRecord>, UploadError> {
        let records: Vec<HarborTrialModelRecord> = serde_json::from_value(self.json(
            crate::source::hub::Plane::Packages,
            crate::source::hub::Call::get(
                "rest/v1/trial_model".into(),
                vec![
                    ("select".into(), TRIAL_MODEL_SELECT.into()),
                    ("trial_id".into(), format!("eq.{trial_id}")),
                ],
            ),
            true,
        )?)
        .map_err(|_| HubError::Protocol("trial_model record shape"))?;
        Ok(records)
    }

    /// `list_my_orgs`, keeping the enumerated
    /// PGRST202 undeployed signal distinguishable from real failures.
    fn list_my_orgs(&self) -> Result<OrgsOutcome, UploadError> {
        let url = self
            .config
            .packages
            .url
            .join("rest/v1/rpc/list_my_orgs")
            .map_err(|_| HubError::Protocol("service request path"))?;
        let response = self.send_retried(
            crate::source::hub::Plane::Packages,
            &Prepared {
                method: Method::POST,
                headers: Vec::new(),
                url,
                body: b"{}".to_vec(),
                max_bytes: METADATA_RESPONSE_BYTES,
                timeout: std::time::Duration::from_secs(30),
                retry_transient_status: true,
            },
            3,
        )?;
        if !(200..=299).contains(&response.status) {
            if error_code(&response).as_deref() == Some(PGRST_UNDEPLOYED_FUNCTION) {
                return Ok(OrgsOutcome::Undeployed);
            }
            return Err(failure(&response).into());
        }
        let value: Value = serde_json::from_slice(&response.body)
            .map_err(|_| HubError::Protocol("response JSON"))?;
        // The oracle tolerates a non-list payload as "no orgs".
        let Some(entries) = value.as_array() else {
            return Ok(OrgsOutcome::Orgs(Vec::new()));
        };
        let mut orgs = Vec::new();
        for entry in entries {
            if entry.is_object() {
                orgs.push(
                    serde_json::from_value(entry.clone())
                        .map_err(|_| HubError::Protocol("org record shape"))?,
                );
            }
        }
        Ok(OrgsOutcome::Orgs(orgs))
    }

    /// `resolve_owner_org`: map a requested org
    /// name/display_name (case-insensitive) to the member org, default to the
    /// caller's `personal` org, and return `None` only when the Hub predates
    /// org ownership *and* no org was explicitly requested (the PGRST202
    /// legacy path — an explicit `--org` there is a refusal, never a silent
    /// drop).
    pub fn resolve_owner_org(
        &self,
        requested: Option<&str>,
    ) -> Result<Option<OrgRecord>, UploadError> {
        let orgs = match self.list_my_orgs()? {
            OrgsOutcome::Undeployed => {
                if let Some(requested) = requested {
                    return Err(UploadError::OwnerOrg(format!(
                        "Organization ownership isn't available on this Harbor server yet, \
                         so --org '{requested}' can't be honored."
                    )));
                }
                return Ok(None);
            }
            OrgsOutcome::Orgs(orgs) => orgs,
        };
        if let Some(requested) = requested {
            let wanted = requested.trim().to_lowercase();
            for org in &orgs {
                let matches = [
                    org.name.as_deref().unwrap_or_default().to_lowercase(),
                    org.display_name
                        .as_deref()
                        .unwrap_or_default()
                        .to_lowercase(),
                ];
                if !wanted.is_empty() && matches.contains(&wanted) {
                    return Ok(Some(org.clone()));
                }
            }
            let mut available: Vec<&str> =
                orgs.iter().filter_map(|org| org.name.as_deref()).collect();
            available.sort_unstable();
            let mut message = format!("You are not a member of organization '{requested}'.");
            if !available.is_empty() {
                message.push_str(&format!(" Your organizations: {}.", available.join(", ")));
            }
            return Err(UploadError::OwnerOrg(message));
        }
        for org in &orgs {
            if org.kind.as_deref() == Some("personal") {
                return Ok(Some(org.clone()));
            }
        }
        Err(UploadError::OwnerOrg(format!(
            "Claim your Harbor username first: {}/onboarding/username",
            self.config.website_url
        )))
    }
}
