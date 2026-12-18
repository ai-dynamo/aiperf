{{/*
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/}}

{{/*
Expand the name of the chart.
*/}}
{{- define "aiperf-operator.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
*/}}
{{- define "aiperf-operator.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "aiperf-operator.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "aiperf-operator.labels" -}}
helm.sh/chart: {{ include "aiperf-operator.chart" . }}
{{ include "aiperf-operator.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels
*/}}
{{- define "aiperf-operator.selectorLabels" -}}
app.kubernetes.io/name: {{ include "aiperf-operator.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
Operator pod selector labels — adds `app.kubernetes.io/component: operator` so
Service and NetworkPolicy selectors match *only* the
operator pod and not `helm test` hook pods (which linger as Completed between
test runs thanks to `hook-delete-policy: before-hook-creation`, and would
otherwise receive Service traffic despite not listening on health/results ports).
*/}}
{{- define "aiperf-operator.operatorSelectorLabels" -}}
{{ include "aiperf-operator.selectorLabels" . }}
app.kubernetes.io/component: operator
{{- end }}

{{/*
Create the name of the service account to use.

With serviceAccount.create=false the chart binds no RBAC of its own, so an
empty serviceAccount.name used to fall back to the namespace `default`
ServiceAccount — an identity holding none of the operator's ClusterRole. That
installs cleanly and then fails as a runtime 403 storm, so `required` turns it
into an install-time error instead.
*/}}
{{- define "aiperf-operator.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "aiperf-operator.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- required "serviceAccount.name is required when serviceAccount.create=false. Set it to a pre-provisioned ServiceAccount that is bound to the operator's ClusterRole; the namespace `default` ServiceAccount has no operator permissions and the operator would 403 on every reconcile." .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{/*
Default container image for AIPerfJob benchmark pods. Falls back to
"<image.repository>:<image.tag|Chart.AppVersion>" when defaults.image is unset
so users who override image.tag automatically get matching benchmark images.
*/}}
{{- define "aiperf-operator.defaultJobImage" -}}
{{- if .Values.defaults.image }}
{{- .Values.defaults.image }}
{{- else }}
{{- printf "%s:%s" .Values.image.repository (.Values.image.tag | default .Chart.AppVersion) }}
{{- end }}
{{- end }}

{{/*
Service account name for `helm test` hook pods. A dedicated SA (separate
from the operator SA) keeps the test hook surface minimal: read-only get on
the AIPerfJob CRD and get/list pods in the release namespace.
*/}}
{{- define "aiperf-operator.testServiceAccountName" -}}
{{- printf "%s-tests" (include "aiperf-operator.fullname" .) | trunc 63 | trimSuffix "-" -}}
{{- end }}

{{/*
Resolve the admissionWebhook self-signed TLS material exactly once per
render and cache it on $.Values, so templates/admission-webhook.yaml (the
Secret + ValidatingWebhookConfiguration caBundle) and templates/deployment.yaml
(the pod-template checksum annotation) observe the identical bytes.

This must not be computed by calling `include "..." $` from more than one
template: `genCA`/`genSignedCert` mint fresh random key material on every
separate template execution, so two independent calls would produce two
different certificates and a CA bundle that does not match the serving
certificate. Calling this template repeatedly on the same
render is safe and cheap: it is a no-op after the first call, guarded by
`hasKey`.

Behavior:
  * admissionWebhook.certManager.enabled=true: no chart-owned Secret at all
    (cert-manager writes it); cached as {mode: cert-manager}.
  * Otherwise, `lookup` for an existing "<fullname>-admission-webhook-tls"
    Secret in the release namespace. If found with all three keys, its
    bytes are reused verbatim -- an ordinary `helm upgrade` (image bump,
    unrelated value change, ...) must never silently rotate the webhook's
    trust chain out from under already-running pods.
  * Otherwise (first install, or `helm template`/`lint` where `lookup`
    always returns an empty map), generate a fresh self-signed CA + leaf
    cert via Helm's genCA/genSignedCert.
*/}}
{{- define "aiperf-operator.admissionWebhookCert" -}}
{{- if not (hasKey .Values "_admissionWebhookCert") }}
{{- $fullname := include "aiperf-operator.fullname" . }}
{{- $namespace := .Release.Namespace }}
{{- $secretName := printf "%s-admission-webhook-tls" $fullname }}
{{- $result := dict }}
{{- if .Values.admissionWebhook.certManager.enabled }}
{{- $result = dict "mode" "cert-manager" }}
{{- else }}
{{- $existing := lookup "v1" "Secret" $namespace $secretName }}
{{- if and $existing (not (and $existing.data (hasKey $existing.data "tls.crt") (hasKey $existing.data "tls.key") (hasKey $existing.data "ca.crt"))) }}
{{- fail "existing admission TLS Secret is incomplete: repair tls.crt, tls.key and ca.crt or plan an explicit trust rotation before upgrading; refusing to silently generate a new CA" }}
{{- end }}
{{- if and $existing $existing.data (hasKey $existing.data "tls.crt") (hasKey $existing.data "tls.key") (hasKey $existing.data "ca.crt") }}
{{- $result = dict "mode" "reused" "cert" (index $existing.data "tls.crt" | b64dec) "key" (index $existing.data "tls.key" | b64dec) "ca" (index $existing.data "ca.crt" | b64dec) }}
{{- else }}
{{- $svcDnsNames := list $fullname (printf "%s.%s" $fullname $namespace) (printf "%s.%s.svc" $fullname $namespace) (printf "%s.%s.svc.cluster.local" $fullname $namespace) }}
{{- $ca := genCA (printf "%s-admission-webhook-ca" $fullname) 3650 }}
{{- $cert := genSignedCert $fullname nil $svcDnsNames 3650 $ca }}
{{- $result = dict "mode" "generated" "cert" $cert.Cert "key" $cert.Key "ca" $ca.Cert }}
{{- end }}
{{- end }}
{{- $_ := set .Values "_admissionWebhookCert" $result }}
{{- end }}
{{- end }}

{{/*
Name of the eval-observation session signing-key Secret: the operator's own
`evalObservation.sessionSecret` when set (bring-your-own, e.g. managed by
external-secrets), otherwise the chart-managed
"<fullname>-eval-observe-session" rendered by eval-observation-secret.yaml.
*/}}
{{- define "aiperf-operator.evalObserveSessionSecretName" -}}
{{- if .Values.evalObservation.sessionSecret -}}
{{- .Values.evalObservation.sessionSecret -}}
{{- else -}}
{{- printf "%s-eval-observe-session" (include "aiperf-operator.fullname" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end }}

{{/*
Fail the render when a namespace list that feeds namespaced RBAC holds a
namespace PATTERN instead of a literal namespace name.

The operator's `--namespace` values are patterns: a glob (`team-*`, `team-[ab]`),
an exclusion (`!kube-system`) or a comma list is expanded against the live
namespaces, including ones created after install. The chart can only render a
Role and RoleBinding for a name it can read at install time, so a pattern would
render a Role named after the pattern, matching no real namespace, while the
non-empty list also suppresses the cluster-wide Secret create/patch fallback
(clusterrole.yaml). The operator would then reconcile real namespaces where it
cannot mint the bootstrap Secret, and every benchmark there would fail with a
403. Literal names render correctly; an empty `operator.watchNamespaces` selects
the cluster-wide mode, which carries the cluster-wide grant deliberately.
*/}}
{{- define "aiperf-operator.assertLiteralNamespaces" -}}
{{- if .Values.rbac.create }}
{{- $lists := dict "operator.watchNamespaces" .Values.operator.watchNamespaces "benchmarkRbacNamespaces" .Values.benchmarkRbacNamespaces }}
{{- range $field, $values := $lists }}
{{- range $values }}
{{- if regexMatch "[*?\\[!,{\\s]" (toString .) }}
{{- fail (printf "%s entry %q is a namespace pattern, not a literal namespace name: this chart renders the operator's namespaced Secret Role and RoleBinding from literal names and cannot enumerate the namespaces a pattern matches now or later, so the operator would lack Secret create/patch there. List each namespace by name, or leave operator.watchNamespaces empty for the cluster-wide mode (which grants secrets: create, patch cluster-wide)." $field .) }}
{{- end }}
{{- if not (and (le (len .) 63) (regexMatch "^[a-z0-9]([-a-z0-9]*[a-z0-9])?$" .)) }}
{{- fail (printf "%s entries must be literal Kubernetes namespace names (lowercase DNS labels, 1-63 characters)" $field) }}
{{- end }}
{{- end }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Cross-value checks that JSON Schema draft-07 cannot express: pod-local listener
uniqueness, numeric ranges for string-valued environment settings, and references
to rendered resources. Keep the controller API port OUT of this set: controllers
run in separate Pods and intentionally default to the operator's metrics port.
Shape/type checks live in values.schema.json, not a second template schema.
*/}}
{{- define "aiperf-operator.numericValue" -}}
{{- $text := trim .text }}
{{- if or (eq $text "") (regexMatch "^_|_$|__" $text) }}
{{- fail (printf "%s must be a nonempty native numeric string" .field) }}
{{- end }}
{{- $text = replace "_" "" $text }}
{{- if not (regexMatch "^[+-]?([0-9]+(\\.[0-9]*)?|\\.[0-9]+)([eE][+-]?[0-9]+)?$" $text) }}
{{- fail (printf "%s must be a native numeric string" .field) }}
{{- end }}
{{- /* Normalize native spellings to JSON, whose parser reports overflow.
Sprig's float64 alone silently turns a failed conversion (e.g. 1e999) into 0. */}}
{{- $text = trimPrefix "+" $text }}
{{- $text = regexReplaceAll "^(-?)0+([0-9])" $text "${1}${2}" }}
{{- $text = regexReplaceAll "^(-?)\\." $text "${1}0." }}
{{- $text = regexReplaceAll "\\.([eE]|$)" $text ".0${1}" }}
{{- $parsed := first (fromJsonArray (printf "[%s]" $text)) }}
{{- if not (kindIs "float64" $parsed) }}
{{- fail (printf "%s is not representable as a finite numeric string; reduce its magnitude" .field) }}
{{- end }}
{{- $parsed | toJson }}
{{- end }}

{{- define "aiperf-operator.assertValues" -}}
{{- if .Values.renderOnly }}
{{- if and .Values.admissionWebhook.enabled (not .Values.admissionWebhook.certManager.enabled) }}
{{- fail "renderOnly=true requires admissionWebhook.certManager.enabled=true for enabled admission: render-only lookup cannot preserve self-signed TLS across syncs" }}
{{- end }}
{{- if and .Values.evalObservation.enabled (not .Values.evalObservation.sessionSecret) }}
{{- fail "renderOnly=true requires an external evalObservation.sessionSecret when observation is enabled: render-only lookup cannot preserve session keys across syncs" }}
{{- end }}
{{- end }}
{{- if and .Values.storage.enabled (eq .Values.storage.accessMode "ReadOnlyMany") }}
{{- fail "storage.accessMode=ReadOnlyMany cannot support results writes or SQLite WAL updates: choose ReadWriteOnce, ReadWriteMany or ReadWriteOncePod and migrate any existing claim explicitly" }}
{{- end }}
{{- $ports := dict "8080" "operator health (fixed)" }}
{{- $listeners := dict "resultsServer.port" .Values.resultsServer.port }}
{{- if gt (int .Values.operator.metrics.port) 0 }}
{{- $_ := set $listeners "operator.metrics.port" .Values.operator.metrics.port }}
{{- end }}
{{- if .Values.dashboard.enabled }}
{{- $_ := set $listeners "dashboard.port" .Values.dashboard.port }}
{{- end }}
{{- if .Values.admissionWebhook.enabled }}
{{- $_ := set $listeners "admissionWebhook.port" .Values.admissionWebhook.port }}
{{- end }}
{{- range $field, $port := $listeners }}
{{- $key := toString $port }}
{{- if hasKey $ports $key }}
{{- fail (printf "%s collides with %s on port %s: all enabled listeners share the operator Pod network; choose distinct ports" $field (index $ports $key) $key) }}
{{- end }}
{{- $_ := set $ports $key $field }}
{{- end }}

{{- $ranges := dict
  "monitorInterval" (list 0 3600 true)
  "monitorInitialDelay" (list 0 300 false)
  "jobTimeoutSeconds" (list 0 -1 false)
  "podRestartThreshold" (list 0 100 false)
  "resultsTtlDays" (list 0 3650 false)
  "resultsMaxRetries" (list 0 50 false)
  "resultsRetryDelay" (list 0 60 false)
  "endpointCheckTimeout" (list 0 300 true)
  "endpointCheckDnsRetries" (list 1 10 false)
  "endpointCheckDnsRetryDelay" (list 0.5 60 false)
}}
{{- range $field, $bounds := $ranges }}
{{- $text := index $.Values.operator.env $field }}
{{- $unboundedInfinity := and (eq $field "jobTimeoutSeconds") (regexMatch "^[+]?inf(inity)?$" (lower (trim $text))) }}
{{- if not $unboundedInfinity }}
{{- $value := include "aiperf-operator.numericValue" (dict "field" (printf "operator.env.%s" $field) "text" $text) | float64 }}
{{- $min := float64 (index $bounds 0) }}
{{- $max := float64 (index $bounds 1) }}
{{- $exclusive := index $bounds 2 }}
{{- if or (regexMatch "Inf|NaN" (printf "%v" $value)) (lt $value $min) (and $exclusive (eq $value $min)) (and (ge $max 0.0) (gt $value $max)) }}
{{- fail (printf "operator.env.%s is outside the native numeric range (minimum %v, exclusive=%t; maximum %v, -1 means no upper bound); use a finite numeric string" $field $min $exclusive $max) }}
{{- end }}
{{- end }}
{{- end }}
{{- $retryCap := 30.0 }}
{{- $retryCapKnown := true }}
{{- range .Values.operator.extraEnv }}
{{- if eq .name "AIPERF_RESULTS_RETRY_MAX_DELAY_SECONDS" }}
{{- if hasKey . "value" }}
{{- $retryCap = include "aiperf-operator.numericValue" (dict "field" "operator.extraEnv.AIPERF_RESULTS_RETRY_MAX_DELAY_SECONDS" "text" .value) | float64 }}
{{- if or (lt $retryCap 0.0) (gt $retryCap 600.0) }}
{{- fail "operator.extraEnv.AIPERF_RESULTS_RETRY_MAX_DELAY_SECONDS must be in the native range 0..600" }}
{{- end }}
{{- else }}
{{- /* valueFrom is resolved by Kubernetes, not by Helm; runtime validates it. */}}
{{- $retryCapKnown = false }}
{{- end }}
{{- end }}
{{- end }}
{{- $retryDelay := include "aiperf-operator.numericValue" (dict "field" "operator.env.resultsRetryDelay" "text" .Values.operator.env.resultsRetryDelay) | float64 }}
{{- if and $retryCapKnown (gt $retryDelay $retryCap) }}
{{- fail "operator.env.resultsRetryDelay exceeds the native backoff cap (default 30 seconds): lower it or configure a sufficient AIPERF_RESULTS_RETRY_MAX_DELAY_SECONDS via operator.extraEnv" }}
{{- end }}

{{- range $field, $entries := dict "operator.extraEnv" .Values.operator.extraEnv "resultsServer.extraEnv" .Values.resultsServer.extraEnv }}
{{- $names := dict }}
{{- range $entries }}
{{- if hasKey $names .name }}
{{- fail (printf "%s contains duplicate name %s: provide each environment variable once" $field .name) }}
{{- end }}
{{- $_ := set $names .name true }}
{{- end }}
{{- end }}

{{- if and .Values.kueue.createQueues (not (.Capabilities.APIVersions.Has "kueue.x-k8s.io/v1beta1")) }}
{{- fail "kueue.createQueues=true requires the kueue.x-k8s.io/v1beta1 API: install Kueue first (for offline rendering pass --api-versions kueue.x-k8s.io/v1beta1); otherwise no LocalQueue would exist" }}
{{- end }}
{{- if .Values.ingress.enabled }}
{{- range .Values.ingress.hosts }}
{{- range .paths }}
{{- if .portNumber }}
{{- $key := toString .portNumber }}
{{- if or (not (hasKey $ports $key)) (and $.Values.dashboard.enabled (eq (int .portNumber) (int $.Values.dashboard.port))) }}
{{- fail "ingress.hosts[].paths[].portNumber must name an enabled Service port (health, results, metrics or admission); the dashboard is only reachable through the results-server proxy" }}
{{- end }}
{{- end }}
{{- end }}
{{- end }}
{{- end }}
{{- if or (and .Values.admissionWebhook.enabled (eq .Values.storage.mountPath "/etc/aiperf/admission-webhook-tls")) (and .Values.evalObservation.enabled (eq .Values.storage.mountPath "/etc/aiperf/eval-observe")) }}
{{- fail "storage.mountPath collides with an enabled TLS/session-key volume mount; choose a distinct absolute results path" }}
{{- end }}
{{- end }}
