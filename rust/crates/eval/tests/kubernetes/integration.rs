// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native Kubernetes integration proofs and their custody controls.

#[path = "integration/native_agent_protocol.rs"]
mod native_agent_protocol;

#[cfg(feature = "test-util")]
use crate::execution::task_runtime::{TaskAdmissionRequest, TaskMechanism};
#[cfg(feature = "test-util")]
use crate::model::wire::image::HelperImageIdentity;
#[cfg(feature = "test-util")]
use crate::model::wire::image::ImagePlatform;
#[cfg(feature = "test-util")]
use crate::model::wire::image::REGISTRY_IMAGE_SCHEMA;
#[cfg(feature = "test-util")]
use crate::model::wire::image::RegistryImageIdentity;
#[cfg(feature = "test-util")]
use crate::model::wire::task::runtime::TaskRole;
#[cfg(feature = "test-util")]
use crate::model::wire::task::runtime::TaskRuntimeError;
#[cfg(feature = "test-util")]
use aiperf_eval::kubernetes::{
    KubernetesPreparedImage, KubernetesTaskMechanism, integration_support::HELPER_CONTAINER,
};
#[cfg(feature = "test-util")]
use aiperf_workloads::agent::api::environment::{EnvLabel, ResolvedEnvironmentSpec};
#[cfg(feature = "test-util")]
use bytes::Bytes;
#[cfg(feature = "test-util")]
use http::{Request, Response};
#[cfg(feature = "test-util")]
use http_body_util::{BodyExt, Full};
#[cfg(feature = "test-util")]
use k8s_openapi::api::core::v1::{
    ContainerState, ContainerStateRunning, ContainerStateTerminated, ContainerStatus, Pod,
    PodCondition, PodStatus,
};
#[cfg(feature = "test-util")]
use kube::{Client, client::Body};
#[cfg(feature = "test-util")]
use serde_json::{Value, json};
#[cfg(feature = "test-util")]
use std::{
    collections::{BTreeMap, VecDeque},
    convert::Infallible,
    sync::{Arc, Mutex},
};
#[cfg(feature = "test-util")]
use tower::service_fn;

#[cfg(feature = "test-util")]
#[path = "support/lifecycle_fixture.rs"]
mod lifecycle_fixture;
#[cfg(feature = "test-util")]
use lifecycle_fixture::*;
#[cfg(feature = "test-util")]
#[path = "integration/dind_recreate.rs"]
mod dind_recreate;
