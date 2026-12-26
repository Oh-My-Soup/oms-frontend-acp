//! Fail-closed ACP structured form elicitation (`elicitation/create`, `R16`, `R19`, `CS-34`,
//! `CS-37`).
//!
//! Security invariants:
//! - Structured form elicitation NEVER carries capability approval decisions (`R16`: approvals
//!   travel exclusively over [`crate::bridge::AcpPermissionGate`] / `session/request_permission`).
//! - Secret / masked / credential inputs are FORBIDDEN over ACP form elicitation (`R19`).
//! - Clients that did not advertise `clientCapabilities.elicitation.form` fail closed without
//!   ever sending a request (`Cancelled`).
//! - Unknown actions, malformed payloads, timeouts, or transport failures fail closed (`Cancelled`).

use std::collections::BTreeMap;

use async_trait::async_trait;
use oms_contracts::{HostUiRequest, HostUiResponse};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::AcpBridgeError;

/// Hard maximum fields allowed in a single structured form elicitation (`CS-37`).
pub const MAX_ELICITATION_PROPERTIES: usize = 64;

/// Hard maximum length of an elicitation prompt message (`CS-37`).
pub const MAX_ELICITATION_MESSAGE_BYTES: usize = 16 * 1024;

/// Single field schema inside an ACP form elicitation request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpElicitationProperty {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    #[serde(default, rename = "enum", skip_serializing_if = "Option::is_none")]
    pub enum_values: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub minimum: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub maximum: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_length: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_length: Option<usize>,
}

impl AcpElicitationProperty {
    /// Construct a plain string input field.
    pub fn string_field(title: impl Into<String>, description: Option<String>) -> Self {
        Self {
            kind: "string".to_owned(),
            title: Some(title.into()),
            description,
            enum_values: None,
            default: None,
            minimum: None,
            maximum: None,
            min_length: None,
            max_length: None,
        }
    }

    /// Construct a single-choice enum select field.
    pub fn select_field(title: impl Into<String>, options: Vec<String>) -> Self {
        Self {
            kind: "string".to_owned(),
            title: Some(title.into()),
            description: None,
            enum_values: Some(options),
            default: None,
            minimum: None,
            maximum: None,
            min_length: None,
            max_length: None,
        }
    }

    /// Construct a boolean toggle / confirmation field.
    pub fn boolean_field(title: impl Into<String>, default: Option<bool>) -> Self {
        Self {
            kind: "boolean".to_owned(),
            title: Some(title.into()),
            description: None,
            enum_values: None,
            default: default.map(Value::Bool),
            minimum: None,
            maximum: None,
            min_length: None,
            max_length: None,
        }
    }
}

/// Root object schema sent in `elicitation/create.requestedSchema`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpElicitationSchema {
    #[serde(rename = "type")]
    pub kind: String,
    pub properties: BTreeMap<String, AcpElicitationProperty>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub required: Vec<String>,
}

impl AcpElicitationSchema {
    /// Create a validated object schema for a structured form elicitation.
    pub fn object(
        properties: BTreeMap<String, AcpElicitationProperty>,
        required: Vec<String>,
    ) -> Result<Self, AcpBridgeError> {
        let schema = Self {
            kind: "object".to_owned(),
            properties,
            required,
        };
        schema.validate()?;
        Ok(schema)
    }

    /// Validate root schema invariants fail-closed (`kind == "object"`, property count bounds,
    /// and required-field membership in `properties`).
    pub fn validate(&self) -> Result<(), AcpBridgeError> {
        if self.kind != "object" {
            return Err(AcpBridgeError::Transport(format!(
                "elicitation schema type must be `object`, got `{}`",
                self.kind
            )));
        }
        if self.properties.is_empty() || self.properties.len() > MAX_ELICITATION_PROPERTIES {
            return Err(AcpBridgeError::Transport(format!(
                "elicitation schema must declare 1..={MAX_ELICITATION_PROPERTIES} properties"
            )));
        }
        for key in &self.required {
            if !self.properties.contains_key(key) {
                return Err(AcpBridgeError::Transport(format!(
                    "elicitation required field `{key}` is not present in schema properties"
                )));
            }
        }
        Ok(())
    }
}

/// Outbound ACP form-mode elicitation request (`elicitation/create`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AcpElicitationRequest {
    pub mode: String,
    pub session_id: String,
    pub message: String,
    pub requested_schema: AcpElicitationSchema,
    /// Explicitly marks whether the caller asked for a secret/password field (ALWAYS rejected!).
    #[serde(skip)]
    pub contains_secret_field: bool,
}

impl AcpElicitationRequest {
    /// Construct a validated non-secret ACP form elicitation request.
    pub fn form(
        session_id: impl Into<String>,
        message: impl Into<String>,
        requested_schema: AcpElicitationSchema,
    ) -> Result<Self, AcpBridgeError> {
        let message = message.into();
        if message.is_empty() || message.len() > MAX_ELICITATION_MESSAGE_BYTES {
            return Err(AcpBridgeError::Transport(format!(
                "elicitation message length must be 1..={MAX_ELICITATION_MESSAGE_BYTES} bytes"
            )));
        }
        requested_schema.validate()?;
        Ok(Self {
            mode: "form".to_owned(),
            session_id: session_id.into(),
            message,
            requested_schema,
            contains_secret_field: false,
        })
    }

    /// Mark this request as requesting a secret field (causes [`AcpFormElicitor`] to fail closed
    /// with [`AcpBridgeError::DisallowedBridgeCapability`] per `R19`).
    pub const fn mark_secret(mut self) -> Self {
        self.contains_secret_field = true;
        self
    }

    /// Validate form request invariants fail-closed before transmission (`R19`, `CS-34`).
    pub fn validate(&self) -> Result<(), AcpBridgeError> {
        if self.contains_secret_field {
            return Err(AcpBridgeError::DisallowedBridgeCapability(
                "secret_elicitation",
            ));
        }
        if self.mode != "form" {
            return Err(AcpBridgeError::DisallowedBridgeCapability(
                "non_form_elicitation",
            ));
        }
        if self.message.is_empty() || self.message.len() > MAX_ELICITATION_MESSAGE_BYTES {
            return Err(AcpBridgeError::Transport(
                "elicitation message exceeds bounds".to_owned(),
            ));
        }
        self.requested_schema.validate()?;
        Ok(())
    }
}

/// Fail-closed parsed result of an ACP `elicitation/create` response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AcpElicitationOutcome {
    Accepted(BTreeMap<String, Value>),
    Declined,
    Cancelled,
}

/// Parse a raw JSON `elicitation/create` response fail-closed against `schema`.
///
/// Only `"action": "accept"` with an object `"content"` containing all `required` fields and
/// allowed schema keys produces [`AcpElicitationOutcome::Accepted`]; any unknown/malformed field
/// or missing required value fails closed as [`AcpElicitationOutcome::Cancelled`].
pub fn parse_elicitation_response(
    raw: &Value,
    schema: &AcpElicitationSchema,
) -> AcpElicitationOutcome {
    if schema.validate().is_err() {
        return AcpElicitationOutcome::Cancelled;
    }
    let Some(action) = raw.get("action").and_then(Value::as_str) else {
        return AcpElicitationOutcome::Cancelled;
    };
    match action {
        "decline" => AcpElicitationOutcome::Declined,
        "accept" => {
            let Some(content_obj) = raw.get("content").and_then(Value::as_object) else {
                return AcpElicitationOutcome::Cancelled;
            };
            let mut filtered = BTreeMap::new();
            for (key, val) in content_obj {
                let Some(prop) = schema.properties.get(key) else {
                    return AcpElicitationOutcome::Cancelled;
                };
                if value_matches_property(val, prop) {
                    filtered.insert(key.clone(), val.clone());
                } else {
                    return AcpElicitationOutcome::Cancelled;
                }
            }
            for req_key in &schema.required {
                if !filtered.contains_key(req_key) {
                    return AcpElicitationOutcome::Cancelled;
                }
            }
            AcpElicitationOutcome::Accepted(filtered)
        }
        // Explicit `"cancel"` and any unrecognized action fail closed as `Cancelled`.
        _ => AcpElicitationOutcome::Cancelled,
    }
}

fn value_matches_property(value: &Value, prop: &AcpElicitationProperty) -> bool {
    match prop.kind.as_str() {
        "string" => {
            let Some(text) = value.as_str() else {
                return false;
            };
            if let Some(allowed) = &prop.enum_values {
                if !allowed.iter().any(|choice| choice == text) {
                    return false;
                }
            }
            if let Some(min_len) = prop.min_length {
                if text.len() < min_len {
                    return false;
                }
            }
            if let Some(max_len) = prop.max_length {
                if text.len() > max_len {
                    return false;
                }
            }
            true
        }
        "boolean" => value.is_boolean(),
        "number" => value.as_f64().is_some_and(|num| {
            num.is_finite()
                && prop.minimum.is_none_or(|min| num >= min)
                && prop.maximum.is_none_or(|max| num <= max)
        }),
        "array" => value
            .as_array()
            .is_some_and(|items| items.iter().all(Value::is_string)),
        _ => false,
    }
}

/// Convert a non-security-sensitive [`oms_contracts::HostUiRequest`] into an ACP form-mode
/// [`AcpElicitationRequest`].
pub fn host_ui_request_to_elicitation(
    session_id: &str,
    request: &HostUiRequest,
) -> Result<AcpElicitationRequest, AcpBridgeError> {
    match request {
        HostUiRequest::SelectOption {
            prompt, options, ..
        } => {
            let mut props = BTreeMap::new();
            props.insert(
                "value".to_owned(),
                AcpElicitationProperty::select_field(prompt.clone(), options.clone()),
            );
            let schema = AcpElicitationSchema::object(props, vec!["value".to_owned()])?;
            AcpElicitationRequest::form(session_id, prompt.clone(), schema)
        }
        HostUiRequest::PromptInput {
            prompt,
            placeholder,
            ..
        } => {
            let mut props = BTreeMap::new();
            props.insert(
                "value".to_owned(),
                AcpElicitationProperty::string_field(prompt.clone(), placeholder.clone()),
            );
            let schema = AcpElicitationSchema::object(props, vec!["value".to_owned()])?;
            AcpElicitationRequest::form(session_id, prompt.clone(), schema)
        }
        HostUiRequest::Notify { title, body, .. } => {
            let mut props = BTreeMap::new();
            props.insert(
                "acknowledged".to_owned(),
                AcpElicitationProperty::boolean_field(title.clone(), Some(true)),
            );
            let schema = AcpElicitationSchema::object(props, vec!["acknowledged".to_owned()])?;
            let message = if body.is_empty() {
                title.clone()
            } else {
                format!("{title}\n\n{body}")
            };
            AcpElicitationRequest::form(session_id, message, schema)
        }
    }
}

/// Convert a parsed [`AcpElicitationOutcome`] back into an [`oms_contracts::HostUiResponse`].
pub fn elicitation_to_host_ui_response(
    request: &HostUiRequest,
    outcome: &AcpElicitationOutcome,
) -> HostUiResponse {
    match request {
        HostUiRequest::SelectOption {
            request_id,
            options,
            ..
        } => {
            if let AcpElicitationOutcome::Accepted(values) = outcome {
                if let Some(selected) = values.get("value").and_then(Value::as_str) {
                    if let Some(index) = options.iter().position(|opt| opt == selected) {
                        return HostUiResponse::OptionSelected {
                            request_id: request_id.clone(),
                            index,
                        };
                    }
                }
            }
            HostUiResponse::Dismissed {
                request_id: request_id.clone(),
            }
        }
        HostUiRequest::PromptInput { request_id, .. } => {
            if let AcpElicitationOutcome::Accepted(values) = outcome {
                if let Some(val) = values.get("value").and_then(Value::as_str) {
                    return HostUiResponse::InputProvided {
                        request_id: request_id.clone(),
                        value: val.to_owned(),
                    };
                }
            }
            HostUiResponse::Dismissed {
                request_id: request_id.clone(),
            }
        }
        HostUiRequest::Notify { request_id, .. } => {
            if let AcpElicitationOutcome::Accepted(values) = outcome {
                if values.get("acknowledged").and_then(Value::as_bool) == Some(true) {
                    return HostUiResponse::Acknowledged {
                        request_id: request_id.clone(),
                    };
                }
            }
            HostUiResponse::Dismissed {
                request_id: request_id.clone(),
            }
        }
    }
}

/// Build the exact wire JSON payload for `elicitation/create`.
pub fn elicitation_wire_params(req: &AcpElicitationRequest) -> Value {
    json!({
        "mode": req.mode,
        "sessionId": req.session_id,
        "message": req.message,
        "requestedSchema": req.requested_schema,
    })
}

/// Async port for presenting structured ACP form elicitations to an IDE client.
#[async_trait]
pub trait AcpFormElicitor: Send + Sync {
    async fn elicit_form(
        &self,
        req: AcpElicitationRequest,
    ) -> Result<AcpElicitationOutcome, AcpBridgeError>;
}
