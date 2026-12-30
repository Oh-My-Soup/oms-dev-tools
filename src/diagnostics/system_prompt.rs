//! System prompt and tool prompt exporter (`oms render-system`).
//!
//! Every emitted byte from [`SystemPromptDump::render_text`] and
//! [`SystemPromptDump::render_bytes`] passes through [`DiagnosticRedactor`]
//! (`oms-redaction-kernel`, `CS-55`) so API keys, bearer tokens, and private paths
//! never leak into rendered dumps.

use serde::{Deserialize, Serialize};

use crate::{diagnostics::redaction::DiagnosticRedactor, error::DevToolsError};

/// Category of a system prompt block so callers can toggle project/skills/rules sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SystemPromptSectionKind {
    Base,
    Project,
    Skills,
    Rules,
}

/// One structured block in the assembled system prompt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemPromptSection {
    pub kind: SystemPromptSectionKind,
    pub label: String,
    pub content: String,
}

/// One active tool's wire-level prompt representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolPromptEntry {
    pub name: String,
    pub description: String,
    pub parameters_schema: serde_json::Value,
    #[serde(default)]
    pub examples: Vec<String>,
}

/// Whether tool descriptions are included or pruned when dumping tool prompts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolDescriptionMode {
    #[default]
    Include,
    Prune,
}

/// Filtering options mirroring `oms render-system` flags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SystemPromptDumpOptions {
    pub include_project: bool,
    pub include_skills: bool,
    pub include_rules: bool,
    /// When `Some(names)`: render active tool prompts instead of the system prompt.
    /// An empty slice renders all active tools; a non-empty slice filters strictly and fails
    /// closed on unknown tool names.
    pub tool_prompts: Option<Vec<String>>,
    /// Control whether tool descriptions are included or pruned when exporting tool prompts.
    pub tool_descriptions: ToolDescriptionMode,
}

impl Default for SystemPromptDumpOptions {
    fn default() -> Self {
        Self {
            include_project: true,
            include_skills: true,
            include_rules: true,
            tool_prompts: None,
            tool_descriptions: ToolDescriptionMode::Include,
        }
    }
}

/// Offline-renderable snapshot of a session's system prompt blocks and active tool roster.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SystemPromptDump {
    sections: Vec<SystemPromptSection>,
    tools: Vec<ToolPromptEntry>,
}

impl SystemPromptDump {
    /// Construct a dump from ordered system prompt sections and active tool entries.
    pub const fn new(sections: Vec<SystemPromptSection>, tools: Vec<ToolPromptEntry>) -> Self {
        Self { sections, tools }
    }

    /// Append a system prompt section.
    pub fn push_section(&mut self, section: SystemPromptSection) {
        self.sections.push(section);
    }

    /// Append an active tool entry.
    pub fn push_tool(&mut self, tool: ToolPromptEntry) {
        self.tools.push(tool);
    }

    /// Active tool names in roster order.
    pub fn tool_names(&self) -> Vec<&str> {
        self.tools.iter().map(|tool| tool.name.as_str()).collect()
    }

    /// Render the requested prompt blocks to UTF-8 text after passing EVERY emitted byte
    /// through [`DiagnosticRedactor`] (`oms-redaction-kernel`, `CS-55`).
    pub fn render_text(
        &self,
        options: &SystemPromptDumpOptions,
        redactor: &DiagnosticRedactor,
    ) -> Result<String, DevToolsError> {
        let raw_blocks = match &options.tool_prompts {
            Some(requested) => self.render_tool_blocks(
                requested,
                options.tool_descriptions == ToolDescriptionMode::Prune,
            )?,
            None => self.render_system_blocks(options),
        };
        let mut joined = raw_blocks.join("\n\n");
        if !joined.is_empty() {
            joined.push('\n');
        }
        redactor.redact_text(&joined)
    }

    /// Render the requested prompt blocks to raw UTF-8 bytes after passing EVERY byte
    /// through [`DiagnosticRedactor`] (`oms-redaction-kernel`, `CS-55`).
    pub fn render_bytes(
        &self,
        options: &SystemPromptDumpOptions,
        redactor: &DiagnosticRedactor,
    ) -> Result<Vec<u8>, DevToolsError> {
        let text = self.render_text(options, redactor)?;
        redactor.redact_bytes(text.as_bytes())
    }

    fn render_system_blocks(&self, options: &SystemPromptDumpOptions) -> Vec<String> {
        self.sections
            .iter()
            .filter(|section| match section.kind {
                SystemPromptSectionKind::Base => true,
                SystemPromptSectionKind::Project => options.include_project,
                SystemPromptSectionKind::Skills => options.include_skills,
                SystemPromptSectionKind::Rules => options.include_rules,
            })
            .filter(|section| !section.content.trim().is_empty())
            .map(|section| section.content.trim_end().to_owned())
            .collect()
    }

    fn render_tool_blocks(
        &self,
        requested: &[String],
        prune_descriptions: bool,
    ) -> Result<Vec<String>, DevToolsError> {
        for name in requested {
            if !self.tools.iter().any(|tool| tool.name == *name) {
                return Err(DevToolsError::UnknownIdentifier {
                    kind: "tool",
                    name: name.clone(),
                });
            }
        }
        let mut blocks = Vec::new();
        for tool in &self.tools {
            if !requested.is_empty() && !requested.iter().any(|name| name == &tool.name) {
                continue;
            }
            let mut parts = vec![format!("# Tool: {}", tool.name)];
            if !prune_descriptions && !tool.description.trim().is_empty() {
                parts.push(tool.description.trim().to_owned());
            }
            let schema_text =
                serde_json::to_string_pretty(&tool.parameters_schema).map_err(|source| {
                    DevToolsError::Json {
                        context: "system_prompt_dump.tool_schema",
                        source,
                    }
                })?;
            parts.push(schema_text);
            for example in &tool.examples {
                if !example.trim().is_empty() {
                    parts.push(example.trim().to_owned());
                }
            }
            blocks.push(parts.join("\n\n"));
        }
        Ok(blocks)
    }
}
