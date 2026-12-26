//! License and third-party notice formatter (`oms --license`).

use oms_contracts::ContentDigest;
use serde::{Deserialize, Serialize};

/// Embedded MIT license text of `oms-dev-tools`.
const CRATE_LICENSE_TEXT: &str = include_str!("../../LICENSE");

/// One embedded third-party or component license notice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LicenseNotice {
    pub component: String,
    pub license_spdx: String,
    pub text: String,
}

/// Deterministic license and third-party notice report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LicenseReport {
    title: String,
    primary_license: String,
    notices: Vec<LicenseNotice>,
}

impl Default for LicenseReport {
    fn default() -> Self {
        Self::default_oms()
    }
}

impl LicenseReport {
    /// Construct the standard OMS license report containing the MIT license and core notices.
    pub fn default_oms() -> Self {
        Self {
            title: "OMS License and Third-Party Notices".to_owned(),
            primary_license: CRATE_LICENSE_TEXT.trim_end().to_owned(),
            notices: vec![LicenseNotice {
                component: "oms-dev-tools".to_owned(),
                license_spdx: "MIT".to_owned(),
                text: "Pure-Rust developer tools, benchmarks, diagnostics, and gallery snapshots."
                    .to_owned(),
            }],
        }
    }

    /// Construct a custom license report with an explicit title and primary license body.
    pub fn new(title: impl Into<String>, primary_license: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            primary_license: primary_license.into().trim_end().to_owned(),
            notices: Vec::new(),
        }
    }

    /// Append a component third-party notice.
    pub fn add_notice(&mut self, notice: LicenseNotice) {
        self.notices.push(notice);
    }

    /// Borrow all registered third-party notices.
    pub fn notices(&self) -> &[LicenseNotice] {
        &self.notices
    }

    /// Render the complete license report text deterministically.
    pub fn render_text(&self) -> String {
        let mut sections = vec![self.primary_license.trim_end().to_owned()];
        for notice in &self.notices {
            let block = format!(
                "Component: {} ({})\n{}",
                notice.component.trim(),
                notice.license_spdx.trim(),
                notice.text.trim_end()
            );
            sections.push(block);
        }
        format!("{}\n\n{}\n", self.title.trim(), sections.join("\n\n"))
    }

    /// Cryptographic SHA-256 digest of the rendered license report text.
    pub fn content_digest(&self) -> ContentDigest {
        ContentDigest::sha256_of(self.render_text().as_bytes())
    }
}
