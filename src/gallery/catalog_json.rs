//! Streaming pre-allocation budget trackers and bounded string / JSON value / variant
//! `DeserializeSeed` helpers for [`crate::gallery::GalleryCatalog`] (`CS-37`).

use std::{fmt, io};

use serde::{
    Deserialize, Deserializer, Serialize,
    de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor},
};
use serde_json::{Map as JsonMap, Number as JsonNumber, Value as JsonValue};

use crate::{
    error::DevToolsError,
    gallery::catalog::{FixtureUsage, GalleryCatalogLimits, GalleryVariantSpec},
    num::usize_to_u64_sat,
};

pub(crate) fn budget_exceeded(
    resource: &'static str,
    observed: usize,
    max: usize,
) -> DevToolsError {
    DevToolsError::BudgetExceeded {
        resource,
        observed: usize_to_u64_sat(observed),
        max: usize_to_u64_sat(max),
    }
}

pub(crate) struct CatalogDeserBudget<'err> {
    pub(crate) limits: GalleryCatalogLimits,
    pub(crate) catalog_bytes: usize,
    pub(crate) catalog_variants: usize,
    pub(crate) catalog_lines: usize,
    pub(crate) captured_error: &'err mut Option<DevToolsError>,
}

impl CatalogDeserBudget<'_> {
    pub(crate) fn record_err<E: de::Error>(&mut self, err: DevToolsError) -> E {
        let message = err.to_string();
        if self.captured_error.is_none() {
            *self.captured_error = Some(err);
        }
        E::custom(message)
    }
}

pub(crate) struct FixtureDeserBudget<'budget, 'err> {
    pub(crate) catalog: &'budget mut CatalogDeserBudget<'err>,
    pub(crate) fixture_bytes: usize,
    pub(crate) fixture_variants: usize,
    pub(crate) fixture_lines: usize,
}

impl FixtureDeserBudget<'_, '_> {
    pub(crate) fn charge_bytes<E: de::Error>(
        &mut self,
        field_resource: &'static str,
        field_used: usize,
        field_max: usize,
        delta: usize,
    ) -> Result<usize, E> {
        let next_field = field_used.saturating_add(delta);
        if next_field > field_max {
            return Err(self.catalog.record_err(budget_exceeded(
                field_resource,
                next_field,
                field_max,
            )));
        }
        let next_fixture = self.fixture_bytes.saturating_add(delta);
        if next_fixture > self.catalog.limits.max_fixture_bytes {
            return Err(self.catalog.record_err(budget_exceeded(
                "gallery_fixture_bytes",
                next_fixture,
                self.catalog.limits.max_fixture_bytes,
            )));
        }
        let next_catalog = self.catalog.catalog_bytes.saturating_add(delta);
        if next_catalog > self.catalog.limits.max_catalog_bytes {
            return Err(self.catalog.record_err(budget_exceeded(
                "gallery_catalog_bytes",
                next_catalog,
                self.catalog.limits.max_catalog_bytes,
            )));
        }
        self.fixture_bytes = next_fixture;
        self.catalog.catalog_bytes = next_catalog;
        Ok(next_field)
    }

    pub(crate) fn charge_variant<E: de::Error>(&mut self) -> Result<(), E> {
        let next_fixture = self.fixture_variants.saturating_add(1);
        if next_fixture > self.catalog.limits.max_variants_per_fixture {
            return Err(self.catalog.record_err(budget_exceeded(
                "gallery_fixture_variants",
                next_fixture,
                self.catalog.limits.max_variants_per_fixture,
            )));
        }
        let next_catalog = self.catalog.catalog_variants.saturating_add(1);
        if next_catalog > self.catalog.limits.max_catalog_variants {
            return Err(self.catalog.record_err(budget_exceeded(
                "gallery_catalog_variants",
                next_catalog,
                self.catalog.limits.max_catalog_variants,
            )));
        }
        self.fixture_variants = next_fixture;
        self.catalog.catalog_variants = next_catalog;
        Ok(())
    }

    pub(crate) fn charge_line<E: de::Error>(&mut self, variant_lines: usize) -> Result<usize, E> {
        let next_variant = variant_lines.saturating_add(1);
        if next_variant > self.catalog.limits.max_lines_per_variant {
            return Err(self.catalog.record_err(budget_exceeded(
                "gallery_variant_lines",
                next_variant,
                self.catalog.limits.max_lines_per_variant,
            )));
        }
        let next_catalog = self.catalog.catalog_lines.saturating_add(1);
        if next_catalog > self.catalog.limits.max_catalog_lines {
            return Err(self.catalog.record_err(budget_exceeded(
                "gallery_catalog_lines",
                next_catalog,
                self.catalog.limits.max_catalog_lines,
            )));
        }
        self.fixture_lines = self.fixture_lines.saturating_add(1);
        self.catalog.catalog_lines = next_catalog;
        Ok(next_variant)
    }

    pub(crate) const fn usage(&self) -> FixtureUsage {
        FixtureUsage {
            bytes: self.fixture_bytes,
            variants: self.fixture_variants,
            lines: self.fixture_lines,
        }
    }
}

/// Rejects an additional sequence or map element BEFORE invoking any `Deserializer` method.
pub(crate) struct RejectBudgetSeed<'budget, 'err> {
    pub(crate) catalog: &'budget mut CatalogDeserBudget<'err>,
    pub(crate) resource: &'static str,
    pub(crate) observed: usize,
    pub(crate) max: usize,
}

impl<'de> DeserializeSeed<'de> for RejectBudgetSeed<'_, '_> {
    type Value = ();

    fn deserialize<D>(self, _deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        Err(self
            .catalog
            .record_err(budget_exceeded(self.resource, self.observed, self.max)))
    }
}

/// Rejects an unexpected trailing tuple element BEFORE reading or allocating it.
pub(crate) struct RejectTrailingTupleSeed {
    pub(crate) expected_len: usize,
    pub(crate) expecting_label: &'static str,
}

impl<'de> DeserializeSeed<'de> for RejectTrailingTupleSeed {
    type Value = ();

    fn deserialize<D>(self, _deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        Err(de::Error::invalid_length(
            self.expected_len.saturating_add(1),
            &self.expecting_label,
        ))
    }
}

pub(crate) struct BoundedStringSeed<'state, 'budget, 'err> {
    pub(crate) budget: &'state mut FixtureDeserBudget<'budget, 'err>,
    pub(crate) resource: &'static str,
    pub(crate) max_bytes: usize,
    pub(crate) validate_fixture_id: bool,
}

impl<'de> DeserializeSeed<'de> for BoundedStringSeed<'_, '_, '_> {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_str(self)
    }
}

impl Visitor<'_> for BoundedStringSeed<'_, '_, '_> {
    type Value = String;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a bounded UTF-8 string")
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.validate_and_charge(v)?;
        Ok(v.to_owned())
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.validate_and_charge(&v)?;
        Ok(v)
    }
}

impl BoundedStringSeed<'_, '_, '_> {
    fn validate_and_charge<E: de::Error>(self, text: &str) -> Result<(), E> {
        if self.validate_fixture_id {
            if text.trim().is_empty() {
                return Err(self
                    .budget
                    .catalog
                    .record_err(DevToolsError::InvalidConfig {
                        field: "fixture.id",
                        reason: "fixture id must not be empty".to_owned(),
                    }));
            }
            if text.bytes().any(|byte| byte == 0) {
                return Err(self
                    .budget
                    .catalog
                    .record_err(DevToolsError::InvalidConfig {
                        field: "fixture.id",
                        reason: "fixture id must not contain NUL bytes".to_owned(),
                    }));
            }
        }
        let _charged = self
            .budget
            .charge_bytes(self.resource, 0, self.max_bytes, text.len())?;
        Ok(())
    }
}

/// Exact compact JSON serialized byte length of a string (including enclosing quotes and escapes),
/// early-returning as soon as the lower bound exceeds `stop_above`.
fn json_escaped_str_len(text: &str, stop_above: usize) -> usize {
    let min_len = text.len().saturating_add(2);
    if min_len > stop_above {
        return min_len;
    }
    let mut len = 2usize;
    for byte in text.bytes() {
        let add = match byte {
            b'"' | b'\\' | 0x08 | 0x0c | b'\n' | b'\r' | b'\t' => 2,
            0x00..=0x1f => 6,
            _ => 1,
        };
        len = len.saturating_add(add);
        if len > stop_above {
            return len;
        }
    }
    len
}

struct ScalarByteCounter {
    written: usize,
}

impl io::Write for ScalarByteCounter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.written = self.written.saturating_add(buf.len());
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn measure_json_scalar<T: Serialize>(value: &T) -> usize {
    let mut counter = ScalarByteCounter { written: 0 };
    if serde_json::to_writer(&mut counter, value).is_ok() {
        counter.written
    } else {
        usize::MAX
    }
}

pub(crate) struct JsonValueState<'state, 'budget, 'err> {
    pub(crate) budget: &'state mut FixtureDeserBudget<'budget, 'err>,
    pub(crate) args_bytes: usize,
    pub(crate) max_args_bytes: usize,
    pub(crate) max_args_depth: usize,
}

impl JsonValueState<'_, '_, '_> {
    const fn remaining_args_budget(&self) -> usize {
        self.max_args_bytes.saturating_sub(self.args_bytes)
    }

    fn charge<E: de::Error>(&mut self, delta: usize) -> Result<(), E> {
        self.args_bytes = self.budget.charge_bytes(
            "gallery_fixture_args_bytes",
            self.args_bytes,
            self.max_args_bytes,
            delta,
        )?;
        Ok(())
    }

    fn check_depth<E: de::Error>(&mut self, depth: usize) -> Result<(), E> {
        if depth > self.max_args_depth {
            return Err(self.budget.catalog.record_err(budget_exceeded(
                "gallery_fixture_args_depth",
                depth,
                self.max_args_depth,
            )));
        }
        Ok(())
    }
}

pub(crate) struct BoundedJsonValueSeed<'json, 'state, 'budget, 'err> {
    pub(crate) state: &'json mut JsonValueState<'state, 'budget, 'err>,
    pub(crate) depth: usize,
    pub(crate) prefix_bytes: usize,
}

impl<'de> DeserializeSeed<'de> for BoundedJsonValueSeed<'_, '_, '_, '_> {
    type Value = JsonValue;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        self.state.check_depth(self.depth)?;
        if self.prefix_bytes > 0 {
            self.state.charge(self.prefix_bytes)?;
        }
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for BoundedJsonValueSeed<'_, '_, '_, '_> {
    type Value = JsonValue;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a bounded JSON value")
    }

    fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.charge(if v { 4 } else { 5 })?;
        Ok(JsonValue::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.charge(measure_json_scalar(&v))?;
        Ok(JsonValue::Number(v.into()))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.charge(measure_json_scalar(&v))?;
        Ok(JsonValue::Number(v.into()))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        let Some(number) = JsonNumber::from_f64(v) else {
            return Err(self
                .state
                .budget
                .catalog
                .record_err(DevToolsError::InvalidConfig {
                    field: "fixture.args",
                    reason: "JSON number must be finite".to_owned(),
                }));
        };
        self.state.charge(measure_json_scalar(&number))?;
        Ok(JsonValue::Number(number))
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        let cost = json_escaped_str_len(v, self.state.remaining_args_budget());
        self.state.charge(cost)?;
        Ok(JsonValue::String(v.to_owned()))
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        let cost = json_escaped_str_len(&v, self.state.remaining_args_budget());
        self.state.charge(cost)?;
        Ok(JsonValue::String(v))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.charge(4)?;
        Ok(JsonValue::Null)
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.state.charge(4)?;
        Ok(JsonValue::Null)
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        self.state.charge(2)?;
        let mut items = Vec::new();
        let next_depth = self.depth.saturating_add(1);
        while let Some(item) = seq.next_element_seed(BoundedJsonValueSeed {
            state: self.state,
            depth: next_depth,
            prefix_bytes: usize::from(!items.is_empty()),
        })? {
            items.push(item);
        }
        Ok(JsonValue::Array(items))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        self.state.charge(2)?;
        let mut entries = JsonMap::new();
        let next_depth = self.depth.saturating_add(1);
        let mut seen_count = 0usize;
        while let Some(key) = map.next_key_seed(BoundedJsonKeySeed {
            state: self.state,
            depth: next_depth,
            prefix_bytes: usize::from(seen_count > 0),
        })? {
            if entries.contains_key(&key) {
                return Err(self
                    .state
                    .budget
                    .catalog
                    .record_err(DevToolsError::InvalidConfig {
                        field: "fixture.args",
                        reason: format!("duplicate JSON object key `{key}`"),
                    }));
            }
            let val = map.next_value_seed(BoundedJsonValueSeed {
                state: self.state,
                depth: next_depth,
                prefix_bytes: 0,
            })?;
            entries.insert(key, val);
            seen_count = seen_count.saturating_add(1);
        }
        Ok(JsonValue::Object(entries))
    }
}

struct BoundedJsonKeySeed<'json, 'state, 'budget, 'err> {
    state: &'json mut JsonValueState<'state, 'budget, 'err>,
    depth: usize,
    prefix_bytes: usize,
}

impl<'de> DeserializeSeed<'de> for BoundedJsonKeySeed<'_, '_, '_, '_> {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        self.state.check_depth(self.depth)?;
        if self.prefix_bytes > 0 {
            self.state.charge(self.prefix_bytes)?;
        }
        deserializer.deserialize_str(self)
    }
}

impl Visitor<'_> for BoundedJsonKeySeed<'_, '_, '_, '_> {
    type Value = String;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a bounded JSON object key")
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        let cost = json_escaped_str_len(v, self.state.remaining_args_budget()).saturating_add(1);
        self.state.charge(cost)?;
        Ok(v.to_owned())
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        let cost = json_escaped_str_len(&v, self.state.remaining_args_budget()).saturating_add(1);
        self.state.charge(cost)?;
        Ok(v)
    }
}

pub(crate) struct BoundedOptionalJsonSeed<'state, 'budget, 'err> {
    pub(crate) budget: &'state mut FixtureDeserBudget<'budget, 'err>,
}

impl<'de> DeserializeSeed<'de> for BoundedOptionalJsonSeed<'_, '_, '_> {
    type Value = Option<JsonValue>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_option(self)
    }
}

impl<'de> Visitor<'de> for BoundedOptionalJsonSeed<'_, '_, '_> {
    type Value = Option<JsonValue>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("an optional bounded JSON value")
    }

    fn visit_none<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(None)
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(None)
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        let max_args_bytes = self.budget.catalog.limits.max_args_bytes;
        let max_args_depth = self.budget.catalog.limits.max_args_depth;
        let mut json_state = JsonValueState {
            budget: self.budget,
            args_bytes: 0,
            max_args_bytes,
            max_args_depth,
        };
        let value = BoundedJsonValueSeed {
            state: &mut json_state,
            depth: 0,
            prefix_bytes: 0,
        }
        .deserialize(deserializer)?;
        Ok(Some(value))
    }
}

struct BoundedLinesSeed<'state, 'budget, 'err> {
    budget: &'state mut FixtureDeserBudget<'budget, 'err>,
}

impl<'de> DeserializeSeed<'de> for BoundedLinesSeed<'_, '_, '_> {
    type Value = Vec<String>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for BoundedLinesSeed<'_, '_, '_> {
    type Value = Vec<String>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a bounded list of variant lines")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut lines = Vec::new();
        let max_lines = self.budget.catalog.limits.max_lines_per_variant;
        let max_catalog_lines = self.budget.catalog.limits.max_catalog_lines;
        let max_line_bytes = self.budget.catalog.limits.max_line_bytes;

        loop {
            if lines.len() >= max_lines {
                let observed = lines.len().saturating_add(1);
                let _done = seq.next_element_seed(RejectBudgetSeed {
                    catalog: self.budget.catalog,
                    resource: "gallery_variant_lines",
                    observed,
                    max: max_lines,
                })?;
                break;
            }
            if self.budget.catalog.catalog_lines >= max_catalog_lines {
                let observed = self.budget.catalog.catalog_lines.saturating_add(1);
                let _done = seq.next_element_seed(RejectBudgetSeed {
                    catalog: self.budget.catalog,
                    resource: "gallery_catalog_lines",
                    observed,
                    max: max_catalog_lines,
                })?;
                break;
            }
            let Some(line) = seq.next_element_seed(BoundedStringSeed {
                budget: self.budget,
                resource: "gallery_line_bytes",
                max_bytes: max_line_bytes,
                validate_fixture_id: false,
            })?
            else {
                break;
            };
            let _count = self.budget.charge_line(lines.len())?;
            lines.push(line);
        }
        Ok(lines)
    }
}

enum VariantField {
    Label,
    BodyLines,
    ExpandedLines,
}

impl<'de> Deserialize<'de> for VariantField {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct VariantFieldVisitor;

        impl Visitor<'_> for VariantFieldVisitor {
            type Value = VariantField;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("`label`, `body_lines`, or `expanded_lines`")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                match v {
                    "label" => Ok(VariantField::Label),
                    "body_lines" => Ok(VariantField::BodyLines),
                    "expanded_lines" => Ok(VariantField::ExpandedLines),
                    other => Err(E::unknown_field(
                        other,
                        &["label", "body_lines", "expanded_lines"],
                    )),
                }
            }
        }

        deserializer.deserialize_identifier(VariantFieldVisitor)
    }
}

pub(crate) struct BoundedVariantSeed<'state, 'budget, 'err> {
    pub(crate) budget: &'state mut FixtureDeserBudget<'budget, 'err>,
}

impl<'de> DeserializeSeed<'de> for BoundedVariantSeed<'_, '_, '_> {
    type Value = GalleryVariantSpec;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_struct(
            "GalleryVariantSpec",
            &["label", "body_lines", "expanded_lines"],
            self,
        )
    }
}

impl<'de> Visitor<'de> for BoundedVariantSeed<'_, '_, '_> {
    type Value = GalleryVariantSpec;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("struct GalleryVariantSpec")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let max_label_bytes = self.budget.catalog.limits.max_label_bytes;
        let mut label: Option<String> = None;
        let mut body_lines: Option<Vec<String>> = None;
        let mut expanded_lines: Option<Vec<String>> = None;

        while let Some(field) = map.next_key::<VariantField>()? {
            match field {
                VariantField::Label => {
                    if label.is_some() {
                        return Err(de::Error::duplicate_field("label"));
                    }
                    label = Some(map.next_value_seed(BoundedStringSeed {
                        budget: self.budget,
                        resource: "gallery_variant_label_bytes",
                        max_bytes: max_label_bytes,
                        validate_fixture_id: false,
                    })?);
                }
                VariantField::BodyLines => {
                    if body_lines.is_some() {
                        return Err(de::Error::duplicate_field("body_lines"));
                    }
                    body_lines = Some(map.next_value_seed(BoundedLinesSeed {
                        budget: self.budget,
                    })?);
                }
                VariantField::ExpandedLines => {
                    if expanded_lines.is_some() {
                        return Err(de::Error::duplicate_field("expanded_lines"));
                    }
                    expanded_lines = Some(map.next_value_seed(BoundedLinesSeed {
                        budget: self.budget,
                    })?);
                }
            }
        }

        let label = label.ok_or_else(|| de::Error::missing_field("label"))?;
        let body_lines = body_lines.ok_or_else(|| de::Error::missing_field("body_lines"))?;
        Ok(GalleryVariantSpec {
            label,
            body_lines,
            expanded_lines: expanded_lines.unwrap_or_default(),
        })
    }
}

pub(crate) struct BoundedVariantsSeed<'state, 'budget, 'err> {
    pub(crate) budget: &'state mut FixtureDeserBudget<'budget, 'err>,
}

impl<'de> DeserializeSeed<'de> for BoundedVariantsSeed<'_, '_, '_> {
    type Value = Vec<GalleryVariantSpec>;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for BoundedVariantsSeed<'_, '_, '_> {
    type Value = Vec<GalleryVariantSpec>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a bounded list of GalleryVariantSpec")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut variants = Vec::new();
        let max_per_fixture = self.budget.catalog.limits.max_variants_per_fixture;
        let max_catalog = self.budget.catalog.limits.max_catalog_variants;

        loop {
            if self.budget.fixture_variants >= max_per_fixture {
                let observed = self.budget.fixture_variants.saturating_add(1);
                let _done = seq.next_element_seed(RejectBudgetSeed {
                    catalog: self.budget.catalog,
                    resource: "gallery_fixture_variants",
                    observed,
                    max: max_per_fixture,
                })?;
                break;
            }
            if self.budget.catalog.catalog_variants >= max_catalog {
                let observed = self.budget.catalog.catalog_variants.saturating_add(1);
                let _done = seq.next_element_seed(RejectBudgetSeed {
                    catalog: self.budget.catalog,
                    resource: "gallery_catalog_variants",
                    observed,
                    max: max_catalog,
                })?;
                break;
            }
            let Some(variant) = seq.next_element_seed(BoundedVariantSeed {
                budget: self.budget,
            })?
            else {
                break;
            };
            self.budget.charge_variant()?;
            variants.push(variant);
        }
        Ok(variants)
    }
}
