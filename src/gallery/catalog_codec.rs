//! Streaming, pre-allocation bounded `serde` codec for [`GalleryCatalog`], [`GalleryFixture`],
//! and [`GalleryVariantSpec`] (`CS-37`).
//!
//! Enforces every per-field, per-fixture, and catalog-total limit incrementally during
//! deserialization via [`DeserializeSeed`] BEFORE copying strings or growing collections,
//! eliminating any post-hoc `RawGalleryCatalog` allocation.

use std::{cell::RefCell, collections::BTreeMap, fmt, io};

use serde::{
    Deserialize, Deserializer, Serialize, Serializer,
    de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor},
    ser::SerializeStruct,
};
use serde_json::Value as JsonValue;

use crate::{
    error::DevToolsError,
    gallery::{
        catalog::{
            FixtureUsage, GalleryCatalog, GalleryCatalogLimits, GalleryFixture, GallerySurface,
            GalleryVariantSpec,
        },
        catalog_json::{
            BoundedJsonValueSeed, BoundedOptionalJsonSeed, BoundedStringSeed, BoundedVariantSeed,
            BoundedVariantsSeed, CatalogDeserBudget, FixtureDeserBudget, JsonValueState,
            RejectBudgetSeed, RejectTrailingTupleSeed, budget_exceeded,
        },
        catalog_reader::BoundedJsonRead,
    },
};

type FixtureKey = (GallerySurface, String);
type FixtureMap = BTreeMap<FixtureKey, GalleryFixture>;
type UsageMap = BTreeMap<FixtureKey, FixtureUsage>;
type DeserializedFixtures = (FixtureMap, UsageMap);

enum FixtureField {
    Id,
    Surface,
    Label,
    StreamingArgs,
    Args,
    SuccessOutput,
    ErrorOutput,
    Variants,
}

const FIXTURE_FIELDS: &[&str] = &[
    "id",
    "surface",
    "label",
    "streaming_args",
    "args",
    "success_output",
    "error_output",
    "variants",
];

impl<'de> Deserialize<'de> for FixtureField {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct FixtureFieldVisitor;

        impl Visitor<'_> for FixtureFieldVisitor {
            type Value = FixtureField;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a GalleryFixture field name")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                match v {
                    "id" => Ok(FixtureField::Id),
                    "surface" => Ok(FixtureField::Surface),
                    "label" => Ok(FixtureField::Label),
                    "streaming_args" => Ok(FixtureField::StreamingArgs),
                    "args" => Ok(FixtureField::Args),
                    "success_output" => Ok(FixtureField::SuccessOutput),
                    "error_output" => Ok(FixtureField::ErrorOutput),
                    "variants" => Ok(FixtureField::Variants),
                    other => Err(E::unknown_field(other, FIXTURE_FIELDS)),
                }
            }
        }

        deserializer.deserialize_identifier(FixtureFieldVisitor)
    }
}

struct BoundedFixtureSeed<'budget, 'err> {
    catalog: &'budget mut CatalogDeserBudget<'err>,
}

impl<'de> DeserializeSeed<'de> for BoundedFixtureSeed<'_, '_> {
    type Value = (GalleryFixture, FixtureUsage);

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_struct("GalleryFixture", FIXTURE_FIELDS, self)
    }
}

impl<'de> Visitor<'de> for BoundedFixtureSeed<'_, '_> {
    type Value = (GalleryFixture, FixtureUsage);

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("struct GalleryFixture")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let limits = self.catalog.limits;
        let mut budget = FixtureDeserBudget {
            catalog: self.catalog,
            fixture_bytes: 0,
            fixture_variants: 0,
            fixture_lines: 0,
        };

        let mut id: Option<String> = None;
        let mut surface: Option<GallerySurface> = None;
        let mut label: Option<String> = None;
        let mut streaming_args: Option<Option<JsonValue>> = None;
        let mut args: Option<JsonValue> = None;
        let mut success_output: Option<String> = None;
        let mut error_output: Option<String> = None;
        let mut variants: Option<Vec<GalleryVariantSpec>> = None;

        while let Some(field) = map.next_key::<FixtureField>()? {
            match field {
                FixtureField::Id => {
                    if id.is_some() {
                        return Err(de::Error::duplicate_field("id"));
                    }
                    id = Some(map.next_value_seed(BoundedStringSeed {
                        budget: &mut budget,
                        resource: "gallery_fixture_id_bytes",
                        max_bytes: limits.max_id_bytes,
                        validate_fixture_id: true,
                    })?);
                }
                FixtureField::Surface => {
                    if surface.is_some() {
                        return Err(de::Error::duplicate_field("surface"));
                    }
                    surface = Some(map.next_value::<GallerySurface>()?);
                }
                FixtureField::Label => {
                    if label.is_some() {
                        return Err(de::Error::duplicate_field("label"));
                    }
                    label = Some(map.next_value_seed(BoundedStringSeed {
                        budget: &mut budget,
                        resource: "gallery_fixture_label_bytes",
                        max_bytes: limits.max_label_bytes,
                        validate_fixture_id: false,
                    })?);
                }
                FixtureField::StreamingArgs => {
                    if streaming_args.is_some() {
                        return Err(de::Error::duplicate_field("streaming_args"));
                    }
                    streaming_args = Some(map.next_value_seed(BoundedOptionalJsonSeed {
                        budget: &mut budget,
                    })?);
                }
                FixtureField::Args => {
                    if args.is_some() {
                        return Err(de::Error::duplicate_field("args"));
                    }
                    let mut json_state = JsonValueState {
                        budget: &mut budget,
                        args_bytes: 0,
                        max_args_bytes: limits.max_args_bytes,
                        max_args_depth: limits.max_args_depth,
                    };
                    args = Some(map.next_value_seed(BoundedJsonValueSeed {
                        state: &mut json_state,
                        depth: 0,
                        prefix_bytes: 0,
                    })?);
                }
                FixtureField::SuccessOutput => {
                    if success_output.is_some() {
                        return Err(de::Error::duplicate_field("success_output"));
                    }
                    success_output = Some(map.next_value_seed(BoundedStringSeed {
                        budget: &mut budget,
                        resource: "gallery_fixture_output_bytes",
                        max_bytes: limits.max_output_bytes,
                        validate_fixture_id: false,
                    })?);
                }
                FixtureField::ErrorOutput => {
                    if error_output.is_some() {
                        return Err(de::Error::duplicate_field("error_output"));
                    }
                    error_output = Some(map.next_value_seed(BoundedStringSeed {
                        budget: &mut budget,
                        resource: "gallery_fixture_output_bytes",
                        max_bytes: limits.max_output_bytes,
                        validate_fixture_id: false,
                    })?);
                }
                FixtureField::Variants => {
                    if variants.is_some() {
                        return Err(de::Error::duplicate_field("variants"));
                    }
                    variants = Some(map.next_value_seed(BoundedVariantsSeed {
                        budget: &mut budget,
                    })?);
                }
            }
        }

        let id = id.ok_or_else(|| de::Error::missing_field("id"))?;
        let surface = surface.ok_or_else(|| de::Error::missing_field("surface"))?;
        let label = label.ok_or_else(|| de::Error::missing_field("label"))?;
        let resolved_args = if let Some(val) = args {
            val
        } else {
            let _charged =
                budget.charge_bytes("gallery_fixture_args_bytes", 0, limits.max_args_bytes, 4)?;
            JsonValue::Null
        };

        let fixture = GalleryFixture {
            id,
            surface,
            label,
            streaming_args: streaming_args.flatten(),
            args: resolved_args,
            success_output: success_output.unwrap_or_default(),
            error_output: error_output.unwrap_or_default(),
            variants: variants.unwrap_or_default(),
        };
        Ok((fixture, budget.usage()))
    }
}

struct BoundedRawIdSeed<'budget, 'err> {
    catalog: &'budget mut CatalogDeserBudget<'err>,
}

impl<'de> DeserializeSeed<'de> for BoundedRawIdSeed<'_, '_> {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_str(self)
    }
}

impl Visitor<'_> for BoundedRawIdSeed<'_, '_> {
    type Value = String;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a bounded fixture id string")
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.check(v)?;
        Ok(v.to_owned())
    }

    fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        self.check(&v)?;
        Ok(v)
    }
}

impl BoundedRawIdSeed<'_, '_> {
    fn check<E: de::Error>(self, text: &str) -> Result<(), E> {
        if text.trim().is_empty() {
            return Err(self.catalog.record_err(DevToolsError::InvalidConfig {
                field: "fixture.id",
                reason: "fixture id must not be empty".to_owned(),
            }));
        }
        if text.bytes().any(|byte| byte == 0) {
            return Err(self.catalog.record_err(DevToolsError::InvalidConfig {
                field: "fixture.id",
                reason: "fixture id must not contain NUL bytes".to_owned(),
            }));
        }
        if text.len() > self.catalog.limits.max_id_bytes {
            return Err(self.catalog.record_err(budget_exceeded(
                "gallery_fixture_id_bytes",
                text.len(),
                self.catalog.limits.max_id_bytes,
            )));
        }
        Ok(())
    }
}

struct BoundedFixtureKeySeed<'budget, 'err> {
    catalog: &'budget mut CatalogDeserBudget<'err>,
}

impl<'de> DeserializeSeed<'de> for BoundedFixtureKeySeed<'_, '_> {
    type Value = FixtureKey;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_tuple(2, self)
    }
}

impl<'de> Visitor<'de> for BoundedFixtureKeySeed<'_, '_> {
    type Value = FixtureKey;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a `(GallerySurface, id)` tuple key")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let label = "a `(GallerySurface, id)` tuple key";
        let surface = seq
            .next_element::<GallerySurface>()?
            .ok_or_else(|| de::Error::invalid_length(0, &label))?;
        let id = seq
            .next_element_seed(BoundedRawIdSeed {
                catalog: self.catalog,
            })?
            .ok_or_else(|| de::Error::invalid_length(1, &label))?;
        let _done = seq.next_element_seed(RejectTrailingTupleSeed {
            expected_len: 2,
            expecting_label: label,
        })?;
        Ok((surface, id))
    }
}

struct BoundedFixturesCollectionSeed<'budget, 'err> {
    budget: &'budget mut CatalogDeserBudget<'err>,
}

impl<'de> DeserializeSeed<'de> for BoundedFixturesCollectionSeed<'_, '_> {
    type Value = DeserializedFixtures;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for BoundedFixturesCollectionSeed<'_, '_> {
    type Value = DeserializedFixtures;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a bounded sequence or map of GalleryFixture entries")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let max_fixtures = self.budget.limits.max_fixtures;
        let mut fixtures = BTreeMap::new();
        let mut usage_by_key = BTreeMap::new();

        loop {
            if fixtures.len() >= max_fixtures {
                let observed = fixtures.len().saturating_add(1);
                let _done = seq.next_element_seed(RejectBudgetSeed {
                    catalog: self.budget,
                    resource: "gallery_fixtures",
                    observed,
                    max: max_fixtures,
                })?;
                break;
            }
            let Some((fixture, usage)) = seq.next_element_seed(BoundedFixtureSeed {
                catalog: self.budget,
            })?
            else {
                break;
            };
            let key = (fixture.surface, fixture.id.clone());
            if fixtures.contains_key(&key) {
                return Err(self.budget.record_err(DevToolsError::InvalidConfig {
                    field: "fixtures",
                    reason: format!(
                        "duplicate fixture `{}` on surface `{}`",
                        fixture.id,
                        fixture.surface.as_str()
                    ),
                }));
            }
            fixtures.insert(key.clone(), fixture);
            usage_by_key.insert(key, usage);
        }

        Ok((fixtures, usage_by_key))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let max_fixtures = self.budget.limits.max_fixtures;
        let mut fixtures = BTreeMap::new();
        let mut usage_by_key = BTreeMap::new();

        loop {
            if fixtures.len() >= max_fixtures {
                let observed = fixtures.len().saturating_add(1);
                let _done = map.next_key_seed(RejectBudgetSeed {
                    catalog: self.budget,
                    resource: "gallery_fixtures",
                    observed,
                    max: max_fixtures,
                })?;
                break;
            }
            let Some(key) = map.next_key_seed(BoundedFixtureKeySeed {
                catalog: self.budget,
            })?
            else {
                break;
            };
            if fixtures.contains_key(&key) {
                return Err(self.budget.record_err(DevToolsError::InvalidConfig {
                    field: "fixtures",
                    reason: format!(
                        "duplicate fixture `{}` on surface `{}`",
                        key.1,
                        key.0.as_str()
                    ),
                }));
            }
            let (fixture, usage) = map.next_value_seed(BoundedFixtureSeed {
                catalog: self.budget,
            })?;
            if fixture.surface != key.0 || fixture.id != key.1 {
                return Err(self.budget.record_err(DevToolsError::InvalidConfig {
                    field: "fixtures",
                    reason: "catalog map key does not match fixture surface and id".to_owned(),
                }));
            }
            fixtures.insert(key.clone(), fixture);
            usage_by_key.insert(key, usage);
        }

        Ok((fixtures, usage_by_key))
    }
}

enum CatalogField {
    Fixtures,
}

impl<'de> Deserialize<'de> for CatalogField {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct CatalogFieldVisitor;

        impl Visitor<'_> for CatalogFieldVisitor {
            type Value = CatalogField;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("`fixtures`")
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                match v {
                    "fixtures" => Ok(CatalogField::Fixtures),
                    other => Err(E::unknown_field(other, &["fixtures"])),
                }
            }
        }

        deserializer.deserialize_identifier(CatalogFieldVisitor)
    }
}

struct GalleryCatalogSeed<'err> {
    limits: GalleryCatalogLimits,
    captured_error: &'err mut Option<DevToolsError>,
}

impl<'de> DeserializeSeed<'de> for GalleryCatalogSeed<'_> {
    type Value = GalleryCatalog;

    fn deserialize<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        if let Err(err) = self.limits.validate() {
            let message = err.to_string();
            if self.captured_error.is_none() {
                *self.captured_error = Some(err);
            }
            return Err(de::Error::custom(message));
        }
        deserializer.deserialize_struct("GalleryCatalog", &["fixtures"], self)
    }
}

impl<'de> Visitor<'de> for GalleryCatalogSeed<'_> {
    type Value = GalleryCatalog;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("struct GalleryCatalog")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let label = "struct GalleryCatalog";
        let mut budget = CatalogDeserBudget {
            limits: self.limits,
            catalog_bytes: 0,
            catalog_variants: 0,
            catalog_lines: 0,
            captured_error: self.captured_error,
        };
        let (fixtures, usage_by_key) = seq
            .next_element_seed(BoundedFixturesCollectionSeed {
                budget: &mut budget,
            })?
            .ok_or_else(|| de::Error::invalid_length(0, &label))?;
        let _done = seq.next_element_seed(RejectTrailingTupleSeed {
            expected_len: 1,
            expecting_label: label,
        })?;
        Ok(GalleryCatalog::from_validated_parts(
            fixtures,
            usage_by_key,
            budget.limits,
            budget.catalog_bytes,
            budget.catalog_variants,
            budget.catalog_lines,
        ))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut budget = CatalogDeserBudget {
            limits: self.limits,
            catalog_bytes: 0,
            catalog_variants: 0,
            catalog_lines: 0,
            captured_error: self.captured_error,
        };
        let mut parsed: Option<DeserializedFixtures> = None;

        while let Some(field) = map.next_key::<CatalogField>()? {
            match field {
                CatalogField::Fixtures => {
                    if parsed.is_some() {
                        return Err(de::Error::duplicate_field("fixtures"));
                    }
                    parsed = Some(map.next_value_seed(BoundedFixturesCollectionSeed {
                        budget: &mut budget,
                    })?);
                }
            }
        }

        let (fixtures, usage_by_key) =
            parsed.ok_or_else(|| de::Error::missing_field("fixtures"))?;
        Ok(GalleryCatalog::from_validated_parts(
            fixtures,
            usage_by_key,
            budget.limits,
            budget.catalog_bytes,
            budget.catalog_variants,
            budget.catalog_lines,
        ))
    }
}

struct FixtureValuesSeq<'cat>(&'cat FixtureMap);

impl Serialize for FixtureValuesSeq<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.collect_seq(self.0.values())
    }
}

impl Serialize for GalleryCatalog {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut state = serializer.serialize_struct("GalleryCatalog", 1)?;
        state.serialize_field("fixtures", &FixtureValuesSeq(self.fixtures_map()))?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for GalleryCatalog {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        Self::deserialize_with_limits(deserializer, GalleryCatalogLimits::default())
    }
}

impl<'de> Deserialize<'de> for GalleryFixture {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut captured_error = None;
        let mut budget = CatalogDeserBudget {
            limits: GalleryCatalogLimits::default(),
            catalog_bytes: 0,
            catalog_variants: 0,
            catalog_lines: 0,
            captured_error: &mut captured_error,
        };
        let (fixture, _usage) = BoundedFixtureSeed {
            catalog: &mut budget,
        }
        .deserialize(deserializer)?;
        Ok(fixture)
    }
}

impl<'de> Deserialize<'de> for GalleryVariantSpec {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut captured_error = None;
        let mut catalog_budget = CatalogDeserBudget {
            limits: GalleryCatalogLimits::default(),
            catalog_bytes: 0,
            catalog_variants: 0,
            catalog_lines: 0,
            captured_error: &mut captured_error,
        };
        let mut fixture_budget = FixtureDeserBudget {
            catalog: &mut catalog_budget,
            fixture_bytes: 0,
            fixture_variants: 0,
            fixture_lines: 0,
        };
        BoundedVariantSeed {
            budget: &mut fixture_budget,
        }
        .deserialize(deserializer)
    }
}

impl GalleryCatalog {
    /// Stream-deserialize a [`GalleryCatalog`] from any `serde::Deserializer`, enforcing
    /// `limits` incrementally before copying strings or allocating unbounded collections (`CS-37`).
    pub fn deserialize_with_limits<'de, D>(
        deserializer: D,
        limits: GalleryCatalogLimits,
    ) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut captured_error = None;
        GalleryCatalogSeed {
            limits,
            captured_error: &mut captured_error,
        }
        .deserialize(deserializer)
    }

    /// Stream-deserialize a [`GalleryCatalog`] from any [`io::Read`] JSON stream, enforcing
    /// lexical token/depth/stream ceilings BEFORE `serde_json` allocates scratch buffers and
    /// enforcing validated [`GalleryCatalogLimits`] incrementally during deserialization (`CS-37`).
    pub fn from_json_reader_with_limits<R: io::Read>(
        reader: R,
        limits: GalleryCatalogLimits,
    ) -> Result<Self, DevToolsError> {
        limits.validate()?;
        let reader_error = RefCell::new(None);
        let bounded_reader = BoundedJsonRead::new(reader, limits, &reader_error);
        let mut captured_error = None;
        let mut deserializer = serde_json::Deserializer::from_reader(bounded_reader);
        let result = GalleryCatalogSeed {
            limits,
            captured_error: &mut captured_error,
        }
        .deserialize(&mut deserializer);
        match result {
            Ok(catalog) => {
                if let Err(source) = deserializer.end() {
                    return Err(reader_error.into_inner().unwrap_or(DevToolsError::Json {
                        context: "gallery.catalog_json",
                        source,
                    }));
                }
                Ok(catalog)
            }
            Err(source) => Err(captured_error
                .or_else(|| reader_error.into_inner())
                .unwrap_or(DevToolsError::Json {
                    context: "gallery.catalog_json",
                    source,
                })),
        }
    }

    /// Stream-deserialize a [`GalleryCatalog`] from JSON text, enforcing lexical scratch bounds
    /// and validated `limits` before allocation and preserving typed [`DevToolsError`] failures
    /// (`CS-37`).
    pub fn from_json_str_with_limits(
        json: &str,
        limits: GalleryCatalogLimits,
    ) -> Result<Self, DevToolsError> {
        Self::from_json_slice_with_limits(json.as_bytes(), limits)
    }

    /// Stream-deserialize a [`GalleryCatalog`] from JSON bytes, enforcing lexical scratch bounds
    /// and validated `limits` before allocation and preserving typed [`DevToolsError`] failures
    /// (`CS-37`).
    pub fn from_json_slice_with_limits(
        bytes: &[u8],
        limits: GalleryCatalogLimits,
    ) -> Result<Self, DevToolsError> {
        Self::from_json_reader_with_limits(bytes, limits)
    }
}
