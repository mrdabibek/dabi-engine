//! Localization primitives for `dabi_ui`: validated locale tags, string
//! tables, fallback resolution, placeholder interpolation, a minimal v1
//! plural helper, text-direction helpers, and starter English/Uzbek
//! Latin vocabularies.
//!
//! This module is the data/query layer only: it does not draw text, shape
//! RTL scripts (cosmic-text already shapes them in the retained UI
//! pipeline; see the crate-level docs and RTL shaping test), or wire editor
//! labels. Messages are plain strings; a separate `LocalizedString` enum is
//! intentionally not needed because interpolation is driven purely by
//! `{placeholder}` syntax at lookup time.
//!
//! # Locale tags ([`LocaleId`])
//!
//! [`LocaleId::parse`] accepts ASCII BCP-47-like tags using `-` or `_` as
//! separators, trims outer whitespace, and normalizes casing:
//!
//! - primary language: 2-8 ASCII letters, lowercased (`EN` -> `en`);
//! - 2-letter alphabetic subtags: uppercased as regions (`en_us` -> `en-US`);
//! - 4-letter alphabetic subtags: title-cased as scripts (`uz_latn` -> `uz-Latn`);
//! - any other 2-8 character ASCII alphanumeric subtag: lowercased (variants);
//! - empty subtags, non-alphanumeric subtags, a non-alphabetic primary, or
//!   more than 8 subtags are rejected (`None`).
//!
//! [`LocaleId::parent_chain`] lists a locale followed by its truncations,
//! e.g. `zh-Hans-CN` -> `["zh-Hans-CN", "zh-Hans", "zh"]` and
//! `uz-Latn` -> `["uz-Latn", "uz"]`.
//!
//! # Resolution algorithm ([`Translator`])
//!
//! Lookup for a key checks, in order:
//!
//! 1. the primary locale's table;
//! 2. each locale in the fallback list, in the order set by the caller.
//!
//! [`Translator::new`] gives the fallback list a deterministic default:
//! the truncation parents of the primary from [`LocaleId::parent_chain`]
//! (excluding the primary itself), followed by `en` unless `en` is already
//! present or is the primary. So primary `uz-Latn` resolves in the order
//! `uz-Latn`, `uz`, `en`; primary `en-US` resolves `en-US`, `en`; primary
//! `ar` resolves `ar`, `en`.
//!
//! [`Translator::set_fallback_chain`] / [`Translator::with_fallbacks`]
//! replace that default with an explicit, ordered list and add no implicit
//! truncations or `en` fallback. The first table containing the key wins;
//! duplicate locales in the chain are harmless because the first hit
//! returns.
//!
//! Missing keys:
//!
//! - [`Translator::resolve`] / [`Translator::resolve_locale`] return `None`;
//! - [`Translator::msg`] returns the marker `⟨key⟩` (U+27E8 `key` U+27E9);
//! - [`Translator::t_or`] returns the caller's fallback string as given;
//! - [`Translator::has`] reports whether the key resolves through the chain.
//!
//! # Interpolation grammar ([`Translator::msgf`], [`interpolate`])
//!
//! `{name}` where `name` is one or more ASCII characters from
//! `[A-Za-z0-9_]` is replaced by the value of the first argument whose name
//! equals `name`. All other text — unmatched braces, `{}`, `{bad-name}`,
//! unknown braces, and arguments with non-identifier names — is copied
//! verbatim. A missing argument leaves the literal placeholder `{name}` in
//! the output. Unused arguments are ignored. There is no escape syntax in
//! v1: `{{name}}` yields `{` followed by the substituted `name` followed
//! by `}` (documented limitation; ICU `MessageFormat` complex syntax is a
//! non-goal for this slice).
//!
//! # Plurals (v1, intentionally minimal)
//!
//! [`Translator::msg_plural`] resolves `key.one` or `key.other` according
//! to [`plural_category`]: for English (`en` and its region/script
//! subtags), `count == 1` selects `one` and every other count selects
//! `other`; for every other locale v1 always selects `other` (the safe
//! CLDR default). If the selected form key is missing, resolution falls
//! back to the bare `key`; if that is also missing, [`Translator::msg`]'s
//! missing marker is returned for the selected form key. `{count}` is
//! automatically interpolated; an explicit `count` argument takes
//! precedence. Full CLDR plural categories (zero/two/few/many/ordinals)
//! are a documented follow-up, not implemented here.
//!
//! # Direction ([`TextDirection`], [`direction_for_locale`])
//!
//! [`direction_for_locale`] maps the primary language of a locale to
//! [`TextDirection::Rtl`] for `ar`, `he`, `fa`, `ur`, and `yi` (including
//! region/script subtags such as `ar-EG`), and to [`TextDirection::Ltr`]
//! for everything else. Direction is decided by language only in v1
//! (script-aware bidi layout and alignment flipping are follow-ups; the
//! shaping pipeline already draws RTL scripts).
//!
//! # Starter vocabulary
//!
//! [`starter_english`] and [`starter_uzbek_latin`] provide matching
//! 15-key editor vocabularies (menus, hub, inspector, assets, PIE
//! controls, dialogs, common actions) in `en` and `uz-Latn`. Strings are
//! content-only starter data; wiring them into editor labels lives in the
//! editor crate and is a follow-up.
//!
//! Non-goals for this slice: CLDR plural rules, ICU `MessageFormat`,
//! runtime locale file loading, font fallback, script-aware bidi layout,
//! and editor label wiring.

use std::collections::BTreeMap;
use std::fmt;

/// Default locale tag used as the implicit final fallback by
/// [`Translator::new`] (unless the primary locale already is `en`).
const EN: &str = "en";

/// Maximum number of subtags accepted by [`LocaleId::parse`].
const MAX_SUBTAGS: usize = 8;

/// A validated, normalized BCP-47-like locale identifier such as
/// `en`, `en-US`, `uz-Latn`, or `ar`.
///
/// Construct one with [`LocaleId::parse`]; the tag is normalized on
/// construction (see the [module docs](self) for the exact rules).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LocaleId {
    tag: String,
}

impl LocaleId {
    /// Parses and normalizes a locale tag.
    ///
    /// Returns `None` for empty input, non-ASCII input, empty subtags
    /// (for example `en--US`), invalid subtag lengths/characters, a
    /// non-alphabetic primary language, or more than 8 subtags. Both `-`
    /// and `_` are accepted as separators and normalized to `-`.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return None;
        }
        let parts: Vec<&str> = trimmed.split(['-', '_']).collect();
        if parts.is_empty() || parts.len() > MAX_SUBTAGS {
            return None;
        }
        let mut normalized: Vec<String> = Vec::with_capacity(parts.len());
        for (index, part) in parts.iter().enumerate() {
            if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_alphanumeric()) {
                return None;
            }
            if index == 0 {
                if !(2..=8).contains(&part.len())
                    || !part.bytes().all(|byte| byte.is_ascii_alphabetic())
                {
                    return None;
                }
                normalized.push(part.to_ascii_lowercase());
            } else if !(2..=8).contains(&part.len()) {
                return None;
            } else if part.len() == 2 && part.bytes().all(|byte| byte.is_ascii_alphabetic()) {
                normalized.push(part.to_ascii_uppercase());
            } else if part.len() == 4 && part.bytes().all(|byte| byte.is_ascii_alphabetic()) {
                let mut script = part.to_ascii_lowercase();
                let first = part[..1].to_ascii_uppercase();
                script.replace_range(..1, &first);
                normalized.push(script);
            } else {
                normalized.push(part.to_ascii_lowercase());
            }
        }
        Some(Self {
            tag: normalized.join("-"),
        })
    }

    /// Returns the normalized tag (for example `"en-US"` or `"uz-Latn"`).
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.tag
    }

    /// Returns the primary language subtag (the part before the first
    /// `-`), for example `"en"` for `en-US` and `"uz"` for `uz-Latn`.
    #[must_use]
    pub fn language(&self) -> &str {
        match self.tag.find('-') {
            Some(index) => &self.tag[..index],
            None => &self.tag,
        }
    }

    /// Returns this locale followed by its truncation parents, most
    /// specific first.
    ///
    /// Examples: `uz-Latn` -> `["uz-Latn", "uz"]`, `zh-Hans-CN` ->
    /// `["zh-Hans-CN", "zh-Hans", "zh"]`, `en` -> `["en"]`.
    #[must_use]
    pub fn parent_chain(&self) -> Vec<Self> {
        let mut chain = Vec::new();
        let mut end = self.tag.len();
        chain.push(self.clone());
        while let Some(index) = self.tag[..end].rfind('-') {
            end = index;
            chain.push(Self {
                tag: self.tag[..end].to_owned(),
            });
        }
        chain
    }
}

impl fmt::Display for LocaleId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.tag)
    }
}

impl AsRef<str> for LocaleId {
    fn as_ref(&self) -> &str {
        &self.tag
    }
}

/// A locale's message table: validated keys mapped to plain message
/// strings (with `{placeholder}` syntax interpreted by
/// [`interpolate`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StringTable {
    locale: LocaleId,
    messages: BTreeMap<String, String>,
}

impl StringTable {
    /// Creates an empty table for `locale`.
    #[must_use]
    pub fn new(locale: LocaleId) -> Self {
        Self {
            locale,
            messages: BTreeMap::new(),
        }
    }

    /// Returns the locale this table was created for.
    #[must_use]
    pub fn locale(&self) -> &LocaleId {
        &self.locale
    }

    /// Returns whether `key` is a valid message key: non-empty and made
    /// only of ASCII `[a-z0-9_.-]`.
    #[must_use]
    pub fn is_valid_key(key: &str) -> bool {
        !key.is_empty()
            && key.bytes().all(|byte| {
                byte.is_ascii_lowercase()
                    || byte.is_ascii_digit()
                    || matches!(byte, b'_' | b'.' | b'-')
            })
    }

    /// Inserts or replaces `key` with `message`.
    ///
    /// Returns `true` if the key was valid and stored, `false` if `key`
    /// is invalid (see [`StringTable::is_valid_key`]); invalid keys are
    /// ignored and leave the table unchanged.
    pub fn insert(&mut self, key: &str, message: impl Into<String>) -> bool {
        if !Self::is_valid_key(key) {
            return false;
        }
        self.messages.insert(key.to_owned(), message.into());
        true
    }

    /// Removes `key`, returning its message if it was present.
    pub fn remove(&mut self, key: &str) -> Option<String> {
        self.messages.remove(key)
    }

    /// Looks up `key` in this table only (no fallback).
    #[must_use]
    pub fn get(&self, key: &str) -> Option<&str> {
        self.messages.get(key).map(String::as_str)
    }

    /// Returns the number of stored messages.
    #[must_use]
    pub fn len(&self) -> usize {
        self.messages.len()
    }

    /// Returns whether the table contains no messages.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.messages.is_empty()
    }

    /// Iterates over message keys in deterministic sorted order.
    pub fn keys(&self) -> impl Iterator<Item = &str> + '_ {
        self.messages.keys().map(String::as_str)
    }
}

/// Translates message keys across a primary locale and an ordered
/// fallback chain.
///
/// See the [module docs](self) for the exact resolution, interpolation,
/// plural, and missing-key rules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Translator {
    primary: LocaleId,
    fallbacks: Vec<LocaleId>,
    tables: BTreeMap<LocaleId, StringTable>,
}

impl Translator {
    /// Creates an empty translator whose primary locale is `primary`.
    ///
    /// The default fallback chain is `primary.parent_chain()` without the
    /// primary itself, followed by `en` unless `en` is already present or
    /// is the primary locale. Use [`Translator::with_fallbacks`] or
    /// [`Translator::set_fallback_chain`] to replace it with an explicit
    /// chain (no implicit truncations or `en` are added then).
    #[must_use]
    pub fn new(primary: LocaleId) -> Self {
        let fallbacks = default_fallbacks(&primary);
        Self {
            primary,
            fallbacks,
            tables: BTreeMap::new(),
        }
    }

    /// Returns the primary locale.
    #[must_use]
    pub fn primary_locale(&self) -> &LocaleId {
        &self.primary
    }

    /// Returns the ordered fallback locales (not including the primary).
    #[must_use]
    pub fn fallbacks(&self) -> &[LocaleId] {
        &self.fallbacks
    }

    /// Replaces the fallback chain with an explicit ordered list.
    ///
    /// No implicit truncation parents or `en` fallback are appended; the
    /// list is consulted exactly as given after the primary locale.
    pub fn set_fallback_chain(&mut self, fallbacks: Vec<LocaleId>) {
        self.fallbacks = fallbacks;
    }

    /// Builder-style [`Translator::set_fallback_chain`].
    #[must_use]
    pub fn with_fallbacks(mut self, fallbacks: Vec<LocaleId>) -> Self {
        self.set_fallback_chain(fallbacks);
        self
    }

    /// Installs `table` under `locale`, returning the previously stored
    /// table for that locale if there was one.
    ///
    /// The `locale` argument selects the lookup slot; callers normally
    /// pass a locale equal to `table.locale()`. If they differ, lookups
    /// use `locale`.
    pub fn add_table(&mut self, locale: LocaleId, table: StringTable) -> Option<StringTable> {
        self.tables.insert(locale, table)
    }

    /// Returns all installed locale slots in deterministic sorted order.
    #[must_use]
    pub fn locales(&self) -> Vec<LocaleId> {
        self.tables.keys().cloned().collect()
    }

    /// Resolves `key` through primary and fallback tables.
    fn resolve_pair(&self, key: &str) -> Option<(&str, &LocaleId)> {
        for locale in std::iter::once(&self.primary).chain(self.fallbacks.iter()) {
            if let Some(table) = self.tables.get(locale)
                && let Some(message) = table.get(key)
            {
                return Some((message, locale));
            }
        }
        None
    }

    /// Resolves `key` to its message text, or `None` if missing from the
    /// whole chain.
    #[must_use]
    pub fn resolve(&self, key: &str) -> Option<&str> {
        self.resolve_pair(key).map(|(message, _)| message)
    }

    /// Returns the locale whose table supplied `key`, or `None` if the
    /// key is missing from the whole chain.
    #[must_use]
    pub fn resolve_locale(&self, key: &str) -> Option<&LocaleId> {
        self.resolve_pair(key).map(|(_, locale)| locale)
    }

    /// Returns whether `key` resolves through the chain.
    #[must_use]
    pub fn has(&self, key: &str) -> bool {
        self.resolve(key).is_some()
    }

    /// Returns the resolved message for `key`, or the missing-key marker
    /// `⟨key⟩` (U+27E8 `key` U+27E9) when no table in the chain has it.
    #[must_use]
    pub fn msg(&self, key: &str) -> String {
        match self.resolve(key) {
            Some(message) => message.to_owned(),
            None => missing_marker(key),
        }
    }

    /// Returns the resolved message for `key`, or `fallback` verbatim
    /// (no interpolation) when the key is missing.
    #[must_use]
    pub fn t_or(&self, key: &str, fallback: &str) -> String {
        self.resolve(key).unwrap_or(fallback).to_owned()
    }

    /// Resolves `key` and interpolates `{name}` placeholders from `args`.
    ///
    /// Missing arguments leave their literal placeholder in the output;
    /// when the key itself is missing, the missing-key marker is returned
    /// (it contains no placeholders). See the [module docs](self) for the
    /// exact placeholder grammar.
    #[must_use]
    pub fn msgf(&self, key: &str, args: &[(&str, &str)]) -> String {
        match self.resolve(key) {
            Some(template) => interpolate(template, args),
            None => missing_marker(key),
        }
    }

    /// Resolves a pluralized message using the v1 rule: `key.one` or
    /// `key.other` chosen by [`plural_category`] for the primary locale.
    ///
    /// If the selected form key is missing, the bare `key` is tried; if
    /// that is also missing, the missing-key marker for the selected form
    /// key is returned. `{count}` is provided automatically; a `count`
    /// entry in `args` takes precedence.
    #[must_use]
    pub fn msg_plural(&self, key: &str, count: u64, args: &[(&str, &str)]) -> String {
        let category = plural_category(&self.primary, count);
        let suffix = match category {
            PluralCategory::One => "one",
            PluralCategory::Other => "other",
        };
        let form_key = format!("{key}.{suffix}");
        let Some(template) = self.resolve(&form_key).or_else(|| self.resolve(key)) else {
            return missing_marker(&form_key);
        };
        let count_text = count.to_string();
        let mut all_args: Vec<(&str, &str)> = args.to_vec();
        if !all_args.iter().any(|(name, _)| *name == "count") {
            all_args.push(("count", count_text.as_str()));
        }
        interpolate(template, &all_args)
    }
}

/// Default fallback chain for [`Translator::new`]: truncation parents of
/// `primary` (excluding `primary`), then `en` unless already present.
fn default_fallbacks(primary: &LocaleId) -> Vec<LocaleId> {
    let mut fallbacks: Vec<LocaleId> = primary.parent_chain().into_iter().skip(1).collect();
    let english = LocaleId { tag: EN.to_owned() };
    if primary != &english && !fallbacks.contains(&english) {
        fallbacks.push(english);
    }
    fallbacks
}

/// Formats the documented missing-key marker `⟨key⟩`.
fn missing_marker(key: &str) -> String {
    format!("\u{27e8}{key}\u{27e9}")
}

/// Interpolates `{name}` placeholders in `template` from `args`.
///
/// A placeholder is `{` followed by one or more ASCII characters from
/// `[A-Za-z0-9_]` followed by `}`. The first argument with a matching
/// name wins. Missing arguments leave the literal `{name}` in place;
/// any other braces or text are copied verbatim; arguments whose names
/// are not placeholders are ignored. No escaping is supported in v1.
#[must_use]
pub fn interpolate(template: &str, args: &[(&str, &str)]) -> String {
    let bytes = template.as_bytes();
    let mut out = String::with_capacity(template.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'{' {
            let mut end = index + 1;
            while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                end += 1;
            }
            if end > index + 1 && end < bytes.len() && bytes[end] == b'}' {
                let name = &template[index + 1..end];
                if let Some((_, value)) = args.iter().find(|(key, _)| *key == name) {
                    out.push_str(value);
                } else {
                    out.push_str(&template[index..=end]);
                }
                index = end + 1;
                continue;
            }
        }
        if let Some(character) = template[index..].chars().next() {
            out.push(character);
            index += character.len_utf8();
        } else {
            break;
        }
    }
    out
}

/// Plural category selected by the v1 minimal rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PluralCategory {
    /// Singular/one form (`key.one`).
    One,
    /// General plural/other form (`key.other`).
    Other,
}

/// Selects a v1 plural category for `count` in `locale`.
///
/// Rule (documented v1 limitation, not full CLDR): English (`en` and its
/// subtags) uses [`PluralCategory::One`] exactly when `count == 1` and
/// [`PluralCategory::Other`] otherwise; every other locale always uses
/// [`PluralCategory::Other`]. The locale parameter is kept so future
/// CLDR category tables can replace this rule without changing callers.
#[must_use]
pub fn plural_category(locale: &LocaleId, count: u64) -> PluralCategory {
    if locale.language() == "en" && count == 1 {
        PluralCategory::One
    } else {
        PluralCategory::Other
    }
}

/// Base text direction for a locale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TextDirection {
    /// Left-to-right (default).
    #[default]
    Ltr,
    /// Right-to-left.
    Rtl,
}

impl TextDirection {
    /// Returns `true` for [`TextDirection::Rtl`].
    #[must_use]
    pub const fn is_rtl(self) -> bool {
        matches!(self, Self::Rtl)
    }

    /// Returns `true` for [`TextDirection::Ltr`].
    #[must_use]
    pub const fn is_ltr(self) -> bool {
        matches!(self, Self::Ltr)
    }
}

/// Returns the base text direction for `locale`.
///
/// [`TextDirection::Rtl`] is returned when the primary language subtag is
/// one of `ar`, `he`, `fa`, `ur`, or `yi`; all other locales return
/// [`TextDirection::Ltr`]. The decision is language-only in v1 (subtags
/// such as regions do not change it, and script subtags are not
/// inspected). This helper does not reorder or shape text; cosmic-text
/// shaping handles glyph order, while alignment/origin flipping is a
/// layout follow-up.
#[must_use]
pub fn direction_for_locale(locale: &LocaleId) -> TextDirection {
    match locale.language() {
        "ar" | "he" | "fa" | "ur" | "yi" => TextDirection::Rtl,
        _ => TextDirection::Ltr,
    }
}

/// Builds a table from static `(key, message)` pairs.
fn table_from_pairs(locale: LocaleId, pairs: &[(&str, &str)]) -> StringTable {
    let mut table = StringTable::new(locale);
    for &(key, message) in pairs {
        table.insert(key, message);
    }
    table
}

/// Starter English (`en`) editor vocabulary (15 keys).
///
/// Key set matches [`starter_uzbek_latin`] exactly. These are starter
/// strings for editor UI consumption; the editor crate wiring is a
/// follow-up and no editor label is rewired by this module.
#[must_use]
pub fn starter_english() -> StringTable {
    let locale = LocaleId { tag: EN.to_owned() };
    table_from_pairs(locale, STARTER_ENGLISH)
}

/// Starter Uzbek Latin (`uz-Latn`) editor vocabulary (15 keys).
///
/// Key set matches [`starter_english`] exactly. These are starter strings
/// for editor UI consumption; the editor crate wiring is a follow-up and
/// no editor label is rewired by this module.
#[must_use]
pub fn starter_uzbek_latin() -> StringTable {
    let locale = LocaleId {
        tag: String::from("uz-Latn"),
    };
    table_from_pairs(locale, STARTER_UZBEK_LATIN)
}

/// Starter English messages; keys must stay in sync with
/// `STARTER_UZBEK_LATIN`.
const STARTER_ENGLISH: &[(&str, &str)] = &[
    ("menu.file", "File"),
    ("menu.open", "Open"),
    ("menu.save", "Save"),
    ("hub.open_project", "Open Project"),
    ("hub.create_project", "Create Project"),
    ("inspector.transform", "Transform"),
    ("assets.import", "Import"),
    ("pie.play", "Play"),
    ("pie.stop", "Stop"),
    ("dialog.cancel", "Cancel"),
    ("dialog.ok", "OK"),
    ("common.yes", "Yes"),
    ("common.no", "No"),
    ("common.close", "Close"),
    ("common.delete", "Delete"),
];

/// Starter Uzbek Latin messages; keys must stay in sync with
/// `STARTER_ENGLISH`.
const STARTER_UZBEK_LATIN: &[(&str, &str)] = &[
    ("menu.file", "Fayl"),
    ("menu.open", "Ochish"),
    ("menu.save", "Saqlash"),
    ("hub.open_project", "Loyihani ochish"),
    ("hub.create_project", "Loyiha yaratish"),
    ("inspector.transform", "Transformatsiya"),
    ("assets.import", "Import qilish"),
    ("pie.play", "O‘ynash"),
    ("pie.stop", "To‘xtatish"),
    ("dialog.cancel", "Bekor qilish"),
    ("dialog.ok", "Yaxshi"),
    ("common.yes", "Ha"),
    ("common.no", "Yo‘q"),
    ("common.close", "Yopish"),
    ("common.delete", "O‘chirish"),
];
