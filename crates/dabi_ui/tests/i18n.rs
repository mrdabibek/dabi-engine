//! Integration tests for the `dabi_ui` i18n module: locale parsing,
//! string tables, fallback resolution, interpolation, v1 plurals,
//! direction helpers, RTL shaping bridge, and starter `en`/`uz-Latn`
//! vocabularies.

use dabi_ui::{
    Element, GlyphAtlas, LayoutStyle, LocaleId, PluralCategory, StringTable, TextDirection, Theme,
    Translator, UiDraw, UiState, compute_layout, direction_for_locale, interpolate,
    plural_category, prepare_draws, starter_english, starter_uzbek_latin,
};

fn locale(tag: &str) -> LocaleId {
    LocaleId::parse(tag).expect("valid test locale")
}

#[test]
fn locale_parsing_normalizes_and_rejects_invalid() {
    let cases = [
        ("en", Some("en")),
        ("EN", Some("en")),
        ("en-US", Some("en-US")),
        ("EN_us", Some("en-US")),
        (" en_gb ", Some("en-GB")),
        ("uz-Latn", Some("uz-Latn")),
        ("uz_latn", Some("uz-Latn")),
        ("UZ-LATN", Some("uz-Latn")),
        ("ar", Some("ar")),
        ("ar-eg", Some("ar-EG")),
        ("zh-hans-cn", Some("zh-Hans-CN")),
        ("en-1901", Some("en-1901")),
        ("en-us-posix-1901", Some("en-US-posix-1901")),
        ("", None),
        ("   ", None),
        ("_", None),
        ("-", None),
        ("--", None),
        ("en--US", None),
        ("en_US_", None),
        ("e", None),
        ("123", None),
        ("en US", None),
        ("en-US!", None),
        ("en/us", None),
        ("en-1", None),
        ("en-123456789", None),
        ("en-aa-bb-cc-dd-ee-ff-gg-hh", None),
        ("ελληνικά", None),
    ];
    for (input, expected) in cases {
        let parsed = LocaleId::parse(input);
        assert_eq!(
            parsed.as_ref().map(LocaleId::as_str),
            expected,
            "parse({input:?})"
        );
    }

    let id = locale("en_us");
    assert_eq!(id.as_str(), "en-US");
    assert_eq!(id.as_ref(), "en-US");
    assert_eq!(id.to_string(), "en-US");
    assert_eq!(id.language(), "en");
    assert_eq!(locale("uz-Latn").language(), "uz");
    assert_eq!(locale("ar").language(), "ar");

    assert_eq!(
        locale("uz-Latn").parent_chain(),
        vec![locale("uz-Latn"), locale("uz")]
    );
    assert_eq!(
        locale("zh-Hans-CN").parent_chain(),
        vec![locale("zh-Hans-CN"), locale("zh-Hans"), locale("zh")]
    );
    assert_eq!(
        locale("ar-EG").parent_chain(),
        vec![locale("ar-EG"), locale("ar")]
    );
    assert_eq!(locale("en").parent_chain(), vec![locale("en")]);
}

#[test]
fn string_table_validates_keys_and_sorts() {
    for valid in ["menu.file", "a", "a-b_c.0", "123", "._-"] {
        assert!(
            StringTable::is_valid_key(valid),
            "expected valid: {valid:?}"
        );
    }
    for invalid in [
        "",
        "Menu.file",
        "menu File",
        "menu/file",
        "menu:file",
        "меню",
        "a\n",
        "a{b",
    ] {
        assert!(
            !StringTable::is_valid_key(invalid),
            "expected invalid: {invalid:?}"
        );
    }

    let mut table = StringTable::new(locale("en"));
    assert_eq!(table.locale(), &locale("en"));
    assert!(table.is_empty());
    assert_eq!(table.get("alpha"), None);
    assert!(!table.insert("Bad Key", "nope"));
    assert!(!table.insert("", "nope"));
    assert!(!table.insert("Menu.file", "nope"));
    assert!(table.is_empty());
    assert_eq!(table.len(), 0);

    assert!(table.insert("zeta", "Z"));
    assert!(table.insert("alpha", "A"));
    assert!(table.insert("mid.one", "M"));
    assert_eq!(table.len(), 3);
    assert_eq!(table.get("alpha"), Some("A"));
    assert_eq!(table.get("missing"), None);
    let keys: Vec<&str> = table.keys().collect();
    assert_eq!(keys, vec!["alpha", "mid.one", "zeta"]);

    assert!(table.insert("alpha", "A2"));
    assert_eq!(table.get("alpha"), Some("A2"));
    assert_eq!(table.len(), 3);
    assert_eq!(table.remove("mid.one"), Some("M".to_owned()));
    assert_eq!(table.remove("mid.one"), None);
    assert_eq!(table.len(), 2);
}

#[test]
fn translator_fallback_resolution_truncation_and_missing() {
    let en = locale("en");
    let uz = locale("uz");
    let uz_latn = locale("uz-Latn");

    let default_uz = Translator::new(uz_latn.clone());
    assert_eq!(
        default_uz.fallbacks().to_vec(),
        vec![uz.clone(), en.clone()]
    );
    assert_eq!(Translator::new(en.clone()).fallbacks(), &[] as &[LocaleId]);
    assert_eq!(
        Translator::new(locale("en-US")).fallbacks().to_vec(),
        vec![en.clone()]
    );
    assert_eq!(
        Translator::new(locale("ar")).fallbacks().to_vec(),
        vec![en.clone()]
    );

    let mut table_latn = StringTable::new(uz_latn.clone());
    assert!(table_latn.insert("only.latn", "Latn value"));
    assert!(table_latn.insert("shared", "Latn shared"));
    let mut table_uz = StringTable::new(uz.clone());
    assert!(table_uz.insert("uz.only", "Uz value"));
    assert!(table_uz.insert("shared", "Uz shared"));
    assert!(table_uz.insert("top", "Uz top"));
    let mut table_en = StringTable::new(en.clone());
    assert!(table_en.insert("en.only", "English value"));
    assert!(table_en.insert("top", "English top"));
    assert!(table_en.insert("shared", "English shared"));

    let mut translator = Translator::new(uz_latn.clone());
    assert_eq!(translator.primary_locale(), &uz_latn);
    assert_eq!(translator.locales(), Vec::<LocaleId>::new());
    assert!(translator.add_table(uz_latn.clone(), table_latn).is_none());
    assert!(translator.add_table(uz.clone(), table_uz).is_none());
    assert!(translator.add_table(en.clone(), table_en).is_none());
    assert_eq!(
        translator.locales(),
        vec![en.clone(), uz.clone(), uz_latn.clone()]
    );

    assert_eq!(translator.resolve("only.latn"), Some("Latn value"));
    assert_eq!(translator.resolve("uz.only"), Some("Uz value"));
    assert_eq!(translator.resolve_locale("uz.only"), Some(&uz));
    assert_eq!(translator.resolve("en.only"), Some("English value"));
    assert_eq!(translator.resolve_locale("en.only"), Some(&en));
    assert_eq!(translator.resolve("shared"), Some("Latn shared"));
    assert_eq!(translator.resolve_locale("shared"), Some(&uz_latn));
    // Truncation parent `uz` is consulted before the implicit `en` fallback.
    assert_eq!(translator.resolve("top"), Some("Uz top"));
    assert_eq!(translator.resolve_locale("top"), Some(&uz));
    assert_eq!(translator.msg("shared"), "Latn shared");
    assert_eq!(translator.msg("en.only"), "English value");

    assert!(translator.has("en.only"));
    assert!(translator.has("shared"));
    assert!(!translator.has("missing.key"));
    assert_eq!(translator.resolve("missing.key"), None);
    assert_eq!(translator.resolve_locale("missing.key"), None);
    assert_eq!(translator.msg("missing.key"), "⟨missing.key⟩");
    assert_eq!(translator.t_or("shared", "fallback"), "Latn shared");
    assert_eq!(translator.t_or("missing.key", "fallback"), "fallback");

    let mut replacement = StringTable::new(en.clone());
    assert!(replacement.insert("en.only", "English replacement"));
    let previous = translator
        .add_table(en.clone(), replacement)
        .expect("previous English table returned");
    assert_eq!(previous.get("en.only"), Some("English value"));
    assert_eq!(translator.msg("en.only"), "English replacement");

    // Explicit fallback order controls the winner.
    let mut first = StringTable::new(en.clone());
    assert!(first.insert("word", "color"));
    let mut second = StringTable::new(uz.clone());
    assert!(second.insert("word", "rang"));
    let mut explicit = Translator::new(locale("ar")).with_fallbacks(vec![uz.clone(), en.clone()]);
    assert!(explicit.add_table(en.clone(), first).is_none());
    assert!(explicit.add_table(uz.clone(), second).is_none());
    assert_eq!(explicit.msg("word"), "rang");
    assert_eq!(explicit.resolve_locale("word"), Some(&uz));
    explicit.set_fallback_chain(vec![en.clone(), uz.clone()]);
    assert_eq!(explicit.fallbacks().to_vec(), vec![en.clone(), uz.clone()]);
    assert_eq!(explicit.msg("word"), "color");
    assert_eq!(explicit.resolve_locale("word"), Some(&en));

    // An explicit chain adds no implicit truncation parent or `en`.
    let mut uz_only = StringTable::new(uz.clone());
    assert!(uz_only.insert("truncated.only", "from uz"));
    let mut en_only = StringTable::new(en.clone());
    assert!(en_only.insert("explicit.only", "from en"));
    let mut explicit_only = Translator::new(uz_latn.clone()).with_fallbacks(vec![en.clone()]);
    assert!(explicit_only.add_table(uz.clone(), uz_only).is_none());
    assert!(explicit_only.add_table(en.clone(), en_only).is_none());
    assert_eq!(explicit_only.msg("truncated.only"), "⟨truncated.only⟩");
    assert_eq!(explicit_only.msg("explicit.only"), "from en");

    // Repeated lookups are deterministic and &self calls do not mutate state.
    let snapshot = translator.clone();
    let first_call = translator.msg("top");
    let second_call = translator.msg("top");
    assert_eq!(first_call, "Uz top");
    assert_eq!(first_call, second_call);
    let before_locales = translator.locales();
    let _ = translator.resolve("missing.key");
    let _ = translator.t_or("missing.key", "x");
    let _ = translator.has("missing.key");
    assert_eq!(translator.locales(), before_locales);
    assert_eq!(translator.fallbacks().to_vec(), vec![uz, en]);
    assert_eq!(translator, snapshot);
}

#[test]
fn interpolation_grammar_pins() {
    let en = locale("en");
    let mut table = StringTable::new(en.clone());
    assert!(table.insert("greet.hello", "Hello, {name}!"));
    assert!(table.insert("greet.multi", "{a}+{b}={c}"));
    assert!(table.insert("greet.repeat", "{x} and {x}"));
    assert!(table.insert(
        "greet.braces",
        "Keep {unclosed and } stray and {} empty and {bad-name} dashed and {a b} spaced"
    ));
    assert!(table.insert("greet.missing", "Hi {name}, {other}!"));
    assert!(table.insert("greet.unicode", "Salom, {name}! O‘ynash"));
    assert!(table.insert("greet.escaped", "{{name}}"));
    assert!(table.insert("greet.empty", "{name}"));
    let mut translator = Translator::new(en.clone());
    assert!(translator.add_table(en, table).is_none());

    assert_eq!(
        translator.msgf("greet.hello", &[("name", "Dabi")]),
        "Hello, Dabi!"
    );
    assert_eq!(
        translator.msgf("greet.multi", &[("a", "1"), ("b", "2"), ("c", "3")]),
        "1+2=3"
    );
    assert_eq!(translator.msgf("greet.repeat", &[("x", "ha")]), "ha and ha");
    assert_eq!(translator.msgf("greet.multi", &[("a", "1")]), "1+{b}={c}");
    assert_eq!(
        translator.msgf("greet.braces", &[("a b", "NOPE"), ("bad-name", "NOPE")]),
        "Keep {unclosed and } stray and {} empty and {bad-name} dashed and {a b} spaced"
    );
    assert_eq!(
        translator.msgf("greet.missing", &[("name", "Dabi")]),
        "Hi Dabi, {other}!"
    );
    assert_eq!(
        translator.msgf("greet.unicode", &[("name", "Dunyo")]),
        "Salom, Dunyo! O‘ynash"
    );
    assert_eq!(translator.msgf("greet.escaped", &[("name", "X")]), "{X}");
    assert_eq!(translator.msgf("greet.empty", &[("name", "")]), "");
    // Unused args are ignored; the first duplicate argument wins.
    assert_eq!(
        translator.msgf(
            "greet.hello",
            &[("unused", "u"), ("name", "A"), ("name", "B")]
        ),
        "Hello, A!"
    );
    // Substituted values are not re-scanned for placeholders.
    assert_eq!(interpolate("{a}", &[("a", "{b}"), ("b", "X")]), "{b}");
    // Non-identifier argument names never match placeholders.
    let weird_args = [("bad-name", "NOPE"), ("a b", "NOPE"), ("", "NOPE")];
    assert_eq!(
        interpolate("{bad-name}|{a b}|{}", &weird_args),
        "{bad-name}|{a b}|{}"
    );
    // Identifier characters include uppercase, digits, and underscore.
    assert_eq!(interpolate("{User_ID2}", &[("User_ID2", "ok")]), "ok");
    // Unmatched or stray braces stay verbatim.
    assert_eq!(interpolate("{a", &[("a", "x")]), "{a");
    assert_eq!(interpolate("a}", &[("a", "x")]), "a}");
    assert_eq!(interpolate("{name", &[("name", "x")]), "{name");
    assert_eq!(interpolate("plain", &[]), "plain");
    assert_eq!(interpolate("", &[]), "");
    // Missing key returns the documented marker, never interpolated text.
    assert_eq!(
        translator.msgf("absent.key", &[("name", "X")]),
        "⟨absent.key⟩"
    );
}

#[test]
fn plurals_v1_one_other_and_fallbacks() {
    let en = locale("en");
    let en_us = locale("en-US");
    let uz = locale("uz-Latn");

    assert_eq!(plural_category(&en, 0), PluralCategory::Other);
    assert_eq!(plural_category(&en, 1), PluralCategory::One);
    assert_eq!(plural_category(&en, 2), PluralCategory::Other);
    assert_eq!(plural_category(&en_us, 1), PluralCategory::One);
    assert_eq!(plural_category(&uz, 1), PluralCategory::Other);
    assert_eq!(plural_category(&uz, 2), PluralCategory::Other);

    let mut table = StringTable::new(en.clone());
    assert!(table.insert("assets.count.one", "{count} asset selected"));
    assert!(table.insert("assets.count.other", "{count} assets selected"));
    assert!(table.insert("items.one", "one item"));
    assert!(table.insert("items", "base items"));
    assert!(table.insert("files.other", "{count} files"));
    assert!(table.insert("files.one", "{count} file"));
    assert!(table.insert("override.one", "{count} file by {who}"));
    assert!(table.insert("override.other", "{count} files by {who}"));
    let mut translator = Translator::new(en.clone());
    assert!(translator.add_table(en, table).is_none());

    assert_eq!(
        translator.msg_plural("assets.count", 0, &[]),
        "0 assets selected"
    );
    assert_eq!(
        translator.msg_plural("assets.count", 1, &[]),
        "1 asset selected"
    );
    assert_eq!(
        translator.msg_plural("assets.count", 2, &[]),
        "2 assets selected"
    );
    // Automatic `{count}` binding can be overridden by a caller argument.
    assert_eq!(
        translator.msg_plural("assets.count", 1, &[("count", "7")]),
        "7 asset selected"
    );
    // Missing selected form falls back to the bare base key.
    assert_eq!(translator.msg_plural("items", 1, &[]), "one item");
    assert_eq!(translator.msg_plural("items", 2, &[]), "base items");
    // `other`-only keys resolve for non-one counts.
    assert_eq!(translator.msg_plural("files", 3, &[]), "3 files");
    // Extra args are interpolated alongside `{count}`.
    assert_eq!(
        translator.msg_plural("override", 2, &[("who", "Ali")]),
        "2 files by Ali"
    );
    assert_eq!(
        translator.msg_plural("override", 1, &[("who", "Ali")]),
        "1 file by Ali"
    );
    // Missing keys report the selected form key in the marker.
    assert_eq!(
        translator.msg_plural("missing.key", 1, &[]),
        "⟨missing.key.one⟩"
    );
    assert_eq!(
        translator.msg_plural("missing.key", 2, &[]),
        "⟨missing.key.other⟩"
    );

    // Non-English locales always select `.other` in the v1 rule.
    let mut uz_table = StringTable::new(uz.clone());
    assert!(uz_table.insert("files.one", "bitta fayl"));
    assert!(uz_table.insert("files.other", "{count} ta fayl"));
    let mut uz_translator = Translator::new(uz.clone());
    assert!(uz_translator.add_table(uz, uz_table).is_none());
    assert_eq!(uz_translator.msg_plural("files", 0, &[]), "0 ta fayl");
    assert_eq!(uz_translator.msg_plural("files", 1, &[]), "1 ta fayl");
    assert_eq!(uz_translator.msg_plural("files", 2, &[]), "2 ta fayl");
}

#[test]
fn direction_helpers_and_rtl_shaping_bridge() {
    let rtl = [
        "ar", "ar-EG", "he", "he-IL", "fa", "fa-IR", "ur", "ur-PK", "yi", "yi-Latn",
    ];
    for tag in rtl {
        let id = locale(tag);
        let direction = direction_for_locale(&id);
        assert_eq!(direction, TextDirection::Rtl, "locale {tag}");
        assert!(direction.is_rtl());
        assert!(!direction.is_ltr());
    }

    let ltr = [
        "en",
        "en-US",
        "uz",
        "uz-Latn",
        "tr",
        "ru",
        "ja",
        "zh-Hans-CN",
        "ary",
        "art",
    ];
    for tag in ltr {
        let id = locale(tag);
        let direction = direction_for_locale(&id);
        assert_eq!(direction, TextDirection::Ltr, "locale {tag}");
        assert!(direction.is_ltr());
        assert!(!direction.is_rtl());
    }
    assert_eq!(TextDirection::default(), TextDirection::Ltr);

    // Bridge check: an RTL locale's sample string still shapes into real
    // glyph draws through the existing public retained-UI pipeline.
    assert_eq!(direction_for_locale(&locale("ar")), TextDirection::Rtl);
    let root = Element::Text {
        style: LayoutStyle {
            width: Some(400.0),
            ..LayoutStyle::default()
        },
        text: "مرحبا Dabi שלום".to_owned(),
        font_size: 24.0,
        color: [1.0, 1.0, 1.0, 1.0],
    };
    let layout = compute_layout(&root, 400.0, 200.0).expect("rtl layout");
    assert!(layout.rects[0].width > 0.0);
    let mut atlas = GlyphAtlas::new();
    let draws = prepare_draws(
        &root,
        &layout,
        &UiState::default(),
        &Theme::default(),
        &mut atlas,
    )
    .expect("rtl draws");
    let draw_count = draws.len();
    let glyph_count = atlas.len();
    assert_ne!(draw_count, 0, "RTL text must produce draws");
    assert_ne!(glyph_count, 0, "RTL glyphs must be packed into the atlas");
    assert!(
        draws
            .iter()
            .any(|draw| matches!(draw, UiDraw::TextGlyph { .. }))
    );
}

#[test]
fn starter_tables_match_keys_and_are_real_translations() {
    let en = starter_english();
    let uz = starter_uzbek_latin();
    assert_eq!(en.locale(), &locale("en"));
    assert_eq!(uz.locale(), &locale("uz-Latn"));
    assert_eq!(en.len(), 15);
    assert_eq!(uz.len(), 15);

    let en_keys: Vec<&str> = en.keys().collect();
    let uz_keys: Vec<&str> = uz.keys().collect();
    assert_eq!(en_keys, uz_keys, "starter locales must share key sets");

    let mut differing = 0usize;
    for &key in &en_keys {
        let english = en.get(key).expect("english starter value");
        let uzbek = uz.get(key).expect("uzbek starter value");
        assert!(!english.trim().is_empty(), "empty english value for {key}");
        assert!(!uzbek.trim().is_empty(), "empty uzbek value for {key}");
        if english != uzbek {
            differing += 1;
        }
    }
    assert!(
        differing * 2 > en.len(),
        "Uzbek must differ from English for >50% of values, got {differing}/{}",
        en.len()
    );

    assert_eq!(en.get("menu.file"), Some("File"));
    assert_eq!(uz.get("menu.file"), Some("Fayl"));
    assert_eq!(en.get("menu.save"), Some("Save"));
    assert_eq!(uz.get("menu.save"), Some("Saqlash"));
    assert_eq!(en.get("pie.play"), Some("Play"));
    assert_eq!(uz.get("pie.play"), Some("O‘ynash"));
    assert_eq!(en.get("common.no"), Some("No"));
    assert_eq!(uz.get("common.no"), Some("Yo‘q"));
    assert_eq!(en.get("assets.import"), Some("Import"));
    assert_eq!(uz.get("assets.import"), Some("Import qilish"));

    // Determinism: repeated construction yields identical tables.
    assert_eq!(starter_english(), en);
    assert_eq!(starter_uzbek_latin(), uz);

    // Starter tables plug into the default fallback chain.
    let mut en_with_extra = starter_english();
    assert!(en_with_extra.insert("en.extra", "English fallback only"));
    let mut translator = Translator::new(locale("uz-Latn"));
    assert!(
        translator
            .add_table(locale("uz-Latn"), uz.clone())
            .is_none()
    );
    assert!(translator.add_table(locale("en"), en_with_extra).is_none());
    for &key in &en_keys {
        assert_eq!(
            translator.msg(key).as_str(),
            uz.get(key).expect("uzbek starter value"),
            "uz-Latn primary for {key}"
        );
    }
    assert_eq!(translator.msg("menu.save"), "Saqlash");
    assert_eq!(translator.msg("en.extra"), "English fallback only");
    assert!(translator.has("en.extra"));
}
