//! Lexical attributes, ported line-for-line from `spacy.lang.lex_attrs` and
//! the English overrides in `spacy.lang.en.lex_attrs`.

use std::collections::HashSet;
use std::sync::OnceLock;

use fancy_regex::Regex;
use unicode_general_category::{GeneralCategory, get_general_category};

/// Unwrap a fancy-regex result, mapping errors to "no match".
///
/// fancy-regex returns `Err` when its backtracking limit is exceeded on
/// pathological input; Python's `re` (also a backtracker, but without a
/// step limit) would keep going and eventually answer. Mapping the error
/// to `None` can therefore silently diverge from spaCy on adversarial
/// tokens — surface it in debug builds so it is at least observable.
pub(crate) fn re_ok<T>(res: Result<T, fancy_regex::Error>) -> Option<T> {
    match res {
        Ok(v) => Some(v),
        Err(e) => {
            debug_assert!(false, "fancy-regex failed (backtracking limit?): {e}");
            None
        }
    }
}

/// Characters where Python's `str.isdigit()` is true but the Unicode
/// general category is *not* `Nd` (`Numeric_Type=Digit`: superscripts,
/// circled digits, …). Extracted by enumerating all code points in
/// CPython 3.13 (Unicode 15.1). Sorted ranges, inclusive on both ends.
const EXTRA_DIGIT_RANGES: [(u32, u32); 20] = [
    (0xb2, 0xb3),
    (0xb9, 0xb9),
    (0x1369, 0x1371),
    (0x19da, 0x19da),
    (0x2070, 0x2070),
    (0x2074, 0x2079),
    (0x2080, 0x2089),
    (0x2460, 0x2468),
    (0x2474, 0x247c),
    (0x2488, 0x2490),
    (0x24ea, 0x24ea),
    (0x24f5, 0x24fd),
    (0x24ff, 0x24ff),
    (0x2776, 0x277e),
    (0x2780, 0x2788),
    (0x278a, 0x2792),
    (0x10a40, 0x10a43),
    (0x10e60, 0x10e68),
    (0x11052, 0x1105a),
    (0x1f100, 0x1f10a),
];

/// Python `str.isdigit()` for one char: category `Nd`, or
/// `Numeric_Type=Digit` (e.g. `²`, `①`), which an `Nd`-only check would
/// miss.
pub(crate) fn py_is_digit_char(c: char) -> bool {
    if c.is_ascii_digit() {
        return true;
    }
    if matches!(get_general_category(c), GeneralCategory::DecimalNumber) {
        return true;
    }
    let cp = c as u32;
    EXTRA_DIGIT_RANGES
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// Python `str.isalpha()` for one char: Unicode general category `L*`.
/// (Rust's `char::is_alphabetic` is the wider `Alphabetic` property, which
/// also covers e.g. circled letters — Python's is not.)
pub(crate) fn py_is_alpha_char(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::LowercaseLetter
            | GeneralCategory::UppercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

/// Python `str.isspace()` for one char (the set `str.split()` splits on).
/// Wider than Rust's `char::is_whitespace`: it also includes the C0
/// separators U+001C–U+001F. Enumerated from CPython 3.13.
pub(crate) fn py_is_space_char(c: char) -> bool {
    matches!(
        c,
        '\u{9}'..='\u{d}'
            | '\u{1c}'..='\u{1f}'
            | ' '
            | '\u{85}'
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

/// Python `str.isdigit()` equivalent (see [`py_is_digit_char`]).
fn py_isdigit(text: &str) -> bool {
    !text.is_empty() && text.chars().all(py_is_digit_char)
}

/// Mirrors `is_punct`: every char has a Unicode category starting with "P".
pub fn is_punct(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    text.chars().all(|c| {
        matches!(
            get_general_category(c),
            GeneralCategory::ConnectorPunctuation
                | GeneralCategory::DashPunctuation
                | GeneralCategory::OpenPunctuation
                | GeneralCategory::ClosePunctuation
                | GeneralCategory::InitialPunctuation
                | GeneralCategory::FinalPunctuation
                | GeneralCategory::OtherPunctuation
        )
    })
}

/// Mirrors `is_bracket`.
pub fn is_bracket(text: &str) -> bool {
    matches!(text, "(" | ")" | "[" | "]" | "{" | "}" | "<" | ">")
}

/// Mirrors `is_quote`.
pub fn is_quote(text: &str) -> bool {
    matches!(
        text,
        "\"" | "'"
            | "`"
            | "\u{00ab}" // «
            | "\u{00bb}" // »
            | "\u{2018}" // ‘
            | "\u{2019}" // ’
            | "\u{201a}" // ‚
            | "\u{201b}" // ‛
            | "\u{201c}" // “
            | "\u{201d}" // ”
            | "\u{201e}" // „
            | "\u{201f}" // ‟
            | "\u{2039}" // ‹
            | "\u{203a}" // ›
            | "\u{276e}" // ❮
            | "\u{276f}" // ❯
            | "''"
            | "``"
    )
}

/// Base `like_num` (mirrors `spacy.lang.lex_attrs.like_num`).
pub fn like_num(text: &str) -> bool {
    let mut text: &str = text;
    if text.starts_with(['+', '-', '±', '~']) {
        let mut chars = text.chars();
        chars.next();
        text = chars.as_str();
    }
    let text = text.replace([',', '.'], "");
    if py_isdigit(&text) {
        return true;
    }
    if text.matches('/').count() == 1 {
        let mut parts = text.splitn(2, '/');
        let num = parts.next().unwrap_or("");
        let denom = parts.next().unwrap_or("");
        if py_isdigit(num) && py_isdigit(denom) {
            return true;
        }
    }
    false
}

/// English number words (mirrors `spacy.lang.en.lex_attrs._num_words`).
const NUM_WORDS: [&str; 42] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
    "hundred",
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
    "quintillion",
    "sextillion",
    "septillion",
    "octillion",
    "nonillion",
    "decillion",
    "gajillion",
    "bazillion",
];

/// English ordinal words (mirrors `spacy.lang.en.lex_attrs._ordinal_words`).
const ORDINAL_WORDS: [&str; 41] = [
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
    "eleventh",
    "twelfth",
    "thirteenth",
    "fourteenth",
    "fifteenth",
    "sixteenth",
    "seventeenth",
    "eighteenth",
    "nineteenth",
    "twentieth",
    "thirtieth",
    "fortieth",
    "fiftieth",
    "sixtieth",
    "seventieth",
    "eightieth",
    "ninetieth",
    "hundredth",
    "thousandth",
    "millionth",
    "billionth",
    "trillionth",
    "quadrillionth",
    "quintillionth",
    "sextillionth",
    "septillionth",
    "octillionth",
    "nonillionth",
    "decillionth",
    "gajillionth",
    "bazillionth",
];

/// English `like_num` (mirrors `spacy.lang.en.lex_attrs.like_num`).
pub fn like_num_en(text: &str) -> bool {
    let mut text: &str = text;
    if text.starts_with(['+', '-', '±', '~']) {
        let mut chars = text.chars();
        chars.next();
        text = chars.as_str();
    }
    let text = text.replace([',', '.'], "");
    if py_isdigit(&text) {
        return true;
    }
    if text.matches('/').count() == 1 {
        let mut parts = text.splitn(2, '/');
        let num = parts.next().unwrap_or("");
        let denom = parts.next().unwrap_or("");
        if py_isdigit(num) && py_isdigit(denom) {
            return true;
        }
    }
    let text_lower = text.to_lowercase();
    if NUM_WORDS.contains(&text_lower.as_str()) {
        return true;
    }
    if ORDINAL_WORDS.contains(&text_lower.as_str()) {
        return true;
    }
    if (text_lower.ends_with("st")
        || text_lower.ends_with("nd")
        || text_lower.ends_with("rd")
        || text_lower.ends_with("th"))
        && text_lower.len() >= 2
        && py_isdigit(&text_lower[..text_lower.len() - 2])
    {
        return true;
    }
    false
}

static LIKE_EMAIL_RE: OnceLock<Regex> = OnceLock::new();

/// Mirrors `like_email` (`re.match`, i.e. anchored at the start).
pub fn like_email(text: &str) -> bool {
    let re = LIKE_EMAIL_RE.get_or_init(|| {
        Regex::new(r"^([a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+)").expect("like_email regex")
    });
    re_ok(re.is_match(text)).unwrap_or(false)
}

/// Top-level domains recognized by `like_url` (mirrors `_tlds`).
static TLDS: OnceLock<HashSet<&'static str>> = OnceLock::new();

fn tlds() -> &'static HashSet<&'static str> {
    TLDS.get_or_init(|| {
        "com|org|edu|gov|net|mil|aero|asia|biz|cat|coop|info|int|jobs|mobi|museum|\
         name|pro|tel|travel|xyz|icu|xxx|ac|ad|ae|af|ag|ai|al|am|an|ao|aq|ar|as|at|au|aw|\
         ax|az|ba|bb|bd|be|bf|bg|bh|bi|bj|bm|bn|bo|br|bs|bt|bv|bw|by|bz|ca|cc|cd|\
         cf|cg|ch|ci|ck|cl|cm|cn|co|cr|cs|cu|cv|cx|cy|cz|dd|de|dj|dk|dm|do|dz|ec|\
         ee|eg|eh|er|es|et|eu|fi|fj|fk|fm|fo|fr|ga|gb|gd|ge|gf|gg|gh|gi|gl|gm|gn|\
         gp|gq|gr|gs|gt|gu|gw|gy|hk|hm|hn|hr|ht|hu|id|ie|il|im|in|io|iq|ir|is|it|\
         je|jm|jo|jp|ke|kg|kh|ki|km|kn|kp|kr|kw|ky|kz|la|lb|lc|li|lk|lr|ls|lt|lu|\
         lv|ly|ma|mc|md|me|mg|mh|mk|ml|mm|mn|mo|mp|mq|mr|ms|mt|mu|mv|mw|mx|my|mz|\
         na|nc|ne|nf|ng|ni|nl|no|np|nr|nu|nz|om|pa|pe|pf|pg|ph|pk|pl|pm|pn|pr|ps|\
         pt|pw|py|qa|re|ro|rs|ru|rw|sa|sb|sc|sd|se|sg|sh|si|sj|sk|sl|sm|sn|so|sr|\
         ss|st|su|sv|sy|sz|tc|td|tf|tg|th|tj|tk|tl|tm|tn|to|tp|tr|tt|tv|tw|tz|ua|\
         ug|uk|us|uy|uz|va|vc|ve|vg|vi|vn|vu|wf|ws|ye|yt|za|zm|zw"
            .split('|')
            .collect()
    })
}

/// The `URL_MATCH` regex from `spacy.lang.tokenizer_exceptions`, extracted
/// from the live tokenizer (`data/tokenizer_patterns.json`).
pub(crate) fn url_match_regex() -> Option<&'static Regex> {
    static URL_RE: OnceLock<Option<Regex>> = OnceLock::new();
    URL_RE
        .get_or_init(|| {
            let patterns: serde_json::Value = serde_json::from_str(include_str!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/data/tokenizer_patterns.json"
            )))
            .expect("parse tokenizer_patterns.json");
            patterns["url_match"].as_str().map(|p| {
                // Strip Python's inline unicode flag, meaningless in Rust.
                let p = p.replace("(?u)", "");
                Regex::new(&p).expect("url_match regex")
            })
        })
        .as_ref()
}

/// Mirrors `like_url` exactly.
pub fn like_url(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    if text.starts_with("http://")
        || text.starts_with("https://")
        || (text.starts_with("www.") && text.chars().count() >= 5)
    {
        return true;
    }
    if text.starts_with('.') || text.ends_with('.') {
        return false;
    }
    if text.contains('@') {
        // prevent matches on e-mail addresses
        return false;
    }
    if !text.contains('.') {
        return false;
    }
    let after_last_dot = text.rsplit('.').next().unwrap_or("");
    let tld = after_last_dot.split(':').next().unwrap_or("");
    if tld.ends_with('/') {
        return true;
    }
    // Python `tld.isalpha()`: L* categories only (and false for "").
    if !tld.is_empty() && tld.chars().all(py_is_alpha_char) && tlds().contains(tld) {
        return true;
    }
    if let Some(re) = url_match_regex() {
        if re_ok(re.is_match(text)).unwrap_or(false) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_like_num_en() {
        assert!(like_num_en("10"));
        assert!(like_num_en("10.5"));
        assert!(like_num_en("10,000"));
        assert!(like_num_en("+3"));
        assert!(like_num_en("1/2"));
        assert!(like_num_en("one"));
        assert!(like_num_en("Twenty"));
        assert!(like_num_en("1st"));
        assert!(like_num_en("22nd"));
        assert!(like_num_en("third"));
        assert!(!like_num_en("3:56"));
        assert!(!like_num_en("man"));
    }

    #[test]
    fn test_is_punct() {
        assert!(is_punct("--"));
        assert!(is_punct(":"));
        assert!(is_punct("\""));
        assert!(!is_punct("a"));
        assert!(!is_punct("3:56"));
    }

    #[test]
    fn test_like_url() {
        assert!(like_url("http://example.com"));
        assert!(like_url("www.python.org"));
        assert!(like_url("example.com"));
        assert!(!like_url("user@example.com"));
        assert!(!like_url("moon"));
    }

    #[test]
    fn test_like_email() {
        assert!(like_email("user@example.com"));
        assert!(!like_email("example.com"));
    }

    /// Parity with CPython's str.isdigit / str.isalpha / str.isspace
    /// (verified against Python 3.13 by enumeration).
    #[test]
    fn test_python_str_class_parity() {
        // isdigit includes Numeric_Type=Digit chars (superscripts etc.).
        assert!(py_is_digit_char('\u{b2}')); // ²
        assert!(py_is_digit_char('\u{2460}')); // ①
        assert!(!py_is_digit_char('\u{2167}')); // Ⅷ (Nl): isdigit False
        assert!(like_num("\u{b2}"));
        // isalpha is L* only; circled letters (Other_Alphabetic) are not.
        assert!(py_is_alpha_char('a'));
        assert!(py_is_alpha_char('東'));
        assert!(!py_is_alpha_char('\u{24b6}')); // Ⓐ
        // isspace includes the C0 separators, unlike char::is_whitespace.
        assert!(py_is_space_char('\u{1c}'));
        assert!(py_is_space_char('\u{a0}'));
        assert!(!py_is_space_char('\u{200b}')); // ZWSP is not whitespace
    }
}
