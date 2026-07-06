//! Pre-refactor safety net for the neural tagger and parser kernels.
//!
//! The tok2vec CNN + tagger head ([`tagger_nn`](rusty_textnets::lang::tagger_nn))
//! and the projection + `PrecomputableAffine` + greedy transition decode
//! ([`parser`](rusty_textnets::lang::parser)) are, at the time of writing,
//! naive scalar loops. A follow-up refactor will replace them with nalgebra
//! GEMMs. GEMM re-associates the summation order, so bit-identical output is
//! not expected; what *must* stay stable is the observable behaviour:
//!
//!  - the argmax tag per token (a GEMM must not flip any decision),
//!  - the tagger logits (within a tolerance that leaves headroom for the
//!    reassociation), and
//!  - the parser heads and dependency labels per token (exact).
//!
//! [`nn_golden_guard`] is the normal guard test. [`regenerate`] (ignored)
//! rebuilds `tests/nn_golden_guard.json` from the *current* implementation;
//! run it once with `cargo test --test nn_refactor_guard -- --ignored`
//! before the refactor, then leave it alone. The guard must pass trivially
//! against the code that generated the fixture.

use rusty_textnets::lang::{Doc, Nlp, features, tagger_nn};
use serde_json::Value;

/// Number of leading tokens (in corpus order) for which the fixture keeps
/// full per-token logit vectors. Argmax tag, head and dep are stored for
/// *every* token; logits — the bulky part — only for this prefix, to cap
/// the fixture size.
const LOGIT_BUDGET: usize = 1500;

/// Relative tolerance for the stored-vs-fresh logit comparison. GEMM
/// reassociation perturbs the low-order bits; `6`-significant-digit fixture
/// rounding sits comfortably inside this band.
fn logit_tol(want: f64) -> f64 {
    2e-3 * want.abs().max(1.0)
}

/// A deterministic corpus of varied English documents: declaratives,
/// questions, quotes, numbers, dates, URLs, emails, abbreviations,
/// hyphenated compounds, parentheticals, and long multi-clause sentences.
/// Roughly 3k+ tokens in total — enough to triple the existing spaCy-parity
/// coverage while keeping the debug-build guard under ~30 seconds.
const CORPUS: &[&str] = &[
    "The quick brown fox jumps over the lazy dog while the sun sets slowly behind the distant hills, and nobody seems to notice how quiet the evening has become. A single lamp flickered in the farmhouse window. Somewhere beyond the treeline, an owl called out twice and then fell silent again. By ten o'clock the road was empty, and only the wind moved through the tall, dry grass.",
    "Dr. Smith asked, \"Have you finished reading the quarterly report yet?\" She seemed genuinely worried about the deadline, which had already been extended twice. \"If we miss it a third time,\" she added quietly, \"the board will lose whatever patience it has left, and I honestly cannot blame them.\" I promised her a draft by Thursday, though I had barely started chapter three.",
    "Our team shipped version 3.14 on January 5, 2021, and the detailed release notes are posted at https://example.com/releases for anyone who wants to read them. Early adopters praised the redesigned dashboard. A handful complained that the migration script, though well-documented, ran painfully slowly on older hardware. We plan a follow-up patch, numbered 3.14.1, sometime next month.",
    "Please email the signed contract to legal.department@example.org before Friday; otherwise, the offer expires and we will have to start the negotiation over again. I have attached the revised terms as a PDF. Read section 4 carefully, because the indemnification clause changed substantially since the last draft. If anything looks wrong, call me directly rather than replying to the whole thread.",
    "It was, to put it mildly, a state-of-the-art solution (though far from cheap), and the well-known critics who reviewed it could hardly contain their enthusiasm. One reviewer called it \"a genuine leap forward.\" Another, more cautious, warned that the steep learning curve might frustrate less technical users at first. Sales, however, doubled within the first quarter, silencing most of the early doubts.",
    "Why did the committee reject the proposal after spending three months reviewing it? Nobody in the room could give a straight answer, and the silence was telling. Perhaps the budget simply frightened them; perhaps the timing was wrong. Either way, the researchers went home discouraged, clutching their unopened folders. They would resubmit in the spring, but the momentum was already gone.",
    "The recipe calls for 2 cups of flour, 1.5 teaspoons of salt, and roughly 250 grams of butter, but you can substitute margarine if that is what you have on hand. Chill the dough for at least an hour before rolling. Otherwise it sticks to everything, and the cookies spread far too thin in the oven. Trust me: I learned that lesson the hard, sticky way one December afternoon.",
    "\"I never said that,\" he insisted, folding his arms. \"You must have misheard me, because I would never agree to such an absurd and expensive arrangement.\" His lawyer, sitting beside him, winced visibly. The recording, played moments later for the jury, told a rather different and far less flattering story. By the time it ended, even his own supporters had stopped meeting his eyes.",
    "According to the U.S. Census Bureau, the population grew by 7.4% between 2010 and 2020, e.g. in cities like Austin, Denver, and Seattle, where growth was fastest. Housing prices, unsurprisingly, followed the same steep curve. Long-time residents worried aloud that they could no longer afford the neighborhoods they grew up in. City planners promised solutions, but construction lagged far behind demand.",
    "She wondered whether the train, which was already forty minutes late, would arrive before midnight, or whether she would be stranded at the station until morning. The platform was nearly deserted. A lone vending machine hummed against the far wall, and the departure board stubbornly refused to update. She pulled her coat tighter, checked her phone again, and resigned herself to waiting.",
    "The professor, Dr. Elena Vasquez, published her findings in Nature on March 3rd; the paper, co-authored with two graduate students, quickly became widely cited. Within weeks, three separate labs had reproduced the result. Critics who once dismissed the hypothesis now scrambled, somewhat awkwardly, to revise their own textbooks. Vasquez, for her part, simply smiled and returned to the laboratory.",
    "Turn left at the second intersection, drive past the old red-brick library, and you will find the museum on your right, directly opposite the crowded farmers' market. Parking is scarce on Saturdays. If the lot is full, locals suggest the side street behind the bakery, where meters are cheaper and rarely enforced. Bring cash, because the little ticket machine at the entrance still refuses cards.",
    "Investors reacted nervously when the company announced a $4.2 billion loss, and the stock, once trading near $180, plunged nearly 30% within a single afternoon. Analysts scrambled to downgrade their ratings. By closing bell, the chief executive had issued a terse statement promising, vaguely, to restructure operations. Nobody, least of all the employees, found the promise especially reassuring.",
    "Could you clarify, i.e. in plain terms, exactly what the warranty covers and what it excludes, because the fine print on page 12 is genuinely impossible to parse? A customer should not need a law degree to understand a refund policy. If accidental damage is not covered, the brochure ought to say so plainly. Until then, I am reluctant to spend another dollar on the extended plan.",
    "The children built an enormous sandcastle near the shore, decorated it with seashells and bits of driftwood, and watched anxiously as the incoming tide crept closer. For a while their moat held. Then a single large wave surged over the walls, and the whole structure collapsed into wet, shapeless mounds. Undeterred, they laughed, grabbed their buckets, and started building all over again.",
    "Mr. Thompson, the newly appointed director, promised sweeping reforms; critics, however, argued that his ambitious plans were vague, underfunded, and poorly timed. \"We have heard grand speeches before,\" one veteran employee muttered. Still, a few younger staff members dared, cautiously, to feel a little hopeful. The next six months, everyone agreed, would reveal whose instincts were right.",
    "After the storm passed, the volunteers, exhausted but determined, cleared fallen branches from the road, checked on their elderly neighbors, and restored the power lines. By nightfall, most of the town had electricity again. The mayor thanked them publicly, though everyone knew the hardest cleanup still lay ahead. Insurance adjusters would arrive in the morning, clipboards and skepticism in hand.",
    "\"Is this seat taken?\" she asked politely, gesturing toward the empty chair. The stranger smiled, shook his head, and moved his coat so that she could sit down. They talked for the entire two-hour flight, about books, distant cities, and, eventually, the odd coincidence that they shared a birthday. When the plane landed, they exchanged numbers, half-certain they would never actually call.",
    "The startup, founded in a cramped garage back in 2015, now employs over 300 people and operates offices in London, Tokyo, and San Francisco, growing every quarter. Its founders still eat lunch with the interns. That culture, they insist, is precisely what keeps the best engineers from drifting to bigger rivals. Whether it survives the next funding round, of course, remains to be seen.",
    "Remember to back up your files before installing the update; several users reported that version 2.0.1 corrupted their settings and, in a few cases, deleted documents. The developers apologized and pulled the release within hours. A patched build, numbered 2.0.2, arrived the next morning and quietly fixed the problem. Still, the incident cost the company weeks of hard-won goodwill.",
    "Although the hike was long and the trail was steep, the breathtaking view from the summit — snow-capped peaks stretching to the horizon — made every step worthwhile. We ate our sandwiches in silence. Below us, clouds drifted through the valley like slow rivers, and nobody wanted to begin the descent. Eventually the cold wind decided for us, and we shouldered our packs.",
    "The jury deliberated for nine hours before reaching a unanimous verdict, and when the foreman finally stood to read it aloud, the entire courtroom fell completely silent. The defendant closed his eyes. His mother, seated in the third row, gripped the railing so tightly that her knuckles turned white. Outside, reporters were already drafting headlines they could not yet confirm.",
    "Bananas, apples, and oranges were on sale at the corner store, so I bought a dozen of each, figuring the kids would devour them within a week, maybe sooner. By Wednesday the bananas were gone. By Friday, somewhat to my surprise, only a lonely bruised apple remained in the bowl. I suppose I should stop underestimating exactly how much three growing teenagers can eat.",
    "He argued, rather convincingly, that renewable energy is not merely an environmental necessity but also, in the long run, a genuinely sound economic investment for nations. Solar costs, he noted, had fallen by nearly 90% in a decade. The skeptics in the audience listened, arms folded, but visibly less certain. When the applause finally came, even a few of them, reluctantly, joined in.",
    "The ancient manuscript, discovered in a sealed clay jar near the Dead Sea, contained fragments of text that scholars have been struggling to translate for decades now. Each line seemed to raise two new questions. Was it a legal record, a prayer, or something stranger that we have simply forgotten how to read? The debate, spirited and unresolved, shows no sign of ending soon.",
    "When will the next shipment arrive, and can you guarantee that the fragile components — the sensors especially — will be packed carefully enough to survive transit? The last delivery arrived cracked. We cannot afford another delay, so please confirm the tracking number and the insurance details by tomorrow afternoon. Our production line, quite literally, is waiting on your reply.",
    "Despite the rain, the concert went ahead as planned; thousands of fans, wrapped in ponchos and clutching umbrellas, sang along to every single song until well past midnight. The band played two encores. When the final chord faded, the soaked, exhausted crowd erupted into the loudest cheer of the entire night. Somehow the miserable weather had made the whole evening unforgettable.",
    "The software update, released quietly on a Tuesday, introduced dark mode, fixed 47 bugs, and, much to everyone's relief, finally improved the sluggish search feature. Reviewers were pleasantly surprised. One popular blog called it \"the release we should have gotten a year ago,\" and, honestly, few disagreed. Downloads spiked overnight, and the support queue, for once, actually shrank.",
    "\"We can't afford to wait any longer,\" the mayor declared during the press conference. \"Every day of delay costs this city money, jobs, and, frankly, public trust.\" Reporters shouted questions over one another. She raised a hand, waited for quiet, and then laid out the plan in careful, deliberate detail. By the end, even her sharpest critics were, grudgingly, taking notes.",
    "The old lighthouse, abandoned since 1978, still stands defiantly on the rocky cliff, its weathered walls a silent testament to the countless storms it has endured. Tourists rarely climb the winding stairs anymore. Yet on foggy nights, older fishermen swear they can still see a faint glow near the top. Whether it is memory, moonlight, or something else, none of them will say.",
    "Combine the ingredients slowly, whisking constantly to avoid lumps, then pour the batter into a greased pan and bake at 350 degrees for approximately forty-five minutes. Insert a toothpick to test doneness. If it comes out clean, let the cake cool completely before you even think about adding the frosting. Rushing that final step, as I once did, ends in a sad, sliding mess.",
    "The negotiations dragged on for weeks, but eventually both sides agreed to a compromise that, while satisfying no one entirely, at least prevented a costly and bitter strike. Workers kept their pensions. Management, in exchange, won the scheduling flexibility it wanted, and the factory reopened the following Monday. The mediator, quietly relieved, caught the first available flight back home.",
    "Curiously, the museum's most popular exhibit is not the famous painting everyone travels to see, but a small, unassuming pocket watch that once belonged to a forgotten inventor. Visitors linger at its case for ages. The engraved inscription, barely legible now, hints at a love story no historian has ever confirmed. Perhaps that lingering mystery, more than the object itself, is the real attraction.",
    "How on earth did they manage to build such a massive bridge in under two years, across a river that floods every spring and through terrain that engineers had called impassable? The answer, apparently, was relentless planning. Crews worked in shifts around the clock, and, remarkably, not a single deadline slipped. When the ribbon was finally cut, even the skeptics quietly applauded.",
    "The report concluded, somewhat ominously, that without immediate and coordinated action, the region's water supply — already strained — could reach a critical shortage by 2035. Officials promised to study the matter. Environmental groups, weary of promises, demanded binding targets and a published timeline instead of another committee. The two sides, predictably, left the meeting no closer to agreement.",
    "She packed her suitcase, double-checked her passport and boarding pass, hailed a taxi to the airport, and, with a mix of excitement and dread, boarded the flight to Reykjavik. She had never traveled alone before. As the plane climbed above the clouds, that old familiar fear slowly gave way to something like joy. For the first time in years, she had absolutely no idea what came next.",
    "The conference, originally scheduled for April 12-14, was postponed until autumn after the keynote speaker, Prof. Amara Okonkwo, fell ill. Registered attendees received full refunds within 48 hours. Organizers, e.g. the events team at contact@symposium.io, worked late into the night rebooking the venue. \"We are heartbroken,\" the chair wrote, \"but your health matters more than any deadline.\" The rescheduled dates will be announced on the website soon.",
    "Was it really necessary, the auditor wondered, to spend $312,000 on a single quarter's travel? The receipts told a messy, contradictory story. Some flights were booked twice; others, oddly, had no corresponding meetings at all. When she flagged the discrepancy, the department head grew defensive and, frankly, evasive. The investigation, which everyone had hoped to avoid, now looked all but certain.",
    "First, preheat the oven to 425 degrees; second, toss the vegetables — carrots, parsnips, and red onions — with two tablespoons of olive oil; third, roast for 25 minutes, stirring once halfway through. Season generously with salt and pepper. A squeeze of lemon at the end brightens everything up. Serve immediately, because roasted vegetables, sadly, wait for no one.",
    "The museum's new wing, funded by a $50 million donation from an anonymous benefactor, opens to the public on September 30th. It houses over 4,000 artifacts, including a Bronze Age helmet and a set of medieval manuscripts. Admission remains free on the first Sunday of every month. \"Art belongs to everyone,\" the curator insisted during Tuesday's preview, \"not merely to those who can afford a ticket.\" Reservations, however, are strongly encouraged.",
];

/// Fine-grained tagger labels, in the model's own index order (read from
/// the exported manifest — the same file the model loads). Used to turn a
/// fresh-logits argmax back into a tag string.
fn labels() -> &'static Vec<String> {
    static L: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        let manifest: Value = serde_json::from_str(include_str!("../data/tagger_manifest.json"))
            .expect("parse tagger_manifest.json");
        manifest["tagger_labels"]
            .as_array()
            .expect("tagger_labels")
            .iter()
            .map(|v| v.as_str().unwrap().to_string())
            .collect()
    })
}

/// First-maximum argmax, matching `predict_from_hidden`'s numpy-like tie
/// break (a strictly greater score wins; equal scores keep the earlier
/// index).
fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > best_score {
            best_score = x;
            best = i;
        }
    }
    best
}

/// The six-column feature rows the tagger consumes, extracted from a
/// processed document exactly as `Nlp::process` does internally.
fn feature_rows(doc: &Doc) -> Vec<[u64; features::N_FEATURES]> {
    doc.tokens
        .iter()
        .map(|t| features::token_features(&t.text, Some(t.norm.as_str()), t.trailing_space))
        .collect()
}

/// Round to six significant decimal digits (returned as `f64` for JSON).
fn round_sig6(x: f32) -> f64 {
    let x = x as f64;
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let digits = 6.0 - x.abs().log10().floor() - 1.0;
    let factor = 10f64.powf(digits);
    (x * factor).round() / factor
}

fn golden() -> &'static Value {
    static G: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    G.get_or_init(|| {
        serde_json::from_str(include_str!("nn_golden_guard.json")).expect("parse nn_golden_guard")
    })
}

/// Regenerate `tests/nn_golden_guard.json` from the CURRENT implementation.
///
/// Ignored by default; run once before the GEMM refactor with:
/// `cargo test --test nn_refactor_guard -- --ignored`.
#[test]
#[ignore = "regenerates tests/nn_golden_guard.json; run with --ignored"]
fn regenerate() {
    let nlp = Nlp::load("en_core_web_sm").unwrap();
    let tagger = tagger_nn::model();

    let mut docs: Vec<Value> = Vec::with_capacity(CORPUS.len());
    let mut global_tok = 0usize;
    let mut tokens_with_logits = 0usize;

    for &text in CORPUS {
        let doc = nlp.process(text);
        let feats = feature_rows(&doc);
        let scores = tagger.scores(&feats);
        assert_eq!(scores.len(), doc.tokens.len());

        let mut tags: Vec<Value> = Vec::with_capacity(doc.tokens.len());
        let mut heads: Vec<Value> = Vec::with_capacity(doc.tokens.len());
        let mut deps: Vec<Value> = Vec::with_capacity(doc.tokens.len());
        let mut logits: Vec<Value> = Vec::with_capacity(doc.tokens.len());

        for (tok, row) in doc.tokens.iter().zip(&scores) {
            tags.push(Value::from(tok.tag.clone()));
            heads.push(Value::from(tok.head as u64));
            deps.push(Value::from(tok.dep.clone()));
            if global_tok < LOGIT_BUDGET {
                let rounded: Vec<Value> = row.iter().map(|&s| Value::from(round_sig6(s))).collect();
                logits.push(Value::Array(rounded));
                tokens_with_logits += 1;
            } else {
                logits.push(Value::Null);
            }
            global_tok += 1;
        }

        let mut obj = serde_json::Map::new();
        obj.insert("text".into(), Value::from(text));
        obj.insert("tags".into(), Value::Array(tags));
        obj.insert("heads".into(), Value::Array(heads));
        obj.insert("deps".into(), Value::Array(deps));
        obj.insert("logits".into(), Value::Array(logits));
        docs.push(Value::Object(obj));
    }

    let mut top = serde_json::Map::new();
    top.insert("n_docs".into(), Value::from(docs.len() as u64));
    top.insert("total_tokens".into(), Value::from(global_tok as u64));
    top.insert(
        "tokens_with_logits".into(),
        Value::from(tokens_with_logits as u64),
    );
    top.insert("n_labels".into(), Value::from(labels().len() as u64));
    top.insert("docs".into(), Value::Array(docs));
    let out = Value::Object(top);

    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/nn_golden_guard.json");
    std::fs::write(path, serde_json::to_string(&out).unwrap()).expect("write fixture");
    eprintln!(
        "wrote {path}: {} docs, {global_tok} tokens, {tokens_with_logits} with logits",
        CORPUS.len()
    );
}

/// The guard: fresh output from the current model must match the fixture.
#[test]
fn nn_refactor_guard() {
    let golden = golden();
    let docs = golden["docs"].as_array().expect("docs");
    assert_eq!(
        docs.len(),
        CORPUS.len(),
        "fixture doc count differs from CORPUS; regenerate the fixture"
    );

    let nlp = Nlp::load("en_core_web_sm").unwrap();
    let tagger = tagger_nn::model();
    let labels = labels();

    let mut checked_logit_tokens = 0usize;
    for (gd, &text) in docs.iter().zip(CORPUS) {
        assert_eq!(
            gd["text"].as_str().unwrap(),
            text,
            "fixture text drifted from CORPUS; regenerate the fixture"
        );
        let doc = nlp.process(text);
        let feats = feature_rows(&doc);
        let scores = tagger.scores(&feats);

        let g_tags = gd["tags"].as_array().unwrap();
        let g_heads = gd["heads"].as_array().unwrap();
        let g_deps = gd["deps"].as_array().unwrap();
        let g_logits = gd["logits"].as_array().unwrap();
        assert_eq!(doc.tokens.len(), g_tags.len(), "token count for: {text}");

        for (i, (tok, row)) in doc.tokens.iter().zip(&scores).enumerate() {
            // (a) Argmax tag from FRESH logits, mapped back to a tag string.
            let fresh_tag = labels[argmax(row)].as_str();
            // The model's own tag (fresh encode + argmax) must agree with
            // the argmax we just computed off `scores` — catches a refactor
            // that desynchronizes `scores` from `predict`.
            assert_eq!(
                tok.tag, fresh_tag,
                "token '{}' (#{i}): model tag vs scores-argmax in: {text}",
                tok.text
            );
            // ...and both must equal the stored argmax tag (exact).
            assert_eq!(
                fresh_tag,
                g_tags[i].as_str().unwrap(),
                "token '{}' (#{i}): argmax tag drift in: {text}",
                tok.text
            );

            // (b) Parser head and dep label, exact.
            assert_eq!(
                tok.head,
                g_heads[i].as_u64().unwrap() as usize,
                "token '{}' (#{i}): head drift in: {text}",
                tok.text
            );
            assert_eq!(
                tok.dep,
                g_deps[i].as_str().unwrap(),
                "token '{}' (#{i}): dep drift in: {text}",
                tok.text
            );

            // (c) Stored logits within tolerance (prefix only).
            if let Some(want_row) = g_logits[i].as_array() {
                assert_eq!(
                    want_row.len(),
                    row.len(),
                    "token '{}' (#{i}): logit width in: {text}",
                    tok.text
                );
                for (j, (want_v, &got)) in want_row.iter().zip(row).enumerate() {
                    let want = want_v.as_f64().unwrap();
                    let got = got as f64;
                    assert!(
                        (got - want).abs() <= logit_tol(want),
                        "logit[{j}] for token '{}' (#{i}): got {got}, want {want} \
                         (|Δ|={:.3e} > tol={:.3e}) in: {text}",
                        tok.text,
                        (got - want).abs(),
                        logit_tol(want),
                    );
                }
                checked_logit_tokens += 1;
            }
        }
    }
    // Sanity: the fixture actually exercised the logit path.
    assert!(
        checked_logit_tokens >= 1000,
        "expected the fixture to store logits for many tokens, got {checked_logit_tokens}"
    );
}
