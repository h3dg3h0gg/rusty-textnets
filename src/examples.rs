//! Example data for feature demonstrations (mirrors `textnets.examples`).

use indexmap::IndexMap;

/// Example dataset with newspaper headlines about the Apollo 11 landing
/// (mirrors `examples.moon_landing`).
pub fn moon_landing() -> IndexMap<String, String> {
    let mut m = IndexMap::new();
    m.insert(
        "The Guardian".to_string(),
        "3:56 am: Man Steps On to the Moon".to_string(),
    );
    m.insert(
        "New York Times".to_string(),
        "Men Walk on Moon -- Astronauts Land on Plain, Collect Rocks, Plant Flag".to_string(),
    );
    m.insert("Boston Globe".to_string(), "Man Walks on Moon".to_string());
    m.insert(
        "Houston Chronicle".to_string(),
        "Armstrong and Aldrich \"Take One Small Step for Man\" on the Moon".to_string(),
    );
    m.insert(
        "Washington Post".to_string(),
        "The Eagle Has Landed -- Two Men Walk on the Moon".to_string(),
    );
    m.insert(
        "Chicago Tribune".to_string(),
        "Giant Leap for Mankind -- Armstrong Takes 1st Step on Moon".to_string(),
    );
    m.insert(
        "Los Angeles Times".to_string(),
        "Walk on Moon -- That's One Small Step for Man, One Giant Leap for Mankind".to_string(),
    );
    m
}

/// Example dataset with statements by five major German parties on
/// digitization of higher education during the 2021 Bundestag election
/// (mirrors `examples.digitalisierung`).
///
/// The strings are byte-identical to the Python originals, including the
/// hard-wrap newline + 12-space indentation that Python's triple-quoted
/// source literals carry (textnets normalizes all whitespace to single
/// spaces before the NLP pipeline, so this only matters for raw document
/// fidelity, e.g. save/load round-trips compared against Python).
pub fn digitalisierung() -> IndexMap<String, String> {
    let mut m = IndexMap::new();
    m.insert(
        "cdu/csu".to_string(),
        concat!(
            "Mit der Bund-Länder-Vereinbarung „Innovation in der\n",
            "            Hochschullehre“ unterstützen CDU und CSU die qualitative\n",
            "            Verbesserung der Hochschullehre. Dazu soll die Entwicklung\n",
            "            innovativer Studien- und Lehrformate intensiv gefördert und die\n",
            "            Projektergebnisse über eine Plattform gebündelt und allen\n",
            "            Hochschulen für die Anwendung zugänglich gemacht werden. Gerade\n",
            "            auch die gesammelten Erfahrungen während der Corona-Pandemie sollen\n",
            "            dazu genutzt werden, Schwachstellen zu identifizieren und\n",
            "            Lösungsansätze zu erarbeiten. Darüber hinaus dienen die Mittel des\n",
            "            Zukunftsvertrags „Studium und Lehre stärken“ unter anderem auch der\n",
            "            Erweiterung digitaler Angebote in der Lehre ebenso wie dem Ausbau\n",
            "            der digitalen Infrastruktur an den Hochschulen. Außerdem\n",
            "            unterstützt das unionsgeführte Bundesministerium für Bildung und\n",
            "            Forschung das Hochschulforum Digitalisierung bis 2025 mit 15\n",
            "            Millionen Euro.",
        )
        .to_string(),
    );
    m.insert(
        "spd".to_string(),
        concat!(
            "Wir wollen eine Digitalisierungspauschale einführen, die\n",
            "            Hochschulen mit einem verlässlichen Mittelumfang bei der\n",
            "            Digitalisierung ihrer Infrastruktur entlang ihrer individuellen\n",
            "            Bedarfe unterstützt. Wir wollen die besondere Leistung der\n",
            "            Hochschulen in der Pandemie, bei Lehre, Studium und Forschung so\n",
            "            sichern, dass die guten Beispiele und gemachten Erfahrungen für die\n",
            "            Zukunft zum Tragen kommen.",
        )
        .to_string(),
    );
    m.insert(
        "fdp".to_string(),
        concat!(
            "Wir Freie Demokraten fordern eine Qualitätsoffensive für die\n",
            "            Hochschullehre mit der wir durch eine bundesweite Beratung\n",
            "            Hochschulen und Lehrende bei didaktischen, technischen,\n",
            "            datenschutz- und urheberrechtlichen Fragen zu digitaler Lehre\n",
            "            unterstützen. Das starre Kapazitätsrecht, das die Zahl der\n",
            "            bereitgestellten Studienplätze regelt, wollen wir grundlegend\n",
            "            reformieren, um Hochschulen mehr Investitionen in digitale\n",
            "            Lehrangebote, bessere Betreuungsquoten sowie berufs- und\n",
            "            lebensbegleitende Studienmodule zu ermöglichen. Um Hochschulen im\n",
            "            digitalen Zeitalter zu schützen, braucht es eine Nationale\n",
            "            Strategie für Cybersicherheit in der Wissenschaft. Die Fraktion der\n",
            "            Freien Demokraten im Deutschen Bundestag hat die Corona-Krise auch\n",
            "            als Chance gesehen, um ohnehin längst überfällige strukturelle\n",
            "            Innovationen im Hochschulbetrieb voranzutreiben (vgl.\n",
            "            „Corona-Sofortprogramm für eine digitale und flexible\n",
            "            Hochschullehre“ BT-Drs.-19/19121). Wir setzen uns zudem für die\n",
            "            Schaffung einer Bundeszentrale für digitale Bildung ein. Eine\n",
            "            wesentliche Aufgabe besteht darin, die digitale Transformation des\n",
            "            Bildungswesens zu stärken, mit besonderem Augenmerk auf digitaler\n",
            "            Didaktik und der Aus- sowie Fortbildung von Lehrenden aller\n",
            "            Bildungsinstitutionen zur Implementierung digitaler\n",
            "            Lernstrategien.",
        )
        .to_string(),
    );
    m.insert(
        "linke".to_string(),
        concat!(
            "DIE LINKE will für einen schnelleren Aus- und Aufbau\n",
            "            digitaler Infrastrukturen an den Hochschulen von Bund und Ländern\n",
            "            zusätzliche finanzielle Mittel durch einen Hochschuldigitalpakt zur\n",
            "            Verfügung stellen. Statt Leuchtturmprojekten braucht es eine\n",
            "            bundesweite Digitalisierungsoffensive an den Hochschulen. Doch\n",
            "            Technik allein macht noch keine gute Onlinelehre. Lehrenden muss\n",
            "            der Zugang zu Fort- und Weiterbildung für digitale Lehr- und\n",
            "            Lernangebote erleichtert werden.",
        )
        .to_string(),
    );
    m.insert(
        "gruene".to_string(),
        concat!(
            "Wir GRÜNE wollen an Hochschulen eine nachhaltige,\n",
            "            klimagerechte und barrierefreie Modernisierung ermöglichen, die\n",
            "            auch digitale Infrastruktur und IT-Sicherheit mit einschließt. Wir\n",
            "            werden sie dabei unterstützen, neue Lösungen für den Klimaschutz zu\n",
            "            entwickeln und als Reallabore Ideen für Klimaneutralität praktisch\n",
            "            vor Ort zu erproben. Wir werden über eine Digitalisierungspauschale\n",
            "            die IT-Infrastruktur an Hochschulen stärken und die\n",
            "            IT-Barrierefreiheit einfordern, Aus- und Weiterbildung der\n",
            "            Lehrenden ausbauen und digitale Beratungs- und Betreuungsangebote\n",
            "            für Studierende ausweiten. Der Zugang zu Forschungs- und\n",
            "            Bildungsdaten soll erleichtert und FAIR Data das Grundprinzip\n",
            "            werden. Wir wollen zudem Open Access bei Publikationen zum Standard\n",
            "            erklären und als wissenschaftliche Leitidee stärker fördern und\n",
            "            zusammen mit der Wissenschaft vorantreiben. Die dadurch anstehende\n",
            "            Reform der Finanzierung wissenschaftlicher Publikationen darf nicht\n",
            "            zu Lasten der Forscher*innen oder ihrer Einrichtungen gehen.",
        )
        .to_string(),
    );
    m
}

/// Build a [`Corpus`](crate::Corpus) from the moon-landing example data.
pub fn moon_landing_corpus() -> crate::Corpus {
    // The example data is English regardless of the global `params().lang`,
    // so pin the language explicitly: the bundled `en_core_web_sm` model
    // always loads, which keeps this constructor panic-free even when the
    // global configuration selects an unavailable model.
    crate::Corpus::from_dict(moon_landing(), Some("en_core_web_sm"))
        .expect("bundled example corpus is non-empty English data")
}
