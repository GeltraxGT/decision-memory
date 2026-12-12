/* Decision Memory — client-side extractive retrieval.
 *
 * Vanilla JS, no external resources, no LLM, no network call beyond fetching
 * the static decision index. Retrieval mirrors the shared contract semantics:
 * lowercase alphanumeric tokeniser, stopword removal, light suffix stemming,
 * field weights (title x3, decision x2, rationale/evidence x1), hybrid
 * BM25 + TF-IDF cosine, normalised and summed, with a relevance floor below
 * which the honest answer is "no record".
 *
 * All index data is injected with textContent / createElement only — never
 * via HTML string injection — so decision text cannot inject markup.
 * Source links are only rendered when they point at github.com.
 */
(function () {
  "use strict";

  var INDEX_PATHS = ["../data/index.json", "./data/index.json"];
  var MAX_ANSWERS = 5;
  var RELEVANCE_FLOOR = 0.22; // combined score is 0..1; below this: no record
  var RELATIVE_CUTOFF = 0.35; // drop tail answers far weaker than the best
  var FIELD_WEIGHTS = { title: 3, decision: 2, rationale: 1, evidence: 1 };
  var BM25_K1 = 1.2;
  var BM25_B = 0.75;
  var GITHUB_PREFIX = "https://github.com/";

  var STOPWORDS = {};
  (
    "a an the and or but if then else when while of at by for with about " +
    "against between into through during before after above below to from " +
    "up down in out on off over under again further once here there all any " +
    "both each few more most other some such only own same so than too very " +
    "can will just should now i me my we our you your he him his she her it " +
    "its they them their what which who whom why how is are was were be been " +
    "being have has had having do does did doing would could shall may might " +
    "must as this that these those am an " +
    /* Domain stopwords: every record here is a decision, so these terms
       carry no discriminating signal ("What was decided about licences?"
       should rank on "licences", not on "decided"). */
    "decision decisions decided decide"
  )
    .split(/\s+/)
    .forEach(function (word) {
      STOPWORDS[word] = true;
    });

  /* Post-stem synonyms so spelling variants of the same concept meet. */
  var SYNONYMS = { licenc: "licens", decision: "decid" };

  function stem(word) {
    var w = word;
    if (w.length <= 3) return w;
    if (/ies$/.test(w) && w.length > 4) {
      w = w.slice(0, -3) + "y";
    } else if (/ing$/.test(w) && w.length > 5) {
      w = undouble(w.slice(0, -3));
    } else if (/ed$/.test(w) && w.length > 4) {
      w = undouble(w.slice(0, -2));
    } else if (/ly$/.test(w) && w.length > 4) {
      w = w.slice(0, -2);
    } else if (/(s|x|z|ch|sh)es$/.test(w) && w.length > 4) {
      /* classes -> class, boxes -> box; but games -> game via the s rule,
         so singular and plural meet. */
      w = w.slice(0, -2);
    } else if (/s$/.test(w) && !/ss$/.test(w) && w.length > 3) {
      w = w.slice(0, -1);
    }
    if (/e$/.test(w) && w.length > 4) w = w.slice(0, -1);
    return SYNONYMS[w] || w;
  }

  function undouble(w) {
    if (w.length > 3 && w[w.length - 1] === w[w.length - 2]) {
      return w.slice(0, -1);
    }
    return w;
  }

  function tokenise(text) {
    if (!text) return [];
    var raw = String(text).toLowerCase().match(/[a-z0-9]+/g) || [];
    var tokens = [];
    raw.forEach(function (word) {
      if (word.length < 2) return;
      if (STOPWORDS[word]) return;
      tokens.push(stem(word));
    });
    return tokens;
  }

  /* ---------------- retrieval index ---------------- */

  function buildIndex(decisions) {
    var docs = decisions.map(function (decision) {
      var tf = new Map();
      var length = 0;
      function addField(text, weight) {
        tokenise(text).forEach(function (term) {
          tf.set(term, (tf.get(term) || 0) + weight);
          length += weight;
        });
      }
      addField(decision.title, FIELD_WEIGHTS.title);
      addField(decision.decision, FIELD_WEIGHTS.decision);
      addField(decision.rationale, FIELD_WEIGHTS.rationale);
      (decision.evidence || []).forEach(function (item) {
        if (item) addField(item.quote, FIELD_WEIGHTS.evidence);
      });
      return { decision: decision, tf: tf, length: length, norm: 0 };
    });

    var df = new Map();
    docs.forEach(function (doc) {
      doc.tf.forEach(function (_count, term) {
        df.set(term, (df.get(term) || 0) + 1);
      });
    });

    var n = docs.length;
    var avgLength =
      n === 0
        ? 0
        : docs.reduce(function (sum, doc) {
            return sum + doc.length;
          }, 0) / n;

    function idfBm25(term) {
      var d = df.get(term) || 0;
      return Math.log(1 + (n - d + 0.5) / (d + 0.5));
    }
    function idfTfidf(term) {
      var d = df.get(term) || 0;
      return Math.log(1 + n / (1 + d)) + 1;
    }

    docs.forEach(function (doc) {
      var sum = 0;
      doc.tf.forEach(function (count, term) {
        var value = (1 + Math.log(count)) * idfTfidf(term);
        sum += value * value;
      });
      doc.norm = Math.sqrt(sum);
    });

    return {
      docs: docs,
      avgLength: avgLength || 1,
      idfBm25: idfBm25,
      idfTfidf: idfTfidf,
    };
  }

  function search(index, query) {
    var queryTokens = tokenise(query);
    var queryTf = new Map();
    queryTokens.forEach(function (term) {
      queryTf.set(term, (queryTf.get(term) || 0) + 1);
    });

    var queryNorm = 0;
    queryTf.forEach(function (count, term) {
      var value = (1 + Math.log(count)) * index.idfTfidf(term);
      queryNorm += value * value;
    });
    queryNorm = Math.sqrt(queryNorm);

    var scored = index.docs.map(function (doc) {
      var bm25 = 0;
      var dot = 0;
      queryTf.forEach(function (qCount, term) {
        var tf = doc.tf.get(term) || 0;
        if (tf === 0) return;
        var denom =
          tf +
          BM25_K1 *
            (1 - BM25_B + (BM25_B * doc.length) / index.avgLength);
        bm25 += index.idfBm25(term) * ((tf * (BM25_K1 + 1)) / denom);
        dot +=
          (1 + Math.log(tf)) *
          index.idfTfidf(term) *
          ((1 + Math.log(qCount)) * index.idfTfidf(term));
      });
      var cosine =
        doc.norm > 0 && queryNorm > 0 ? dot / (doc.norm * queryNorm) : 0;
      /* Normalise BM25 into 0..1 with a saturating squash (so the relevance
         floor stays meaningful even for the top hit), then average with the
         cosine: combined score is 0..1. */
      var bm25Normalised = bm25 / (bm25 + 2);
      var score = 0.5 * bm25Normalised + 0.5 * cosine;
      return { decision: doc.decision, score: score, bm25: bm25, cosine: cosine };
    });

    scored.sort(function (a, b) {
      if (b.score !== a.score) return b.score - a.score;
      var da = a.decision.date || "";
      var db = b.decision.date || "";
      if (da !== db) return da < db ? 1 : -1;
      return String(a.decision.title || "").localeCompare(
        String(b.decision.title || "")
      );
    });

    var aboveFloor = scored.filter(function (hit) {
      return hit.score >= RELEVANCE_FLOOR;
    });
    var answers = [];
    if (aboveFloor.length > 0) {
      var cutoff = Math.max(RELEVANCE_FLOOR, aboveFloor[0].score * RELATIVE_CUTOFF);
      answers = aboveFloor
        .filter(function (hit) {
          return hit.score >= cutoff;
        })
        .slice(0, MAX_ANSWERS);
    }

    return {
      queryTokens: queryTokens,
      answers: answers,
      closest: scored
        .filter(function (hit) {
          return hit.score > 0;
        })
        .slice(0, 3),
    };
  }

  /* ---------------- DOM helpers (textContent only) ---------------- */

  function el(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function safeGithubUrl(url) {
    if (typeof url === "string" && url.indexOf(GITHUB_PREFIX) === 0) {
      return url;
    }
    return null;
  }

  function sourceLink(url, label) {
    var safe = safeGithubUrl(url);
    if (!safe) return null;
    var link = el("a", null, label);
    link.href = safe;
    link.rel = "noopener noreferrer";
    return link;
  }

  var MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
  ];
  var MONTHS_SHORT = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
  ];

  function parseDate(value) {
    if (!value) return null;
    var match = String(value).match(/^(\d{4})-(\d{2})-(\d{2})/);
    if (!match) return null;
    var month = parseInt(match[2], 10);
    if (month < 1 || month > 12) return null;
    return {
      year: match[1],
      month: month,
      day: parseInt(match[3], 10),
      key: match[1] + "-" + match[2],
      sortKey: match[0],
    };
  }

  function formatDate(value) {
    var parsed = parseDate(value);
    if (!parsed) return value ? String(value) : "Date not recorded";
    return parsed.day + " " + MONTHS_SHORT[parsed.month - 1] + " " + parsed.year;
  }

  function scoreLabel(score) {
    if (score >= 0.55) return "Strong match";
    if (score >= 0.35) return "Good match";
    return "Weak match";
  }

  /* Shared body of an answer card and an expanded timeline entry:
     decision, rationale, alternatives, evidence quotes, tags. */
  function renderDecisionBody(container, decision) {
    if (decision.decision) {
      container.appendChild(el("p", "card-decision", decision.decision));
    }

    if (decision.rationale) {
      container.appendChild(el("p", "card-section-label", "Rationale"));
      container.appendChild(el("p", null, decision.rationale));
    }

    var alternatives = (decision.alternatives || []).filter(Boolean);
    if (alternatives.length > 0) {
      container.appendChild(
        el("p", "card-section-label", "Alternatives considered")
      );
      var list = el("ul", "alternatives");
      alternatives.forEach(function (alt) {
        list.appendChild(el("li", null, alt));
      });
      container.appendChild(list);
    }

    var evidence = (decision.evidence || []).filter(function (item) {
      return item && item.quote;
    });
    if (evidence.length > 0) {
      container.appendChild(el("p", "card-section-label", "Evidence"));
      evidence.forEach(function (item) {
        var figure = el("figure", "evidence");
        figure.appendChild(el("blockquote", null, "“" + item.quote + "”"));
        var caption = el("figcaption");
        var typeLabel = item.type ? String(item.type) : "source";
        caption.appendChild(
          document.createTextNode("Quoted from " + typeLabel + " · ")
        );
        var link = sourceLink(item.url, "View source on GitHub");
        if (link) {
          caption.appendChild(link);
        } else {
          caption.appendChild(
            document.createTextNode("source link unavailable")
          );
        }
        figure.appendChild(caption);
        container.appendChild(figure);
      });
    }

    var tags = (decision.tags || []).filter(Boolean);
    if (tags.length > 0) {
      var tagList = el("ul", "tags");
      tagList.setAttribute("aria-label", "Tags");
      tags.forEach(function (tag) {
        tagList.appendChild(el("li", "tag", tag));
      });
      container.appendChild(tagList);
    }
  }

  /* ---------------- page state ---------------- */

  var state = {
    data: null,
    decisions: [],
    index: null,
    timelineIds: new Map(), // decision object -> timeline element id
  };

  function $(id) {
    return document.getElementById(id);
  }

  function prefersReducedMotion() {
    return (
      typeof window !== "undefined" &&
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
    );
  }

  function scrollToElement(node) {
    node.scrollIntoView({
      behavior: prefersReducedMotion() ? "auto" : "smooth",
      block: "center",
    });
  }

  /* ---------------- stats + repo filter ---------------- */

  function renderStats(data) {
    var stats = data.stats || {};
    var decisions = state.decisions;
    var repoNames = repoNamesOf(data);
    $("stat-documents").textContent =
      stats.documents !== undefined && stats.documents !== null
        ? String(stats.documents)
        : "—";
    $("stat-decisions").textContent = String(
      stats.decisions !== undefined && stats.decisions !== null
        ? stats.decisions
        : decisions.length
    );
    $("stat-repos").textContent = String(repoNames.length);
    var generated = $("stat-generated");
    if (data.generated_at) {
      generated.textContent = formatDate(data.generated_at);
      generated.title = String(data.generated_at);
    } else {
      generated.textContent = "—";
    }
  }

  function repoNamesOf(data) {
    var names = new Set();
    (data.repos || []).forEach(function (repo) {
      if (repo) names.add(String(repo));
    });
    state.decisions.forEach(function (decision) {
      if (decision.repo) names.add(String(decision.repo));
    });
    return Array.from(names).sort();
  }

  function renderRepoFilter(data) {
    var select = $("repo-filter");
    var counts = new Map();
    state.decisions.forEach(function (decision) {
      if (decision.repo) {
        counts.set(decision.repo, (counts.get(decision.repo) || 0) + 1);
      }
    });
    repoNamesOf(data).forEach(function (repo) {
      var option = el(
        "option",
        null,
        repo + " (" + (counts.get(repo) || 0) + ")"
      );
      option.value = repo;
      select.appendChild(option);
    });
  }

  /* ---------------- answers ---------------- */

  function renderAnswerCard(hit) {
    var decision = hit.decision;
    var card = el("article", "card");

    var meta = el("div", "card-meta");
    meta.appendChild(el("span", "card-repo", decision.repo || "Unknown repo"));
    var time = el("time", null, formatDate(decision.date));
    if (decision.date) time.dateTime = String(decision.date).slice(0, 10);
    meta.appendChild(time);

    var scoreBox = el("span", "card-score");
    scoreBox.appendChild(
      document.createTextNode(
        scoreLabel(hit.score) + " · score " + hit.score.toFixed(2) + " / 1.00"
      )
    );
    var bar = el("span", "score-bar");
    bar.setAttribute("aria-hidden", "true");
    var fill = el("span", "score-fill");
    fill.style.width = Math.round(hit.score * 100) + "%";
    bar.appendChild(fill);
    scoreBox.appendChild(bar);
    meta.appendChild(scoreBox);
    card.appendChild(meta);

    card.appendChild(el("h3", null, decision.title || "Untitled decision"));
    renderDecisionBody(card, decision);

    var actions = el("div", "card-actions");
    var source = sourceLink(decision.source_url, "Decision source on GitHub");
    if (source) actions.appendChild(source);
    var jump = el("button", "link-button", "View in timeline");
    jump.type = "button";
    jump.addEventListener("click", function () {
      revealInTimeline(decision);
    });
    actions.appendChild(jump);
    card.appendChild(actions);

    return card;
  }

  function renderNoRecord(query, result) {
    var box = $("no-record");
    box.replaceChildren();
    box.appendChild(el("h3", null, "No record found"));
    if (result.queryTokens.length === 0) {
      box.appendChild(
        el(
          "p",
          null,
          "That question contains no searchable terms once common words are " +
            "removed, so there is nothing to match against the index. Try " +
            "naming the project, feature, or choice you are asking about."
        )
      );
    } else {
      box.appendChild(
        el(
          "p",
          null,
          "No recorded decision matches “" + query + "” closely enough to " +
            "answer honestly, so this page will not guess. The decision may " +
            "not have been recorded in a GeltraxGT repository, or it may be " +
            "worded differently — try the project or feature name."
        )
      );
    }

    if (result.closest.length > 0) {
      box.appendChild(
        el("p", null, "Closest recorded topics (below the relevance floor):")
      );
      var list = el("ul", "no-record-topics");
      result.closest.forEach(function (hit) {
        var item = el("li");
        var button = el(
          "button",
          "link-button",
          (hit.decision.title || "Untitled decision") +
            " — " +
            (hit.decision.repo || "unknown repo") +
            ", " +
            formatDate(hit.decision.date)
        );
        button.type = "button";
        button.addEventListener("click", function () {
          revealInTimeline(hit.decision);
        });
        item.appendChild(button);
        list.appendChild(item);
      });
      box.appendChild(list);
    } else if (state.data) {
      var repos = repoNamesOf(state.data);
      if (repos.length > 0) {
        box.appendChild(
          el(
            "p",
            null,
            "Nothing in the index shares vocabulary with that question. " +
              "Repositories covered: " + repos.join(", ") + "."
          )
        );
      }
    }
    box.hidden = false;
  }

  function ask(question, options) {
    options = options || {};
    var status = $("answer-status");
    var answersBox = $("answers");
    var noRecord = $("no-record");
    var query = String(question || "").trim();

    answersBox.replaceChildren();
    noRecord.hidden = true;
    noRecord.replaceChildren();

    if (!query) {
      status.textContent =
        "Type a question first — for example, “Why does CI Healer never auto-merge?”";
      $("ask-input").focus();
      return;
    }

    var result = search(state.index, query);

    if (result.answers.length === 0) {
      status.textContent =
        "No recorded decision answers “" + query + "”. See the no-record note below.";
      renderNoRecord(query, result);
    } else {
      status.textContent =
        result.answers.length +
        (result.answers.length === 1 ? " recorded decision" : " recorded decisions") +
        " matching “" + query + "”, best first. Each card quotes its evidence.";
      result.answers.forEach(function (hit) {
        answersBox.appendChild(renderAnswerCard(hit));
      });
    }

    if (options.focusResults) {
      var heading = $("answers-heading");
      heading.tabIndex = -1;
      heading.focus({ preventScroll: false });
    }
  }

  /* ---------------- timeline ---------------- */

  function sortedDecisions() {
    return state.decisions.slice().sort(function (a, b) {
      var pa = parseDate(a.date);
      var pb = parseDate(b.date);
      if (pa && pb && pa.sortKey !== pb.sortKey) {
        return pa.sortKey < pb.sortKey ? -1 : 1;
      }
      if (pa && !pb) return -1;
      if (!pa && pb) return 1;
      var repoCmp = String(a.repo || "").localeCompare(String(b.repo || ""));
      if (repoCmp !== 0) return repoCmp;
      return String(a.title || "").localeCompare(String(b.title || ""));
    });
  }

  function renderTimeline() {
    var container = $("timeline");
    var filter = $("repo-filter").value;
    container.replaceChildren();
    state.timelineIds.clear();

    var visible = sortedDecisions().filter(function (decision) {
      return !filter || decision.repo === filter;
    });

    $("timeline-empty").hidden = visible.length !== 0;
    $("timeline-status").textContent =
      visible.length +
      (visible.length === 1 ? " decision" : " decisions") +
      (filter ? " from " + filter : " across all repositories") +
      ", oldest first. Select a decision to expand its details.";

    var currentMonthKey = null;
    var currentList = null;
    visible.forEach(function (decision, position) {
      var parsed = parseDate(decision.date);
      var monthKey = parsed ? parsed.key : "unknown";
      if (monthKey !== currentMonthKey) {
        currentMonthKey = monthKey;
        var label = parsed
          ? MONTHS[parsed.month - 1] + " " + parsed.year
          : "Date not recorded";
        container.appendChild(el("h3", "month-heading", label));
        currentList = el("ol", "timeline-list");
        container.appendChild(currentList);
      }
      currentList.appendChild(renderTimelineItem(decision, position));
    });
  }

  function renderTimelineItem(decision, position) {
    var item = el("li", "timeline-item");
    var itemId = "timeline-item-" + position;
    item.id = itemId;
    state.timelineIds.set(decision, itemId);

    var toggle = el("button", "timeline-toggle");
    toggle.type = "button";
    toggle.setAttribute("aria-expanded", "false");

    var meta = el("span", "timeline-meta");
    meta.appendChild(el("span", "card-repo", decision.repo || "Unknown repo"));
    var time = el("time", null, formatDate(decision.date));
    if (decision.date) time.dateTime = String(decision.date).slice(0, 10);
    meta.appendChild(time);
    toggle.appendChild(meta);
    toggle.appendChild(
      el("span", "timeline-title", decision.title || "Untitled decision")
    );
    var hint = el("span", "timeline-toggle-hint", "Show decision details");
    toggle.appendChild(hint);
    item.appendChild(toggle);

    var detail = el("div", "timeline-detail");
    detail.hidden = true;
    renderDecisionBody(detail, decision);
    var source = sourceLink(decision.source_url, "Decision source on GitHub");
    if (source) {
      var actions = el("div", "card-actions");
      actions.appendChild(source);
      detail.appendChild(actions);
    }
    item.appendChild(detail);

    toggle.addEventListener("click", function () {
      var expanded = toggle.getAttribute("aria-expanded") === "true";
      toggle.setAttribute("aria-expanded", String(!expanded));
      detail.hidden = expanded;
      hint.textContent = expanded
        ? "Show decision details"
        : "Hide decision details";
      highlightItem(item);
    });

    return item;
  }

  function highlightItem(item) {
    document
      .querySelectorAll(".timeline-item.is-highlighted")
      .forEach(function (node) {
        node.classList.remove("is-highlighted");
      });
    item.classList.add("is-highlighted");
  }

  function revealInTimeline(decision) {
    var select = $("repo-filter");
    if (select.value && decision.repo !== select.value) {
      select.value = "";
      renderTimeline();
    }
    var itemId = state.timelineIds.get(decision);
    var item = itemId ? document.getElementById(itemId) : null;
    if (!item) return;
    var toggle = item.querySelector(".timeline-toggle");
    var detail = item.querySelector(".timeline-detail");
    if (toggle && detail && detail.hidden) {
      toggle.click(); // expands and highlights
    } else {
      highlightItem(item);
    }
    scrollToElement(item);
    if (toggle) toggle.focus({ preventScroll: true });
  }

  /* ---------------- loading the index ---------------- */

  function fetchIndex() {
    var attempts = [];
    function tryPath(position) {
      if (position >= INDEX_PATHS.length) {
        var error = new Error("All index locations failed to load.");
        error.attempts = attempts;
        throw error;
      }
      var path = INDEX_PATHS[position];
      return fetch(path, { cache: "no-cache" })
        .then(function (response) {
          if (!response.ok) {
            throw new Error("HTTP " + response.status);
          }
          return response.json();
        })
        .catch(function (err) {
          attempts.push(path + " (" + err.message + ")");
          return tryPath(position + 1);
        });
    }
    return tryPath(0);
  }

  function showError(error) {
    $("loading-state").hidden = true;
    $("app").hidden = true;
    $("empty-state").hidden = true;
    var box = $("error-state");
    box.hidden = false;
    var detail = $("error-detail");
    if (error && error.attempts && error.attempts.length > 0) {
      detail.textContent = "Tried: " + error.attempts.join(" · ");
    } else if (error && error.message) {
      detail.textContent = error.message;
    } else {
      detail.textContent = "";
    }
  }

  function load() {
    $("loading-state").hidden = false;
    $("error-state").hidden = true;
    $("empty-state").hidden = true;
    $("app").hidden = true;

    return fetchIndex()
      .then(function (data) {
        if (!data || !Array.isArray(data.decisions)) {
          throw new Error(
            "The fetched index does not contain a decisions list, so it " +
              "cannot be searched honestly."
          );
        }
        state.data = data;
        state.decisions = data.decisions.filter(function (decision) {
          return decision && typeof decision === "object";
        });
        state.index = buildIndex(state.decisions);

        renderStats(data);
        $("loading-state").hidden = true;

        if (state.decisions.length === 0) {
          $("empty-state").hidden = false;
          return;
        }

        renderRepoFilter(data);
        renderTimeline();
        $("app").hidden = false;

        var params = new URLSearchParams(window.location.search);
        var initialQuestion = params.get("q");
        if (initialQuestion) {
          $("ask-input").value = initialQuestion;
          ask(initialQuestion);
        }
      })
      .catch(showError);
  }

  function init() {
    $("ask-form").addEventListener("submit", function (event) {
      event.preventDefault();
      ask($("ask-input").value);
    });

    document.querySelectorAll("#example-chips .chip").forEach(function (chip) {
      chip.addEventListener("click", function () {
        var question = chip.textContent.trim();
        $("ask-input").value = question;
        ask(question, { focusResults: true });
      });
    });

    $("repo-filter").addEventListener("change", renderTimeline);
    $("retry-button").addEventListener("click", load);

    load();
  }

  /* Exposed for contract tests / debugging; the page itself uses init(). */
  var api = {
    tokenise: tokenise,
    stem: stem,
    buildIndex: buildIndex,
    search: search,
    INDEX_PATHS: INDEX_PATHS,
    RELEVANCE_FLOOR: RELEVANCE_FLOOR,
  };
  if (typeof window !== "undefined") {
    window.DecisionMemory = api;
  }
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", init);
    } else {
      init();
    }
  }
})();
