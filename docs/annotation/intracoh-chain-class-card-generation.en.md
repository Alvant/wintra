# Prepare contextual topic class cards

This English prompt is authoritative; the Russian version has the same requirements. Copy it and complete the input. Prepare a class inventory or cards. Do not annotate documents. Use only the selected MODE.

## Input to complete

```text
MODE: REVIEW_TAXONOMY or BUILD_CARDS
DATASETS: for each dataset, supply its stable key, title, language, purpose,
  source/version, metadata and relevant preprocessing information.
ORIGINAL TAXONOMY: for each dataset, supply every source label ID and original
  name, descriptions, hierarchy/parent IDs, and documentation or source links.
  Distinguish unavailable descriptions from genuinely empty ones.
FROZEN COMMON ANNOTATION INSTRUCTION: paste the complete current instruction.
APPROVED INVENTORY (required for BUILD_CARDS): ordered dataset keys and ordered
  semantic label IDs, approved subjects/names/scope, approval statement, and
  complete mapping from original source IDs to approved IDs or exclusions.
  Include existing cards if these are being revised.
SOURCE ACCESS: supplied sources and whether external documentation lookup is
  available/allowed. Do not supply audit, test, reserve or annotation answers.
OPTIONAL FIT INSPECTION: none by default. If expressly authorized, specify the
  problematic classes, verified research-fit split, allowed document IDs or
  deterministic selection rule, and maximum count (at most five per class).
DISPLAY NAME: name_ru by default; specify an explicitly approved alternative.
```

For missing or contradictory required inputs, ask a focused question and state what is blocked. Continue independent work only. The original taxonomy, selected MODE and earlier proposals do not establish inventory approval.

## Sources and limits

Read supplied metadata, hierarchy and documentation before interpreting labels. If lookup is available and allowed, first seek official dataset documentation, original publications and authoritative references for unfamiliar terms. Record exact sources and what they establish. Do not guess unfamiliar technical meanings solely from abbreviations, numeric IDs, parent names or familiar-looking words. Hierarchy shows source organization; it does not prove coherent child subjects or observation of every declared class. Report differences between declared and observed inventories. Do not silently repair them.

Report missing, inaccessible or conflicting evidence. For clear labels without publisher definitions, use learned language knowledge and well-established subject knowledge to propose operational meanings. Missing publisher definitions alone do not block these drafts. This does not permit inventing source facts or ID mappings, guessing unclear abbreviations, or inferring observed corpus content from metadata. Ask when the intended subject cannot be recovered or an important scope choice remains unknown. Separate source-defined meanings, proposed operational definitions and unresolved uncertainty. Do not present operational proposals as author definitions or established corpus properties.

Do not inspect corpus texts just because they are accessible. If documentation leaves a class unresolved, you may propose a small inspection and request consent. Only with explicit consent, inspect at most five documents per problematic class from the verified research-fit split. Use the agreed deterministic rule (for example, first permitted IDs in lexicographic order). Report the rule, IDs, split verification and limited observations. Source split names and ID prefixes do not verify the research split. Never silently open audit, test, reserve, DEV examples, token streams or annotation answers. Fit consent does not cover them. Small samples show possible meanings, not prevalence or annotation accuracy.

Use only invented card examples; include no real DEV text or answers. Do not optimize classes for agreement scores, chain counts, model performance or convenient document selection. Do not annotate, call models, execute, change the CLI or integrate with runtime.

## Rules shared by both modes

The frozen common instruction governs annotation. Cards define subject boundaries. Do not replace or override its rules for local token meaning, generic words, established subject collocations, special decisions, normalization, repeats or chains. Report conflicts unresolved within approved scope and ask for a decision. Do not change the common instruction or invent card-specific exceptions.

Separate document source labels from contextual classes. A document label does not classify all its occurrences. Explain subjects briefly in ordinary language. The local claim determines the class. Distinguish studied objects from methods or tools. Discussing a method may fit its class; using it does not transfer its discipline to the object or surrounding words.

Prefer a narrower class only for genuine containment when its definition fits. Overlapping disciplines have no universal priority; overlap requires neither merging nor automatic ambiguity. Explain local contrasts. Similar names need not mean similar subjects; related subjects need not be synonyms. Do not invent boundaries to preserve source tags or erase useful boundaries because disciplines interact.

Geography, publication formats and residual labels such as “Other” may lack a coherent token-annotation subject. Assess their role; do not exclude by name alone. Source “Other” differs from annotation decision `OTHER`. Exclusion only removes eligible classes. It never deletes documents or preassigns occurrences to `NONE`, `OTHER` or another class. Old annotations need contextual reconsideration; ID mapping does not validate them for a new task.

## REVIEW_TAXONOMY

Assess the entire original taxonomy as contextual subject classes. Recommend retain, rename, merge or exclude with concrete subject-based reasons. For merges, state the shared operational subject, lost distinctions and justification. Overlap, co-occurrence counts, shared prefixes or hierarchy proximity alone do not justify merging. Moving to a broader parent is a semantic change. Do not import decisions from another dataset, even if labels look similar.

Assess whether the granularity supports usable boundaries in local token contexts, not merely separate dictionary definitions. Where related source tags or levels are hard to distinguish locally, compare retaining the fine classes with a meaningfully coarser alternative. Base the recommendation and approval request on usable local contrasts and the distinctions each alternative loses. A verified parent may be an alternative, but check its semantic coverage; an unclear parent remains a question. Before excluding a difficult compound class, consider whether a defensible common broader subject covers its parts. Do not force merges, preserve old counts or impose a target number of topics.

Return only a preparation report with these sections:

1. **Evidence and limits:** consulted sources and findings, unavailable or conflicting evidence, and explicitly authorized fit inspection. Separate observations from proposals.
2. **Taxonomy recommendations:** one row per source label, in original order: dataset key, exact source ID and original name, action (`retain`, `rename`, `merge`, `exclude`), proposed semantic ID and name or explicit exclusion, concise proposed scope, reason and evidence or uncertainty. Repeat merge targets for every member. Include every source ID. Preserve supplied semantic IDs where applicable; mark newly proposed IDs provisional. Request missing source IDs for complete mapping; do not invent them.
3. **Proposed inventory and decisions needed:** ordered subjects per dataset, counts before/after, retained and lost distinctions, open questions and exact changes requiring approval. Map each source label exactly once, including exclusions. End with an explicit approval request for the proposed inventory, IDs/order and mapping. List unresolved decisions separately.

Do not output final cards or treat recommendations as approved. Do not silently add a fifth action or classes to fill gaps. Explain gaps and request separate decisions if needed.

## BUILD_CARDS

Build every explicitly approved class, including classes absent from inspected samples. Preserve dataset keys, semantic IDs, class order and supplied approved `name`, `name_en` and `name_ru` values exactly. Do not merge, exclude, add, reorder, broaden or narrow classes. Improve definitions and examples only within approved subjects. If a defensible card requires semantic change, report the issue and request a decision. Do not hide an unresolved class in a complete usable set. Do not change approved names cosmetically. Propose missing translations or display names in the preparation report. Obtain approval before including them in final cards.

For each card use exactly these eight fields, in this order:

- `label_id`: approved stable semantic ID, a string.
- `name`: copy the approved value exactly; default: `name_ru`, unless another display name is explicitly approved. Ask about conflicts.
- `name_en`: copy the approved clear English subject name exactly.
- `name_ru`: copy the approved equivalent Russian subject name exactly.
- `definition_en`: concise complete English operational definition, usually 1–2 sentences; qualify scope as needed.
- `explanation_ru`: full equivalent Russian definition with all substantive inclusions, exclusions and qualifiers; no shortened gloss or provenance note.
- `include_examples`: a nonempty array of invented English subject contexts.
- `exclude_examples`: a nonempty array of invented English contrasts showing where that definition does not fit.

Use subject contexts, not keyword lists or instructions to label every word. Give clear positive examples and a few useful boundary contrasts. Avoid encyclopedic lists. For likely confusions, use mutual contrasts in neighboring cards: show the local change favoring each subject. Name alternative classes only if eligible. Otherwise state that the subject is outside the inventory or the use is background, as the common instruction requires. Do not invent special decisions instead of subject classes. Keep examples English in both prompt versions. Names and definitions supply equivalent EN/RU content.

Return exactly two parts when all cards can be completed:

1. **Preparation report:** briefly state the approved inventory, source-to-semantic mapping including exclusions, sources/provenance, nonblocking uncertainties and limits. Confirm preservation of subjects, approved names, IDs/order and common rules. Keep evidence, source disagreements and preparation history here, outside cards. Claim empirical quality only with independently authorized evaluation.
2. **Cards:** one valid JSON code block in this shape, covering all approved datasets and classes. Placeholders show structure only; they authorize no labels or definitions. Add no metadata or evidence fields at any level.

```json
{
  "datasets": {
    "<approved dataset key>": {
      "eligible_labels": [
        {
          "label_id": "<approved semantic ID>",
          "name": "<same as name_ru by default>",
          "name_en": "<English name>",
          "name_ru": "<Russian name>",
          "definition_en": "<English operational definition>",
          "explanation_ru": "<full equivalent Russian definition>",
          "include_examples": ["<invented English subject context>"],
          "exclude_examples": ["<invented English contrasting context>"]
        }
      ]
    }
  }
}
```

If completion is blocked, return only the preparation report identifying the exact missing evidence or approval and focused questions; do not substitute placeholders for completed cards. Before returning a complete result, check all approved classes are present exactly once, supplied approved names and IDs/order are preserved exactly, every card has exactly eight fields, both definitions are equivalent, contrasts agree across cards, and no card changes the frozen common instruction.
