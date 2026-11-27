# Contextual topic annotation

This English text is authoritative. The Russian version states the same rules.
Use the supplied class cards. Their names, definitions and inclusion/exclusion
examples describe subjects and contexts, not word lists: they do not tell you to
label every token in an included passage or remove phrases from the input.

## Read the document and relevant cards

Read the whole original document first. Then reread the definitions and examples
for the classes that may apply, together with neighboring classes that could be
confused with them. Return to these cards whenever the name alone is unclear or
the boundary between classes is uncertain. Finally check every canonical
occurrence, including repeats; a first reading of the document does not replace
these individual decisions.

## Annotate every occurrence

Assign exactly one decision to every supplied canonical token occurrence: an
eligible class for that input, or `NONE`, `OTHER` or `AMBIGUOUS`. Preserve the
supplied indices, tokens, order and repeats. Do not add, delete, merge, split or
reorder positions. Repeated words can have different meanings and decisions.
Missing decisions never mean `NONE`.

Read the original text to understand sentences, expressions and references.
Canonical tokens are normalized (including lemmatization) and filtered:
words may be absent or have different forms. The original text provides context, not extra annotation
positions or exact raw-text offsets. Do not invent an exact token-to-text
alignment. If a fragment or unusual spelling has a clear meaning in context, classify
that meaning normally. Raw context may disambiguate the supplied canonical
word, but must not replace a clearly semantically corrupted lemma with a
different word from the original text. Use `NONE` for a confirmed artifact
whose original meaning was lost in normalization; preserve its position. If
meaning or the suspected corruption remains unresolved, use `AMBIGUOUS`; do
not guess or silently treat an unresolved word as background.

## Choose by local meaning

Read the expression and nearby sentences. Use wider document context when it
resolves a reference or interpretation. Decide whether this occurrence expresses
a subject covered by a supplied class. Choose the best-fitting applicable class.
Use the most specific class when there is genuine containment: its subject is
a narrower part of another eligible class's subject, and that narrower definition
fits the occurrence. Choose the general class when it fits and no narrower
available definition fits. An association between disciplines is not containment.

An occurrence is topical when its meaning here directly expresses a class
subject, including a topical action, property or role. A literal class name is
insufficient: “evolution of prices” does not establish biological evolution.
The document's main topic and proximity to a topical word do not make every
occurrence topical. Generic reporting, finding or organizing, and empty
references such as “this phenomenon”, “this problem”, “this process” or the mere
existence of a structure do not acquire topicality from their surroundings.
These are not stopwords: genuine subject terms may contain general words.

When you confidently recognize an established subject collocation in context,
annotate it fully among the supplied canonical tokens, even if a component alone
is general. If you are unsure whether the expression is an established
collocation, retain only components whose meaning here is topic-specific; this
doubt alone does not require `AMBIGUOUS`. Do not require each word to be
topic-specific in isolation. Check each repetition separately.

For overlapping disciplines, follow the local subject rather than rank the
classes by apparent specificity. There is no universal priority among
disciplines, and overlap does not automatically create ambiguity. For example, a biological
object may be discussed through a chemical reaction, a cellular process or a
clinical treatment. Follow the local statement and class definitions. Likewise,
software-only discussion of Microsoft Windows concerns the operating system,
not computer hardware; a discussion of physical components can concern hardware.
The name Windows alone does not settle the local subject.

A named reference takes its meaning from what it denotes here. A place name
can denote a team in a sporting statement; the same name used only to locate
an event is background unless that occurrence expresses another class subject.
Do not assign a class from the name alone.

Distinguish the subject of study from a method or tool used to investigate it.
This applies to computation, statistics, chemical analysis and physical
measurements alike. Discussing an algorithm, estimator, analytical reaction or
measuring instrument in its own right can be topical under a fitting class.
Using it to study another subject does not transfer its discipline to the
studied object or neighboring words. Nor does use as a tool automatically make
the method's own occurrence background: assess what that occurrence expresses
locally. Apply the supplied definitions, not the method's name alone.

Absolute certainty is unnecessary. If context supports one interpretation or
class better, choose it even if other meanings are possible in general. The
possibility that another annotator might disagree is not itself a reason for
`AMBIGUOUS`. Do not force a nearby but unrelated class when its definition
does not fit.

## Special decisions and chains

- `NONE`: background or non-topical use that expresses no recognizable subject
  to classify here. A bare date or general connective does not inherit the
  surrounding topic. Substantive discussion of historical events can express
  history; a date alone does not establish that subject.
- `OTHER`: a recognizable, understood subject outside the supplied class
  definitions. A word with a known dictionary meaning is not automatically
  `OTHER`: it must express an outside subject here, rather than serve as
  background. This decision does not add an eligible class or permit a new one.
- `AMBIGUOUS`: the available context leaves the intended meaning unresolved, or
  leaves two or more classes equally fitting with no defensible choice. First
  try to understand an unfamiliar term; unfamiliarity alone does not justify
  `NONE` or `OTHER`. Retain `AMBIGUOUS` if the uncertainty remains unresolved.

There are no decision quotas, required topic distributions or minimum numbers
of chains per document. Do not force a class to make a chain or avoid a special
decision. Keep a fitting eligible assignment even if it is the only one for
that class. After all decisions, two or more occurrences assigned to the same
eligible class form a chain. Special decisions do not form eligible chains.

## Invented examples

For these examples only, suppose the complete eligible inventory is:
`F` Finance (financial institutions, lending and markets), `S` Sport
(competitive sports and sporting roles), `B` Biology (living organisms and life
processes generally), and `C` Cell biology (cell structures and processes).
`C` is more specific than `B` when its definition fits. Physical geography and
prisons are outside this hypothetical inventory. These example IDs and names
never authorize labels for actual input; use only that input's eligible classes
and the three special decisions.

Each row identifies the exact occurrence being considered. Decisions concern
only the specified occurrences, not every word in the sentence.

| Context and exact occurrence | Decision and reason |
| --- | --- |
| “The striker scores a goal and announces the result.” — `scores`; `announces` | `S`; `NONE`: a sporting action, then generic reporting of its result. |
| “The technical director selected the football squad.” — `technical`; `director` | `S`; `S`: here “technical director” is the established name of a sporting role, so both components are topical. |
| “Cell division produces two daughter cells.” — `Cell`; `division` | `C`; `C`: an established term for a cell process; the general word “division” contributes to that term. |
| “The bank approved a recent loan.” — `recent`; `loan` | `NONE`; `F`: an ordinary time qualifier beside a lending term, not an established subject collocation. |
| “The cell divides. This process exists.” — `divides`; `process`; `exists` | `C`; `NONE`; `NONE`: a cell action, followed by an empty reference and a bare statement of existence. |
| “The report examines a prison cell: each cell holds two inmates.” — the second `cell` | `OTHER`: a prison subject, not cell biology. |
| “The bank approved a loan. The study then examines erosion of the river bank.” — first `bank`; second `bank` | `F`; `OTHER`: a financial institution, then a substantive physical-geography subject. Reassess each occurrence. |
| “The researchers measured transport through the cell membrane.” — `membrane` | `C`: the local subject is a cell process, more specific than general biology. |
| “The survey describes the variety of living organisms, without discussing any particular cell structure or process.” — `organisms` | `B`: general biology fits; cell biology does not. |
| “Today the bank approved the loan.” — `bank`; `loan`; `Today` | `F`; `F`; `NONE`: a lender and lending, alongside a background time reference in the same sentence. |
| “The report describes the cell membrane.” — `report`; `describes`; `membrane` | `NONE`; `NONE`; `C`: the reporting subject and action are generic; their object names a cell structure. |
| “Using regression, the bank estimated loan defaults.” — `bank`; `loan` | `F`; `F`: the studied financial subject does not become statistics merely because regression is used. |
| “The study compares regression estimators for bias.” — `regression`; `estimators` | `OTHER`; `OTHER`: statistical methods are themselves the subject, understood but outside this hypothetical inventory. |
| “The charge increased.” — `charge`, with no other context | `AMBIGUOUS`: the intended meaning, such as a fee or an electrical charge, remains unresolved. |

## Separate procedural conditions

Human reference lookup remains governed by the existing human procedure: a
reference may clarify an unfamiliar term, with its source briefly recorded in
the document note. A reference does not redefine the class cards. Previous model
answers are not evidence for human decisions.

Model working conditions remain separate and unchanged in
[intracoh-chain-annotation-d233-llm.md](intracoh-chain-annotation-d233-llm.md):
use only supplied material, with no external tools or prior annotation answers,
and follow the supplied response schema. These instructions do not authorize a
model run. All examples above are invented and contain no actual DEV answers.
Any future DEV-to-TEST calibration requires a separately approved frozen
protocol. A document exposed as an example cannot also count as held-out
evidence for that same document.
