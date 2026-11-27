# Model working conditions and response

Use only the supplied material as evidence. Use your learned language and subject
knowledge to interpret it. Do not use external tools, browse, run commands, read
other files or consult prior annotation answers. Follow the common English
instructions and the supplied class cards.

Return one JSON object for the supplied document, matching the supplied response
schema exactly. Copy `document_id` and `input_sha256` from the input. The
`decisions` array must contain exactly one object with only `index` and `label_id`
for each canonical occurrence, in supplied order. Copy each integer `index`
unchanged. Use only that input's eligible class IDs or `NONE`, `OTHER`,
`AMBIGUOUS`. Do not omit, repeat or add positions, invent labels or assign
multiple labels to one occurrence. Do not add explanations, other fields,
Markdown fences or any text outside the JSON object.
