"""The tag vocabulary and the 15 lenses: raw tag -> canonical tag -> lens.

`lenses` defines the lenses, `vocab` loads the raw->canonical map and the lens of each canonical tag,
`normalize` is the mechanical dedupe pass, `taxonomy` the LLM canonicalisation pass that builds the
map in use (`data/tags/tag_map_v2.json`, `tag_lens_v2.json`).
"""
