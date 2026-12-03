# MLOmics brand

## Logo

`logo.svg` (source) and `logo.png` (1024 px). The mark is an "M" drawn as four strands, one per
omics layer, around a single vermilion dot: the prediction they converge on. White strokes on a
cobalt tile. On a plain background the strokes may be ink or white.

## Colours

| Role | Light | Dark |
|---|---|---|
| Page | `#F1F2F3` | `#0D1015` |
| Card | `#FFFFFF` | `#12151C` |
| Ink (text) | `#12151C` | `#F1F2F3` |
| Secondary text | `#59606A` | `#8E96A3` |
| Cobalt (primary) | `#1A3FC4` | `#8AA2FF` for text, `#3558E0` for fills |
| Vermilion (accent, "pushes toward") | `#EF4A26` | `#FF8266` |
| Marigold (caution) | `#E9A80E` | `#F2BC3D` |

Surfaces are flat: no gradients, glows or blur.

## Chart series

Use the colours in this order. The order is the same in both themes.

| Slot | Name | Light | Dark |
|:---:|---|---|---|
| 1 | Cobalt | `#1A3FC4` | `#5E7CF2` |
| 2 | Marigold | `#E9A80E` | `#C98F0C` |
| 3 | Sky | `#3E9BDC` | `#2E9AD6` |
| 4 | Vermilion | `#EF4A26` | `#E5502E` |
| 5 | Grey | `#6E6A66` | `#8F8A85` |

Marigold has low contrast on white, so pair it with a label or legend. Each subtype keeps one
colour across charts (`SUBTYPE_SLOTS` in `app/streamlit_app.py`).
