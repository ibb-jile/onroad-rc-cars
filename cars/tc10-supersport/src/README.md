# Generators of the supersport coupe body

The published files of this package (`body.glb`, `wheel.glb`, `windows.png`, `numbers.png`,
`liveries/default.png`) are produced by two scripts. They are shipped as the source of the models, not as part
of the package standard.

- `make_body.py` (Blender) builds the painted shell with the front lip (`Shell`, materials `Paint` and `Glass`), the wing and
  its small end plates (`Wing`, `WingPlateL`, `WingPlateR`, role `Paint2`), the wing posts (`WingMounts`, green), the
  simplified chassis (`Chassis`), and the wheel, and exports `body.glb` and `wheel.glb`.
- `make_livery.py` (Python with Pillow and NumPy) draws the decal atlas `liveries/default.png`, the window mask
  `windows.png`, and the race number tiles `numbers.png`. **It reads `body.glb`**: run it after `make_body.py`
  and again whenever the shell changes.

## Shape

A mid-engine supersport coupe: a long, low, wedge-shaped nose over a flat front lip in body color that spans the whole
width, bulged front fenders with a slightly lower hood between them, a very raked windshield, a teardrop cabin set far
forward with a smooth arched roof and tall side windows that lean 23 degrees from the vertical above a lowered beltline,
a fastback rear window, a short rear deck, big rear fenders, a high tail that is cut out at the bottom, and a
full-span wing with small end plates on two wide green posts.

## Livery

The default livery is called "Rainbow tail". The body is opaque white. A rainbow runs over the tail and along the
lower side of the body: blue in the middle of the tail, then teal, green, yellow, orange, red, and bright pink along
the rocker panel in front of the rear wheel. The white-to-color border rises from the rear edge of the front wheel
arch to the foot of the C pillar and runs around the rear window; the nose, the hood, the roof, and the pillars
stay white. The paint color of the game shows only in the 2 mm rim of the race number plates.

How it is drawn (this body does not fit the standard's assumption that the nose is a steep face):

- The nose face is steep (about 60 degrees) but the hood and the lip above and in front of it are painted from the top
  region of the atlas, and the face itself from the front region. The script therefore first finds, for every pixel of
  the five views, the point of the outer surface of `body.glb` that the loader paints from it (the rules of
  SPEC.md 6.2 and 6.5, per fragment, with the interpolated vertex normals), and draws the livery as a function of that
  point.
- The rainbow is one function of the position on the car (the distance from a point on the tail, lower points
  count more), sampled in every view, so the colors continue across the seams without a step. The white border is a
  curve in the side view and a curve in the plan view that meet at the shoulder.
- Stickers are drawn flat in one of four planes (side, top, front, rear) and sampled at the surface points of the
  views. The grille, the side openings, and the headlights therefore continue across the seam between the top and
  the front region.
- Every piece of text and every number plate must lie in one view only. The script checks it and exits with an
  error that names the text if a change of the body moves a seam through one.

Stickers: the name, a black bar with a small spaced lettering, and a wide-spaced lettering on the doors; the grille
with a fine mesh, two side openings, two narrow angular headlights (black frame, white running-light line), the name above the grille,
two small vents and a small lettering on the hood; a black stripe with the name across the top of the windshield and
another one at the top of the rear window; a small white sticker and two orange squares on the rear deck; tail lights,
two slanted openings, and the name on the tail. All texts are neutral ("ONROAD RC", "SIMULATOR", "TOURING 1/10",
"TC 1/10", "RC"); there are no brands, logos, sponsors, or names.

The window mask has a windshield across the whole width of the cabin, two long teardrop side windows with a thin dark
B pillar (green channel only), and a trapezoidal rear window. The roof and the A and C pillars are paint.

Race number plates (SPEC.md 6.3): a white rounded square 36 mm wide with a black digit, a 2 mm rim that is transparent
(the paint color of the game shows in it), and a thin black line around it. The default number is 1. The plate is on
the rear part of the doors and in the middle of the roof (readable from behind). The tiles are 224 x 224 px and cover
the plate with room to spare.

## Known limits

- Along the edges of the tail, of the nose, and of the shoulder a dashed hairline of light color can show. Most of it is
  the specular glint of the clear coat on the sharp edge, and a little is the coarse mip level that the graphics card
  picks where the texture coordinate jumps between views. The atlas is filled outside the surface with the colors around
  it (not white), which removed the colored part; the loader decides the rest.
- The headlights and the side openings are drawn in the front plane and end where the front view ends at the corner of
  the nose.
- The pressed-in door has a narrow ledge under the beltline that the loader paints from the top view; the door lettering
  and the plate are also sampled there so that no line cuts through them.
- The B pillar is a dark frame next to dark smoked glass and is hard to see from outside.
- The wing is the fixed off-white plastic of the role `Paint2`; it carries no livery, and the rainbow ends at the
  rear edge of the deck.
- The game lights the paint brighter than the colors drawn in the atlas, so the blue and the green of the tail look
  lighter than their values; the blue and teal stops of the rainbow are drawn darker to compensate.

## Regenerate

Run from this folder. Write into a separate output folder first and compare with the published files.

```
Blender -b -P make_body.py -- <package dir> [preview.png | -] [mesh parameter] [output dir]
python3 make_livery.py <package dir> [output dir] [font file]
```

For example (`<package dir>` is `..`):

```
/Applications/Blender.app/Contents/MacOS/Blender -b -P make_body.py -- .. - 15 /tmp/out_body
python3 make_livery.py .. /tmp/out_livery
```

Without an output dir the files are written into the package dir and overwrite the published ones. The livery script
reads `body.glb` from the package dir, not from the output dir, so run it after the body script has written the
published `body.glb`.

- Font: by default `tools/fonts/Inter.woff2` of this repository (SIL OFL), found relative to the script.
- `preview.jpg` is not generated by these scripts. It was cut from a screenshot of the car in the game with white
  paint (crop and resize to 1280 x 720, JPEG quality 88).

## Reproducibility

- `make_livery.py` has no random numbers: two runs on the same `body.glb` write identical PNG files (the PNG files are
  written with the maximum compression level). A different `body.glb` gives a different livery, because the livery
  follows the surface of the shell.
- Bit-exact results depend on the tool versions below; other versions may differ in the last bits.

## Tool versions

Blender 5.2 (5.2.3 LTS) for `make_body.py`; Python 3 with Pillow 11.3 and NumPy 2.0 for `make_livery.py`.
