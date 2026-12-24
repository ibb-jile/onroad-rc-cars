# Box hatchback generators

The Box hatchback is a 1/10 touring car with a short tail, a flat roof and three panes on each side.
Its black and cream livery is called Twin rails. The paint selected in the game shows through the clear
parts of the decal atlas, including the centers of the hood and roof arrows and the inset in each sill.

## Regenerate

Run these commands from this directory. The first two commands replace the models and artwork in the
package. The last command is an optional studio render of the existing package.

```sh
Blender -b --python-exit-code 1 -P make_body.py -- ..
python3 make_livery.py ..
Blender -b --python-exit-code 1 -P make_body.py -- .. --preview
```

Each script accepts a separate output directory after the package directory. The livery generator and
preview mode always read the models from the package directory. Regenerate the livery after changing
the shape or projection seams. The body generator checks the GLB after writing it. To repeat the
check without regenerating anything, run `python3 make_body.py .. --check`.

The model generator writes packed glTF arrays directly with NumPy. It also runs with
`python3 make_body.py ..` outside Blender. The models were generated with the Python 3.13 interpreter
and NumPy 2.3.4 bundled with Blender 5.2.3. The livery generator uses Python 3, NumPy 2.0.2 and
Pillow 11.3.0 with the repository's Inter font in `tools/fonts` (SIL Open Font License).

## Geometry

The loft uses millimeters, with X to the right, Y above ground and Z toward the rear. The writer moves
the origin to the front axle and converts to meters. The shell has no node transform.

- The hood, fenders and roof follow monotone cubic sections from the approved design. The cabin joins
  the fenders in a continuous surface. The flares blend into the doors over a slightly longer distance
  to keep their normals within the side projection.
- Each arch has 48 segments on a 36 mm radius and straight legs below the axle. Concentric rows join
  the shoulder without a boolean cut. The inner sheet joins the outside along a black return that is
  1.35 mm wide at the arches. The inner offset varies around the folds.
- Both sheets follow the same cuts around the three side panes. The edges of the Glass triangles
  define the openings. A thin Black frame follows each pane, with a nominal inset of 1.25 mm in
  side elevation. The two painted pillars retain their original slopes and widths.
- The splitter, skirts and six diffuser fins share the GroundEffects node. The Wing node includes a
  cambered blade, two slanted posts with saddles, end plates, cream flashes and fasteners.
- Chassis contains a simple dark tray and wheel well liners. The separate wheel has ten modeled spokes,
  a dark barrel, a raised lip and a hex nut. The visible face is on the negative X side.

The complete body measures 413 by 199.8 mm. The roof reaches 115.7 mm above ground and the wing reaches
135 mm. The wing spans 179.8 mm including its fasteners. The lowest point is the splitter at 5.1 mm.
The static clearance to the 64 by 26 mm tires is 3.98 mm at the shell and 3.91 mm at the liners.

## Graphics

The livery generator reads the outer triangles of the Shell node from `body.glb`. It interpolates their
normals and applies the projection thresholds in SPEC 6.2. All five views sample the same graphics in
model space. This keeps the stripes continuous over the shoulders and the lights aligned around the nose.
The generator samples edges at 16 positions per texel. In each view it copies the nearest surface
texel, including alpha, up to 20 pixels into unused space. Clear paint gaps participate in the same
search. Padding stops at the view boundary and never overwrites a covered texel.

Switching atlas views inside a triangle can make a 2 by 2 pixel group select a coarse mipmap.
After cutting the side panes and the rear window, the generator splits the outer triangles along the interpolated
`ny = 0.55` contour, then the `nz = ±0.5` contours below it. The cuts follow the folds above the
lamps, around the bumper corners and along the rear glass. Each view has its own vertices at
the shared edge. Paint and Glass share the same cuts and normal adjustment wherever they meet
in the same view. The adjustment blends out over 3 mm, with extra clearance on the tight fender
and intake curves. An extra row of triangles on the shoulder below the side windows limits how
fast the normals turn next to the seam. It leaves the pane outlines and pillars in place.
The lining uses the solid inside coat and keeps its original triangles.
The GLB records the outer triangle count in each Paint and Glass primitive for the livery generator.

The check reads the exported positions, normals and indices. It tests the original normals and
the result of packing and unpacking two 16-bit octahedral coordinates. Each triangle must select
one view with at least 0.03 clearance from every threshold used to select it. The check normalizes
the interpolated normal at 91 barycentric positions per triangle, including the vertices and edges.
It also bounds the components between samples using the pairwise dot products of the vertex normals.
The check reports the smallest sampled margin for each material. The current model passes for
all 34,122 outer Paint triangles and 3,430 outer Glass triangles. The smallest sampled margins
are 0.0413 and 0.0430, respectively. The livery generator rejects triangles that cross views.

The window mask uses the surface height in the top view for the windshield, which has a dotted border
and a black sun strip. The side panes and the rear window are cut in the mesh. They have solid mask
coverage extending past the mesh edges, so the steep glass keeps smooth outlines (SPEC 6.4).
The only lettering is ONROAD RC. The generator places number 5 from the same tiles it writes to
`numbers.png`. The right tile is mirrored and the roof tile reads from behind.

## Preview and limitations

For a filtering check, compare 1600-pixel-wide renders with bilinear sampling and mipmaps. Use white
paint in front and rear three-quarter views to inspect the lamps, grille, lip, corners, deck and
shoulder stripes. Use red paint and a low side view to inspect both edges of each pane. The CPU
comparison renderer uses the horizontal and vertical neighbors in each aligned 2 by 2 pixel group.
It extrapolates the same triangle into uncovered lanes and applies the shader's view selection
in each lane before computing texture gradients. An unsplit control mesh reproduced the dashed
lines across the nose and under the rear window. Very oblique views can still have large
gradients outside the triangle. The margin check covers the triangle itself.

Keep `meshes/generate_lods=false` in `body.glb.import`. The simplified meshes Godot generates on
import merge triangles across the projection seams, and the dashed lines come back even in close
views. The full mesh is therefore drawn at every distance.

`preview.jpg` is a screenshot from the game, scaled to 1280 by 720. Blender failed during Metal
initialization on the build host, so the optional Cycles preview mode has not been verified.
The game controls the rim and nut colors and the final filtering at projection seams. The small cream
stripes have lower contrast on white paint.
