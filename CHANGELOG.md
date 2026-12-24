# Changelog

Changes of the standard, the tools and the bundled cars. The standard has its own number (`spec`); this file
lists what changed within it.

## Unreleased

One new bundled car, and additions to the standard within spec 1. Existing packages stay valid and look the same.

- Classes may have different front and rear wheels: `rear` in the class file, `models.rear_wheel` in the manifest,
  the check `rear-wheel`.
- Classes may have `open_wheels`: a body without fenders and cabin, such as a formula car, needs no `Glass`.
- Classes may be a `draft`: the dimensions are not final, packages cannot be bundled and the loader refuses them
  (`CarPack.allow_drafts` for development tools).
- New draft classes `lmp12`, `gt12`, `formula10`, `pro10` and `gte8`, with templates.
- New warning `class-livery-scale`: the livery window of a class should be 4 : 2 : 1.
- Loader: `CarPack.has_rear_wheel()`, `rear_half_track()`, `rear_wheel_radius()`, `rear_wheel_width()`,
  `rear_wheel_scene()` and `wheel_center(i)`. The existing functions describe the front wheels.

- Car `tc10-box-hatch`: a boxy hatchback with a flat roof, three panes on each side and a wing on two slanted posts,
  and the livery "Twin rails", with its generator scripts (Python with NumPy and Pillow).
- Its `body.glb` is imported without generated LODs: the simplified meshes brought dashed lines back along the
  projection seams of the livery.

## 1.4.1 – 2026-12-13

- Cars `tc10-porsche-5` and `tc10-vojta`: the livery and the window mask are imported with mipmaps, like the other
  cars (version 1.4.0 imported them without, so they shimmered at a distance).

## 1.4.0 – 2026-12-13

Two new bundled cars that share the chassis and wheels of `tc10-reference`. The standard is unchanged (spec 1).

- Car `tc10-porsche-5` "Porsche | GT #5" (package 1.0.0) with the livery "Coral & Citrus".
- Car `tc10-vojta` "Vojta | Hyper HR" (package 0.2.1) with the livery "Spectrum".
- Both are replicas from contributor-supplied photographs. The contributor confirms the right to distribute the
  designs, names, logos and sponsor marks under CC BY 4.0 (see `src/CREDIT.txt` of each car).
- Godot import settings of both cars.

## 1.3.0 – 2026-12-09

One new bundled car. The standard is unchanged (spec 1).

- Car `tc10-supersport`: a mid-engine supersport coupe with a flat front lip, a teardrop cabin set far forward and
  a full-width wing on two green posts, and the livery "Rainbow tail", with its generator scripts.
  `make_livery.py` of this car reads `body.glb` and needs NumPy besides Pillow.

## 1.2.0 – 2026-12-04

Two new bundled cars, contributed in pull requests #1 and #2. The standard is unchanged (spec 1).

- Car `tc10-gt-coupe`: a long-hood endurance GT coupe with a fastback roof, a high wing on swan-neck mounts, and
  the livery "Royal lattice", with its generator scripts. The standard is unchanged (spec 1).
- Car `tc10-gt-notchback`: a GT3 notchback coupe with an upright cabin, a short trunk, a high wing on swan-neck
  mounts, and the livery "Fluo chevron", with its generator scripts. The standard is unchanged (spec 1).
- Godot `.import` files of both new cars for the mount at `res://cars/`: mipmaps on the livery and the window
  mask, none on the numbers, the same as the other cars.

## 1.1.0 – 2026-12-02

Loader (`godot/car_pack.gd`): packages outside the project, read at run time without import. The standard is
unchanged (spec 1).

- `CarPack.add_source()`, `sources()`, `scan()` and `scan_errors`: extra package folders (for example
  `user://cars`), the ids of the usable packages, one message per skipped package.
- `try_load()` also finds a package in a source (the module's own packages first); such a package has
  `external == true`. Quick checks on file sizes, PNG sizes and the glTF 2.0 header.
- `CarPack.load_resources()`: loads every model and texture of a package now and returns "" or an error message.
  An external package builds its scenes with `GLTFDocument` and its textures with `Image` and `ImageTexture`, with
  the same alpha border fix and mipmaps as the import settings of the bundled cars.
- `get_pack()` never aborts for an external package.

## 1.0.0 – 2026-12-02

First version of the module, the one Onroad RC Simulator mounts as a git submodule.

- Standard, spec 1 (`SPEC.md`): package layout and manifest, class file, axes and origin, material roles, node
  names, fit of the body and the wheel, livery atlas and projection, race numbers, window mask, limits, legal rules.
- Schemas of the manifest and of the class file.
- Class `tc10`, the 1/10 electric touring car.
- Car `tc10-reference`, the body Onroad RC Simulator ships, with its generator scripts.
- Car `tc10-hatch`, a second body of a deliberately different shape that exercises the standard.
- `tools/validate.py` with tests, and a workflow that runs both.
- Templates for `tc10`: livery, window mask and number layout guides, Blender starter scene.
- Loader for Godot 4 (`godot/`): `CarPack` and `CarModel` with the paint shader.
- Godot import settings (`.import` files) of both cars, for the mount at `res://cars/`.
