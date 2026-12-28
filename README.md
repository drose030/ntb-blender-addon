# Neighborhood Track Builder: Blender add-on

Neighborhood Track Builder (NTB) makes race tracks for Assetto Corsa out of real streets, from map and survey data. An NTB
build leaves a **project folder**: every finished mesh of the track, its materials and what the game package needs.

This repository is the Blender add-on that works with such a folder. It does not include NTB itself.

## What it does

- **Import** (File > Import > NTB project): opens the project folder as a Blender scene, with objects, materials and
  collections. You can edit, delete and add objects.
- **Export** (File > Export > NTB track (Assetto Corsa package)): writes a new folder with the edited project and, in
  `ac_export/`, a track package (KN5 model, `ui/`, `data/`, map, Custom Shaders Patch configuration) to copy into
  `<Assetto Corsa>/content/tracks/`.

## What it does not do

- It builds nothing from map data. Without a project folder made by NTB it has nothing to open.
- It does not check an edited track: the collision checks of the NTB build are not repeated, and pit, start and timing
  lines stay where the build put them.
- It does not import KN5 files or other tracks.

## Blender version

Blender 5.2.0 or newer. Blender refuses to install the add-on on older versions, which have not been tested.

## ImageMagick (recommended)

The export uses [ImageMagick](https://imagemagick.org) to give textures their smaller sizes (mipmaps). Without it the track
works, but surfaces flicker in the distance, and the export warns you. Install it with the installer from imagemagick.org on
Windows (leave "Add application directory to your system path" ticked), `brew install imagemagick` on macOS or your package
manager on Linux, then start Blender again.

## Install

1. Download `neighborhood_track_builder-<version>.zip` from this repository's *Releases* page, or build it (see *Build* below).
2. In Blender: Edit > Preferences > Get Extensions, open the menu at the top right, choose *Install from Disk* and pick the zip.

## Use in five steps

1. Get an NTB project folder and unpack it. It contains a `project/` folder.
2. In Blender, with a new file: File > Import > NTB project, and select the folder.
3. Edit the scene. Save it as a `.blend` file if you want to continue later; the scene remembers its folder.
4. File > Export > NTB track (Assetto Corsa package), and choose a **new, empty** folder.
5. Copy the track folder from `ac_export/content/tracks/` into `<Assetto Corsa>/content/tracks/`.

A project built from data that must be credited carries those credits; the export writes them to `CREDITS.txt` in the track.
Keep that file when you pass the track on.

### Exporting again

An export goes into a folder of its own, never into the project folder it came from. To replace an earlier export, tick
**Overwrite the earlier export** in the export dialog. The add-on keeps a list of the files it wrote (`ntb_export.json`) and
replaces only those. Your own files stay, and if you changed an exported file, the export stops and names it. If an export
fails, the folder stays as it was.

### What is not taken over

The export takes over moved, edited, copied and deleted meshes, modifiers, shape keys, texts and curves with thickness, and of
your own materials the base colour or one image as the base colour. Not taken over are changes to the project's own materials
(give the object a material of your own instead), other shader nodes such as normal maps and transparency, instances from
Geometry Nodes, particles and collections (realize them first), lights, vertex colours and custom normals. The export's
report warns of materials, instances and lights and names them; the other losses it cannot see. An exported folder can be
imported again; what you added is then in the collection *Added Objects*.

## Build

Python 3 is enough, nothing to install:

    python3 build.py

The zip is written to `dist/`.

## Tests

Python 3.11 or newer with NumPy:

    python3 -m unittest discover -s tests

One test installs the zip into a temporary Blender user folder and imports and exports a small made-up project. It uses
the `BLENDER` environment variable, a `blender` on the `PATH` or the macOS default location, and is skipped without Blender.
Your own Blender settings are not touched.

## About the code

The add-on is one part of NTB. The code is written there and released here. `project_format/` is shared with the rest of
NTB, so it holds some functions the add-on itself does not call. Comments that speak of "the build" mean the part of NTB
that makes the project folder; it is not in this repository.

## Problems

Open an issue on GitHub in this repository. Say which Blender version and add-on version you use and copy the error
message. Please do not attach project folders that hold places you do not want to make public. No support is promised.

## Licence

Copyright (C) 2026 drose030

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License
as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is
distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY. The full text is in [LICENSE](LICENSE).

Data and images that come from others, and their licences, are listed in [THIRD_PARTY.md](THIRD_PARTY.md).

Assetto Corsa, Custom Shaders Patch, Content Manager and Blender belong to their owners; this project is not affiliated
with them.
