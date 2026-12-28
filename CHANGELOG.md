# Changelog

## 0.3.147

First public version of the source.

- File > Import > NTB project: an NTB project folder as a Blender scene.
- File > Export > NTB track (Assetto Corsa): the scene as a new project folder and an Assetto Corsa track package.
- An export never touches the source folder, another project or files it did not write. *Overwrite the earlier export*
  replaces an earlier export; one that fails leaves the folder as it was.
- What of an edit is not taken over is a warning in the export's report.
- The exported track carries `CREDITS.txt` and, where they apply, the licence texts of the tree generator and the canopy data.
