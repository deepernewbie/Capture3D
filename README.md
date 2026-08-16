# Capture3D

On-device 3D environment capture and virtual camera for Android. Pure Kotlin, no NDK,
OpenGL ES 2.0, one dependency beyond AndroidX: ARCore.

## What this build does

- **Capture** — ARCore session with Raw Depth (falls back to smooth depth, then to no
  depth), keyframe gating on motion, edge preserving bilateral filtering of every depth
  frame, rejection of grazing angle samples where a single pixel spans a long stretch of
  surface, filtering by range, confidence and discontinuity, weighted voxel fusion on a background thread, live point cloud
  overlaid on the camera feed, top-down minimap, guidance messages, autosave every 25 s.
- **Viewer** — free virtual camera (orbit, pan, pinch dolly, fly pad), saved poses with
  thumbnails, camera paths with SLERP rotation and eased position, floor grid, capture
  path, level-of-detail while dragging, warning when the viewpoint leaves the captured area.
- **Projects** — `.capture3d` package format, import and export, rename, duplicate, delete.
- **Export** — PLY (binary, coloured), OBJ (coloured points), GLB (glTF 2.0 POINTS), and
  the full project package. Sharing goes through the system share sheet.

- **Surface** — Display > Build surface turns the cloud into a smooth triangle mesh.
  Points write signed distances along their own normals into a grid; the zero crossing is
  the surface, so vertices sit at true sub-voxel positions. Taubin smoothing then removes
  noise without shrinking the model. Coarse / Medium / Fine / Ultra down to 18 mm cells.
  Measured against a ground truth sphere this is about eight times more accurate than the
  occupancy field it replaced, with half the triangles.
- **Oriented normals** — computed once per capture by PCA over each neighbourhood and
  oriented towards the camera positions the surface was seen from. About 1.3 degrees of
  error, packed octahedrally into 4 bytes per point. Everything downstream uses them.
- **Getting files off the phone** — every export offers Save to device (writes through the
  system file picker, so it lands in Downloads or wherever you choose) as well as Share.

- **Gaussian splats** — Display > Build Gaussian splats fits one anisotropic Gaussian per
  point from the covariance of its neighbourhood, so each becomes a disc lying on the
  local surface. Rendered with a real EWA splat shader: the 3D covariance is projected to
  a screen-space conic per frame, with depth sorted back to front alpha blending.
  Exports to the standard 3DGS `.ply`.

- **Photometric refinement** — captures now keep up to 40 small photos with their camera
  poses. Display > Refine splats from photos runs Adam on per splat colour and opacity
  through a software splat rasteriser that mirrors the shader, so what is optimised is
  what gets drawn.

## What the refinement does, and does not

Geometry is held fixed: splats are not moved, split or cloned. Colour and opacity are
where the visible gain is, and moving geometry against a few dozen small frames overfits.
Opacity is also weakly determined on opaque surfaces, where colour alone explains the
image, so expect colour to change more than opacity.

The exported `.ply` is the standard interchange format, so it can be loaded into desktop
splat tools and trained further there, geometry included.

## Build

Push the folder to a GitHub repo. The workflow in `.github/workflows/build.yml`
generates the Gradle wrapper, builds `assembleRelease` and publishes the APK to the
`latest` release. No keystore secret is needed for the first build, but without one
every build is signed with a throwaway key, so a later build will not install over an
earlier one until you uninstall first.

## First run

Home screen shows a device capability card (ARCore support, memory, recommended
quality). Tap **New capture**, name it, pick a quality, and grant the camera permission.
ARCore may prompt to install or update itself on first use. Move slowly; the HUD reports
tracking, depth mode, point count and covered area. **Finish capture** saves and opens
the viewer.
