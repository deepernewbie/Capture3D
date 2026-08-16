# Capture3D

On-device 3D environment capture and virtual camera for Android. Pure Kotlin, no NDK,
OpenGL ES 2.0, one dependency beyond AndroidX: ARCore.

## What this build does

- **Capture** — ARCore session with Raw Depth (falls back to smooth depth, then to no
  depth), keyframe gating on motion, depth filtering by range, confidence and
  discontinuity, weighted voxel fusion on a background thread, live point cloud
  overlaid on the camera feed, top-down minimap, guidance messages, autosave every 25 s.
- **Viewer** — free virtual camera (orbit, pan, pinch dolly, fly pad), saved poses with
  thumbnails, camera paths with SLERP rotation and eased position, floor grid, capture
  path, level-of-detail while dragging, warning when the viewpoint leaves the captured area.
- **Projects** — `.capture3d` package format, import and export, rename, duplicate, delete.
- **Export** — PLY (binary, coloured), OBJ (coloured points), GLB (glTF 2.0 POINTS), and
  the full project package. Sharing goes through the system share sheet.

- **Surface** — Display > Build surface turns the cloud into a smooth triangle mesh with
  per-vertex normals and colours. Occupancy field, blurred, polygonised with marching
  tetrahedra. Coarse / Medium / Fine presets. The mesh is stored in the project and
  reloads with it.
- **Getting files off the phone** — every export offers Save to device (writes through the
  system file picker, so it lands in Downloads or wherever you choose) as well as Share.

## Not in this build

Gaussian splatting is deliberately left for the next phase. The capture already stores
what it needs: per-keyframe poses, the camera trajectory, depth-derived geometry and a
stable local coordinate frame.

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
