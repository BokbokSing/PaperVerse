Use case: stylized-concept
Asset type: targeted simplification pass for a calibrated four-view polygon design sheet
Input images: Image 1 is the immutable real-source identity, camera and silhouette reference. configured image model is the edit target produced by prompt V1. Keep configured image model's four-panel geometry and composition; use Image 1 only to prevent identity or shape drift.
Primary request: Change only the internal polygon and crease network of configured image model. Merge adjacent regions that describe the same broad surface and remove approximately 40–50 percent of nonessential internal crease lines, producing the minimum sufficient set of large planes.
Invariant lock: preserve configured image model's exact 2x2 panel order, four viewpoints, outer silhouettes, head/body proportions, facial landmark positions, leg count and separation, paws, short tail position, pose, scale, centering and crop. Do not widen the front view, enlarge the ears, move the tail or reinterpret anatomy.
Creases to keep: silhouette-supporting turns, muzzle/cheek structure, head-to-neck transition, shoulder/rump transition, each leg attachment and direction, paw direction, and tail base.
Creases to remove: near-coplanar subdivisions, decorative triangles, fur- or shading-derived lines, repeated fan patterns and small regions that do not change the perceived 3D form.
Style/medium: flat warm-neutral polyhedral cartoon with broad polygon regions, favoring simple multi-sided panels over dense triangles; thin consistent crease lines; uniform neutral background.
Constraints: this is a simplification edit, not a regeneration; the same coherent dog must remain compatible across all four panels; no text, labels, borders, shadows, floor or watermark.
Avoid: any change to camera, silhouette, proportions, anatomy or panel layout; missing/fused/spike legs; generic replacement dog; smooth blob; dense low-poly triangulation; dark texture patches; new details.
