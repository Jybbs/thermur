"""
Holds the patterns a `reads` mark passes so a case's checkout copies only
the files a check or a task reads. `DECLARED` matches every tracked file
outside the package's code, its tests, and the site's code, such as the
manifests, the lockfiles, the workflows, the tasks, and the pages, with the
sources the README's flight recordings are made from. `PACKAGED` adds the
package's code, and `RENDERED` adds the records the render writes and the
kit's source beside them.
"""

DECLARED = (
    ".*", "*.*",
    ".github/**", ".mise/**",
    "LICENSE", "docs/*",
    "docs/kit/package.json", "docs/pages/**",
    "docs/.vitepress/config/record.ts", "docs/.vitepress/lib/record/webp.ts",
    "docs/.vitepress/lib/canvas/marks.ts", "docs/.vitepress/lib/canvas/part.ts",
    "docs/.vitepress/lib/canvas/stage.ts", "docs/.vitepress/lib/canvas/tones.ts",
    "docs/.vitepress/lib/common.ts", "docs/.vitepress/lib/front/composite.ts",
    "docs/.vitepress/lib/front/curve.ts", "docs/.vitepress/lib/front/drawing.ts",
    "docs/.vitepress/lib/front/flight.ts", "docs/.vitepress/lib/front/flock.ts",
    "docs/.vitepress/lib/front/flown.ts", "docs/.vitepress/lib/front/heat.ts",
    "docs/.vitepress/lib/front/launch.ts", "docs/.vitepress/lib/front/lines.ts",
    "docs/.vitepress/lib/front/plume.ts", "docs/.vitepress/lib/front/pointer-heat.ts",
    "docs/.vitepress/lib/front/radio.ts", "docs/.vitepress/lib/front/ring.ts",
    "docs/.vitepress/lib/front/sky.ts", "docs/.vitepress/lib/front/slots.ts",
    "docs/.vitepress/lib/identity.ts", "docs/.vitepress/lib/measured/still-air.json",
    "docs/.vitepress/lib/rendered/composite.json",
    "docs/.vitepress/lib/rendered/identity.json",
    "docs/.vitepress/lib/roost/*.ts",
    "docs/.vitepress/lib/scene.ts",
    "docs/.vitepress/theme/roost.ts",
    "docs/.vitepress/theme/styles/roost.css",
    "docs/kit/src/chrome/chip.tsx",
    "docs/kit/src/controls/radios.tsx",
    "docs/kit/src/motion/gate.ts",
    "docs/kit/src/motion/loop.ts",
    "docs/kit/src/motion/timing.ts",
    "docs/kit/src/styles/chip.css",
    "docs/kit/src/styles/label.css",
    "docs/kit/src/styles/radios.css"
)

PACKAGED = (*DECLARED, "src/**")
RENDERED = (*PACKAGED, "docs/.vitepress/lib/rendered/**", "docs/kit/src/**")
