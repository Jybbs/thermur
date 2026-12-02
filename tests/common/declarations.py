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
    "docs/.vitepress/lib/canvas/marks.ts", "docs/.vitepress/lib/canvas/part.ts",
    "docs/.vitepress/lib/canvas/stage.ts", "docs/.vitepress/lib/canvas/tones.ts",
    "docs/.vitepress/lib/common.ts", "docs/.vitepress/lib/front/composite.ts",
    "docs/.vitepress/lib/front/curve.ts", "docs/.vitepress/lib/front/flock.ts",
    "docs/.vitepress/lib/front/heat.ts", "docs/.vitepress/lib/front/launch.ts",
    "docs/.vitepress/lib/front/radio.ts", "docs/.vitepress/lib/front/slots.ts",
    "docs/.vitepress/lib/identity.ts", "docs/.vitepress/lib/rendered/composite.json",
    "docs/.vitepress/lib/rendered/identity.json",
    "docs/.vitepress/lib/rendered/threat.json",
    "docs/.vitepress/lib/roost/*.ts",
    "docs/.vitepress/lib/scene.ts",
    "docs/.vitepress/lib/threat/front.ts",
    "docs/.vitepress/lib/threat/shades.ts",
    "docs/.vitepress/theme/roost.ts",
    "docs/.vitepress/theme/styles/roost.css"
)

PACKAGED = (*DECLARED, "src/**")
RENDERED = (*PACKAGED, "docs/.vitepress/lib/rendered/**", "docs/kit/src/**")
