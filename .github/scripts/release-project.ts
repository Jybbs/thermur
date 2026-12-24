/**
 * What this repository sets for `release.ts`, whose run it starts: the version
 * `pyproject.toml` names on `main`, the form a version takes and the bare tag
 * it carries, the draft workflow and its name, that Dependabot alerts are read,
 * the milestone each minor line closes, no step past reading the tag back, and
 * the words, command, and milestone of the pull request that numbers the next
 * release, which merges on its own.
 */
import { ghOf, jsonOf } from './gh.ts'
import * as release from './release.ts'

const REPOSITORY = 'repos/{owner}/{repo}'

export const PROJECT: release.Project = {
  branch: 'main',
  checks: [],
  confirms: [],
  draftName: 'Draft',
  draftWorkflow: 'draft.yml',
  manifest: 'pyproject.toml',
  readsAlerts: true,
  repository: REPOSITORY,
  tagPrefix: '',
  versionForm: /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$/u,
  versionIn: manifest => (Bun.TOML.parse(manifest) as { project: { version: string } }).project.version,

  bump: {
    auto: true,
    command: next => ['mise', 'run', 'bump', next],
    label: '🧰 tooling',
    milestoneOf: next => minorOf(next),
    template: '.github/PULL_REQUEST_TEMPLATE.md',

    body: next =>
      [
        'The version `main` names has published, so the `🐦‍⬛ Draft` workflow fails on every push. ' +
          `Moving the manifest to \`${next}\` lets it open the next draft.`,
        '',
        '### Requirements',
        '',
        `1. Move the version in \`pyproject.toml\`, \`uv.lock\`, and \`CITATION.cff\` to \`${next}\``,
        '2. Change nothing else'
      ].join('\n'),

    commit: next =>
      `chore(build): bump version to ${next}\n\n` +
      `- Move the version in the manifest, the lockfile, and the citation to ${next}`,

    sections: next => ({
      'Quick Summary': `🐦‍⬛ Numbers the next release \`${next}\`, so no change lands under a version already published.`,
      'Key Changes': `- \`pyproject.toml\`, \`uv.lock\`, and \`CITATION.cff\` name \`${next}\`.`
    })
  },

  lineOf: version => (partsOf(version)[2] === 0 ? minorOf(version) : undefined),

  nextLineOf: version => {
    const [major, minor] = partsOf(version)
    return `${major}.${minor + 1}`
  },

  releases: async gh =>
    (
      await jsonOf<release.ListedRelease[][]>(gh, ['api', '--paginate', '--slurp', `${REPOSITORY}/releases`])
    ).flat()
}

/**
 * The `<major>.<minor>` title of the milestone `version` falls under.
 */
const minorOf = (version: string) => partsOf(version).slice(0, 2).join('.')

/**
 * The major, minor, and patch numbers of `version`.
 */
const partsOf = (version: string) => version.split('.').map(Number) as [number, number, number]

if (import.meta.main) {
  process.exitCode = await release.release(
    process.argv.slice(2),
    ghOf,
    release.gitOf('.'),
    console.log,
    PROJECT,
    '.',
    release.confirmOf(),
    { ask: release.askOf() }
  )
}
