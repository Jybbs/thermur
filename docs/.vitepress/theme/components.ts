import CreditsSection from './credits/section.ts'
import CreditsSnapshots from './credits/snapshots.ts'
import CropKept from './crop.ts'
import ResultsEscape from './escape.ts'
import { IdentityFaces, IdentityHeat, IdentityMarks, IdentityPalette } from './identity/widgets.ts'
import KitCatalog from './kit/catalog.ts'
import LookoutFlight from './lookout.ts'
import { RulesNeighbors, RulesReach, RulesSpacing } from './rules/widgets.ts'
import ResultsScaling from './still-air.ts'
import ThreatFront from './threat.ts'

/**
 * The widgets a page's markers write, by the name each is registered under.
 */
export const COMPONENTS = {
  CreditsSection,
  CreditsSnapshots,
  CropKept,
  IdentityFaces,
  IdentityHeat,
  IdentityMarks,
  IdentityPalette,
  KitCatalog,
  LookoutFlight,
  ResultsEscape,
  ResultsScaling,
  RulesNeighbors,
  RulesReach,
  RulesSpacing,
  ThreatFront
} as const
