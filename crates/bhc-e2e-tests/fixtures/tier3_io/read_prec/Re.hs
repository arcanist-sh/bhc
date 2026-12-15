-- | Re-exports under an import alias, as base-orphans' prelude does.
module Re (module P) where

import Data.Functor.Classes as P (readPrec1, readsPrec1)
import Text.Read as P (readPrec_to_S)
