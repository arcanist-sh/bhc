module Prel (module Optics, HasName (..), shout, nameLens) where
import Data.Char (toUpper)
import Optics
class HasName t where
  name :: Lens' t String
  name' :: t -> String
  name' = view name
shout :: HasName t => t -> t
shout = over name (map toUpper)
nameLens :: HasName t => Lens' t String
nameLens f = name f
