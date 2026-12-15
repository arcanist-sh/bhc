-- |
-- Module      : Control.Exception.Assert
-- Description : base's 'assert'
-- License     : BSD-3-Clause
--
-- An import of @Control.Exception@ also imports 'assert' from here (the
-- companion imports of @bhc-lower@).
module Control.Exception.Assert
  ( assert
  ) where

-- | The value, if the condition holds; an error otherwise. Assertions are
-- always checked, as in GHC without optimisation.
assert :: Bool -> a -> a
assert True x = x
assert False _ = error "Assertion failed"
