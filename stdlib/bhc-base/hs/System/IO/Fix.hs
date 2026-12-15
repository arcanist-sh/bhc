-- |
-- Module      : System.IO.Fix
-- Description : System.IO's fixIO
-- License     : BSD-3-Clause
--
-- An import of @System.IO@ also imports this (the companion imports of
-- @bhc-lower@).
module System.IO.Fix
  ( fixIO
  ) where

-- | Run the action once, on its own result, as 'Control.Monad.Fix.mfix'
-- does for IO.
--
-- __Limitation__: bhc evaluates a binding where it is first referenced,
-- also when it is only passed on, so the result cannot be handed to the
-- action to be filled in later. The action gets an error in its place,
-- which bhc passes unevaluated: an action that does not use its argument
-- works; one that does (a knot such as async's @Warden@, whose thread
-- refers to its own 'Async') fails with this error rather than computing
-- the fixed point.
fixIO :: (a -> IO a) -> IO a
fixIO k = k (error "fixIO: bhc cannot pass an action its own result")
